"""Shared causal-LM helpers for the generative domain-adaptation example."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from finetune_lab.common import preferred_dtype, read_json


def load_run_metadata(adapter_dir: str | Path) -> dict[str, Any]:
    path = Path(adapter_dir) / "run_metadata.json"
    return read_json(path) if path.exists() else {}


def load_for_inference(
    adapter_dir: str | Path,
    *,
    base_model: str | None = None,
    use_adapter: bool = True,
) -> tuple[AutoModelForCausalLM, AutoTokenizer, dict[str, Any]]:
    """Load the base model with the LoRA adapter, or the base model alone."""
    adapter_dir = Path(adapter_dir)
    if use_adapter and not adapter_dir.exists():
        raise FileNotFoundError(
            f"Adapter directory does not exist: {adapter_dir}. "
            "Train it first with: "
            "python -m finetune_lab.domain.generative.train"
        )

    metadata = load_run_metadata(adapter_dir)
    is_adapter = use_adapter and (adapter_dir / "adapter_config.json").exists()
    base_model = base_model or metadata.get("base_model")

    if is_adapter and not base_model:
        raise ValueError(
            "Could not determine the base model. Pass --model-name explicitly."
        )
    if not is_adapter and not base_model:
        # Support a fully saved causal LM loaded from the directory itself.
        base_model = str(adapter_dir)

    tokenizer_source = (
        adapter_dir
        if (adapter_dir / "tokenizer_config.json").exists()
        else base_model
    )
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, use_fast=True)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer needs a pad token or an EOS token.")
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=preferred_dtype(),
    )
    if is_adapter:
        model = PeftModel.from_pretrained(model, str(adapter_dir))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    if getattr(model, "generation_config", None) is not None:
        model.generation_config.do_sample = False
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None
    return model, tokenizer, metadata


def tokenize_document(
    text: str,
    tokenizer: AutoTokenizer,
    max_length: int,
) -> dict[str, list[int]]:
    """Tokenize one document and supervise every token, including EOS."""
    eos_token_id = tokenizer.eos_token_id
    reserved = 1 if eos_token_id is not None else 0
    token_limit = max_length - reserved
    if token_limit < 1:
        raise ValueError("--max-length must be at least 2.")

    input_ids = tokenizer(
        text,
        add_special_tokens=False,
        truncation=True,
        max_length=token_limit,
    )["input_ids"]
    if not input_ids:
        raise ValueError("A document produced no tokens after tokenization.")

    if eos_token_id is not None and input_ids[-1] != eos_token_id:
        input_ids.append(eos_token_id)

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": list(input_ids),
    }


@dataclass
class DocumentCollator:
    """Pad batches and mask padding with ``-100`` in the labels."""

    pad_token_id: int

    def __call__(
        self, features: list[dict[str, list[int]]]
    ) -> dict[str, torch.Tensor]:
        max_length = max(len(feature["input_ids"]) for feature in features)

        input_ids = []
        attention_masks = []
        labels = []

        for feature in features:
            pad_length = max_length - len(feature["input_ids"])
            input_ids.append(
                feature["input_ids"] + [self.pad_token_id] * pad_length
            )
            attention_masks.append(feature["attention_mask"] + [0] * pad_length)
            labels.append(feature["labels"] + [-100] * pad_length)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def perplexity_from_loss(loss: float) -> float:
    try:
        return math.exp(loss)
    except OverflowError:
        return float("inf")


def add_perplexity(metrics: dict[str, float], prefix: str) -> None:
    """Convert a loss value in ``metrics`` into perplexity in place."""
    loss = metrics.get(f"{prefix}_loss")
    if loss is None:
        return
    metrics[f"{prefix}_perplexity"] = perplexity_from_loss(loss)


def encode_documents(
    tokenizer: AutoTokenizer,
    documents: list[str],
    max_length: int,
) -> list[dict[str, list[int]]]:
    return [
        tokenize_document(document, tokenizer, max_length)
        for document in documents
    ]


@torch.inference_mode()
def compute_perplexity(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    documents: list[str],
    *,
    max_length: int = 256,
    batch_size: int = 4,
) -> dict[str, float | int]:
    """Token-weighted perplexity over a list of documents."""
    if not documents:
        raise ValueError("Cannot compute perplexity on an empty corpus.")

    collator = DocumentCollator(tokenizer.pad_token_id)
    device = next(model.parameters()).device
    encoded = encode_documents(tokenizer, documents, max_length)

    was_training = model.training
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    try:
        for start in range(0, len(encoded), batch_size):
            features = encoded[start : start + batch_size]
            batch = {
                key: value.to(device)
                for key, value in collator(features).items()
            }
            outputs = model(**batch)

            # Causal LM loss is averaged over labels[:, 1:]; padding is -100.
            token_count = int(
                (batch["labels"][:, 1:] != -100).sum().item()
            )
            total_nll += outputs.loss.item() * token_count
            total_tokens += token_count
    finally:
        if was_training:
            model.train()

    if total_tokens == 0:
        raise ValueError("The corpus produced no next-token targets.")

    mean_nll = total_nll / total_tokens
    return {
        "documents": len(documents),
        "tokens": total_tokens,
        "loss": mean_nll,
        "perplexity": math.exp(mean_nll),
    }


@torch.inference_mode()
def generate_completion(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    *,
    prompt: str,
    max_new_tokens: int = 80,
    temperature: float = 0.0,
    top_p: float = 0.9,
) -> str:
    """Continue a prompt with the domain-adapted model."""
    encoded = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False,
    )
    device = next(model.parameters()).device
    encoded = {key: value.to(device) for key, value in encoded.items()}

    generation_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if temperature > 0:
        generation_kwargs.update(
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
        )
    else:
        generation_kwargs["do_sample"] = False

    output_ids = model.generate(**encoded, **generation_kwargs)
    generated_ids = output_ids[0, encoded["input_ids"].shape[-1] :]
    return tokenizer.decode(
        generated_ids, skip_special_tokens=True
    ).strip()
