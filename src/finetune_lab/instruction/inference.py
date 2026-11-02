"""Shared loading and generation helpers for the Qwen adapter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from finetune_lab.common import preferred_dtype, read_json
from finetune_lab.instruction import (
    DEFAULT_SYSTEM_PROMPT,
    build_user_content,
)


def load_run_metadata(adapter_dir: str | Path) -> dict[str, Any]:
    path = Path(adapter_dir) / "run_metadata.json"
    return read_json(path) if path.exists() else {}


def load_for_inference(
    adapter_dir: str | Path,
    *,
    base_model: str | None = None,
    load_in_4bit: bool = False,
) -> tuple[AutoModelForCausalLM, AutoTokenizer, dict[str, Any]]:
    """Load the base model plus a LoRA adapter (or a fully saved model)."""
    adapter_dir = Path(adapter_dir)
    if not adapter_dir.exists():
        raise FileNotFoundError(
            f"Adapter directory does not exist: {adapter_dir}. "
            "Train it first with: python -m finetune_lab.instruction.train"
        )

    metadata = load_run_metadata(adapter_dir)
    is_adapter = (adapter_dir / "adapter_config.json").exists()
    base_model = base_model or metadata.get("base_model")
    if is_adapter and not base_model:
        raise ValueError(
            "Could not determine the base model. Pass --model-name explicitly."
        )

    if load_in_4bit and not torch.cuda.is_available():
        raise RuntimeError("--load-in-4bit requires an NVIDIA GPU with CUDA.")

    tokenizer_source = (
        adapter_dir if (adapter_dir / "tokenizer_config.json").exists() else base_model
    )
    if tokenizer_source is None:
        tokenizer_source = adapter_dir
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, use_fast=True)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer needs a pad token or an EOS token.")
        tokenizer.pad_token = tokenizer.eos_token
    if not tokenizer.chat_template:
        raise ValueError(
            "The tokenizer has no chat template. Use an instruction-tuned "
            "Qwen checkpoint or pass a tokenizer with a chat template."
        )

    model_kwargs: dict[str, Any] = {"device_map": "auto"}
    if load_in_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=preferred_dtype(),
        )
    else:
        model_kwargs["torch_dtype"] = preferred_dtype()

    if is_adapter:
        model = AutoModelForCausalLM.from_pretrained(base_model, **model_kwargs)
        model = PeftModel.from_pretrained(model, str(adapter_dir))
    else:
        # Support a fully fine-tuned/saved model directory.
        model = AutoModelForCausalLM.from_pretrained(
            adapter_dir, **model_kwargs
        )

    model.eval()
    # Qwen ships with sampling defaults. Generation helpers override them, but
    # clearing them avoids noisy warnings during greedy decoding.
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.do_sample = False
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None
    return model, tokenizer, metadata


def generate_response(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    *,
    instruction: str,
    input_text: str = "",
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    top_p: float = 0.9,
    enable_thinking: bool = False,
) -> str:
    """Generate a single assistant response."""
    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": build_user_content(instruction, input_text),
        },
    ]

    template_kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    if "enable_thinking" in (tokenizer.chat_template or ""):
        template_kwargs["enable_thinking"] = enable_thinking

    prompt = tokenizer.apply_chat_template(messages, **template_kwargs)
    encoded = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False,
    )
    device = model.device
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

    with torch.inference_mode():
        output_ids = model.generate(**encoded, **generation_kwargs)

    generated_ids = output_ids[0, encoded["input_ids"].shape[-1] :]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Best-effort parser for a JSON object, including fenced model output."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.removeprefix("```json").removeprefix("```")
        cleaned = cleaned.removesuffix("```").strip()

    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end <= start:
        return None

    try:
        parsed = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None
