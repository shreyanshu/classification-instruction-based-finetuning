"""Continue pretraining a small causal LM on unlabelled domain text.

This is generative domain-adaptive pretraining: every token is a next-token
target, so the model learns the vocabulary and style needed to generate text in
the domain. LoRA keeps the update small while the base model stays frozen.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from finetune_lab.common import (
    precision_flags,
    preferred_dtype,
    set_seed,
    write_json,
)
from finetune_lab.domain import load_domain_splits
from finetune_lab.domain.generative.lm import (
    DocumentCollator,
    compute_perplexity,
    tokenize_document,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Adapt a small causal LM to a domain with LoRA."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/domain"),
        help="Directory containing train.jsonl and validation.jsonl.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/smollm2-135m-banking-domain-lora"),
        help="Directory for the adapter, tokenizer, and run metadata.",
    )
    parser.add_argument(
        "--model-name",
        default="HuggingFaceTB/SmolLM2-135M",
        help="Base Hugging Face causal-LM checkpoint.",
    )
    parser.add_argument("--epochs", type=float, default=5.0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def build_datasets(
    data_dir: Path,
    tokenizer: AutoTokenizer,
    max_length: int,
) -> tuple[dict[str, Dataset], dict[str, list[str]]]:
    """Load each JSONL split and tokenize every passage."""
    split_names = ["train", "validation"]
    if (data_dir / "test.jsonl").exists():
        split_names.append("test")

    rows = load_domain_splits(data_dir, tuple(split_names))
    documents = {
        split: [row["text"] for row in split_rows]
        for split, split_rows in rows.items()
    }

    def tokenize(text: str) -> dict[str, list[int]]:
        return tokenize_document(text, tokenizer, max_length)

    datasets: dict[str, Dataset] = {}
    for split, split_documents in documents.items():
        dataset = Dataset.from_dict({"text": split_documents})
        fingerprint = hashlib.sha256(
            (
                f"{dataset._fingerprint}|{tokenizer.name_or_path}|"
                f"{max_length}|{split}"
            ).encode("utf-8")
        ).hexdigest()
        dataset = dataset.map(
            tokenize,
            input_columns="text",
            remove_columns=["text"],
            new_fingerprint=fingerprint,
        )
        datasets[split] = dataset
        print(f"{split:>10}: {len(dataset)} passages")

    return datasets, documents


def load_tokenizer(model_name: str) -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer needs a pad token or an EOS token.")
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    use_bf16, use_fp16 = precision_flags()

    tokenizer = load_tokenizer(args.model_name)
    datasets, documents = build_datasets(
        args.data_dir, tokenizer, args.max_length
    )

    print(f"Loading base model: {args.model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=preferred_dtype(),
    )
    model.config.use_cache = False

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Move the model before the baseline pass so it matches the Trainer's
    # device and dtype instead of running a slow CPU baseline.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=max(args.batch_size * 2, 8),
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.epochs,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=1,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=use_bf16,
        fp16=use_fp16,
        optim="adamw_torch",
        report_to="none",
        remove_unused_columns=False,
        label_names=["labels"],
        seed=args.seed,
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=datasets["train"],
        eval_dataset=datasets["validation"],
        processing_class=tokenizer,
        data_collator=DocumentCollator(tokenizer.pad_token_id),
    )

    eval_batch_size = max(args.batch_size * 2, 8)

    # The adapter is zero-initialised, so this is the base-model baseline.
    baseline_validation = compute_perplexity(
        model,
        tokenizer,
        documents["validation"],
        max_length=args.max_length,
        batch_size=eval_batch_size,
    )
    baseline_test = None
    if "test" in documents:
        baseline_test = compute_perplexity(
            model,
            tokenizer,
            documents["test"],
            max_length=args.max_length,
            batch_size=eval_batch_size,
        )

    print("Starting generative domain adaptation with LoRA...")
    train_result = trainer.train()

    validation_metrics = compute_perplexity(
        model,
        tokenizer,
        documents["validation"],
        max_length=args.max_length,
        batch_size=eval_batch_size,
    )
    test_metrics = None
    if "test" in documents:
        test_metrics = compute_perplexity(
            model,
            tokenizer,
            documents["test"],
            max_length=args.max_length,
            batch_size=eval_batch_size,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    write_json(
        args.output_dir / "metrics.json",
        {
            "baseline": {
                "validation": baseline_validation,
                "test": baseline_test,
            },
            "train": {
                key: train_result.metrics[key]
                for key in ("train_loss", "train_runtime", "epoch")
                if key in train_result.metrics
            },
            "validation": validation_metrics,
            "test": test_metrics,
        },
    )
    write_json(
        args.output_dir / "run_metadata.json",
        {
            "strategy": "lora-causal-domain-adaptive-pretraining",
            "objective": "next-token prediction on unlabelled domain text",
            "base_model": args.model_name,
            "max_length": args.max_length,
            "learning_rate": args.learning_rate,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "lora": {
                "r": args.lora_r,
                "alpha": args.lora_alpha,
                "dropout": args.lora_dropout,
            },
            "passages": {
                split: len(dataset)
                for split, dataset in datasets.items()
            },
        },
    )

    print("\nBaseline validation metrics:", baseline_validation)
    if baseline_test is not None:
        print("Baseline test metrics:", baseline_test)
    print("Adapted validation metrics:", validation_metrics)
    if test_metrics is not None:
        print("Adapted test metrics:", test_metrics)
    print(f"\nAdapter saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
