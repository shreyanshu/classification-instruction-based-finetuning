"""Domain-adapt DistilBERT with masked language modeling (MLM).

This is continued pretraining on unlabelled in-domain text, not task
fine-tuning: no class labels are used. The trained encoder can later be reused
for a labelled task (for example, the classification example) or queried with
``finetune_lab.domain.predict`` to inspect the learned domain vocabulary.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
from datasets import Dataset
from transformers import (
    AutoModelForMaskedLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

from finetune_lab.common import precision_flags, set_seed, write_json
from finetune_lab.domain import load_domain_splits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Domain-adapt DistilBERT with masked language modeling."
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
        default=Path("artifacts/distilbert-banking-domain-mlm"),
        help="Where the adapted model and metrics are written.",
    )
    parser.add_argument(
        "--model-name",
        default="distilbert-base-uncased",
        help="Any Hugging Face masked-language-model checkpoint.",
    )
    parser.add_argument("--epochs", type=float, default=4.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--mlm-probability", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def build_datasets(
    data_dir: Path, tokenizer: AutoTokenizer, max_length: int
) -> dict[str, Dataset]:
    """Load the JSONL splits and tokenize each in-domain passage."""
    split_names = ["train", "validation"]
    if (data_dir / "test.jsonl").exists():
        split_names.append("test")

    rows = load_domain_splits(data_dir, tuple(split_names))

    def tokenize(batch: dict[str, list[str]]) -> dict[str, list[list[int]]]:
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            return_special_tokens_mask=True,
        )

    datasets: dict[str, Dataset] = {}
    for split, split_rows in rows.items():
        dataset = Dataset.from_list(split_rows)
        dataset = dataset.map(
            tokenize,
            batched=True,
            remove_columns=dataset.column_names,
        )
        datasets[split] = dataset
        print(f"{split:>10}: {len(dataset)} passages")

    return datasets


def compute_metrics(eval_prediction) -> dict[str, float]:
    """Top-1 accuracy over the masked positions only."""
    predictions, labels = eval_prediction
    mask = labels != -100
    if not mask.any():
        return {"masked_accuracy": 0.0}
    return {
        "masked_accuracy": float(
            (predictions[mask] == labels[mask]).mean()
        )
    }


def preprocess_logits_for_metrics(logits: Any, labels: Any) -> np.ndarray:
    """Keep only the argmax token id so evaluation does not retain full logits."""
    return logits.argmax(dim=-1)


def add_perplexity(metrics: dict[str, float], prefix: str) -> None:
    """Convert a loss value in ``metrics`` into perplexity in place."""
    loss = metrics.get(f"{prefix}_loss")
    if loss is None:
        return
    try:
        metrics[f"{prefix}_perplexity"] = float(math.exp(loss))
    except OverflowError:
        metrics[f"{prefix}_perplexity"] = float("inf")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    use_bf16, use_fp16 = precision_flags()

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if tokenizer.mask_token_id is None:
        raise ValueError(
            f"{args.model_name} does not define a mask token. "
            "Choose a masked-language-model checkpoint."
        )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.sep_token

    datasets = build_datasets(args.data_dir, tokenizer, args.max_length)

    model = AutoModelForMaskedLM.from_pretrained(args.model_name)
    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    total_parameters = sum(
        parameter.numel() for parameter in model.parameters()
    )

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=max(args.batch_size * 2, 8),
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=10,
        report_to="none",
        bf16=use_bf16,
        fp16=use_fp16,
        seed=args.seed,
        dataloader_num_workers=0,
    )

    collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=args.mlm_probability,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=datasets["train"],
        eval_dataset=datasets["validation"],
        processing_class=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics,
        preprocess_logits_for_metrics=preprocess_logits_for_metrics,
    )

    baseline_metrics = trainer.evaluate()
    add_perplexity(baseline_metrics, "eval")

    print("Starting DistilBERT domain adaptation with MLM...")
    train_result = trainer.train()

    validation_metrics = trainer.evaluate()
    add_perplexity(validation_metrics, "eval")

    test_metrics = None
    if "test" in datasets:
        test_metrics = trainer.evaluate(
            datasets["test"], metric_key_prefix="test"
        )
        add_perplexity(test_metrics, "test")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    write_json(
        args.output_dir / "metrics.json",
        {
            "baseline": baseline_metrics,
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
            "strategy": "masked-language-modeling",
            "objective": "domain-adaptive continued pretraining",
            "base_model": args.model_name,
            "mlm_probability": args.mlm_probability,
            "max_length": args.max_length,
            "learning_rate": args.learning_rate,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "passages": {
                split: len(dataset)
                for split, dataset in datasets.items()
            },
            "trainable_parameters": trainable_parameters,
            "total_parameters": total_parameters,
        },
    )

    print("\nBaseline validation metrics:", baseline_metrics)
    print("Adapted validation metrics:", validation_metrics)
    if test_metrics is not None:
        print("Adapted test metrics:", test_metrics)
    print(f"\nModel saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
