"""Fine-tune DistilBERT for multi-class support-ticket classification."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from finetune_lab.classification import (
    encode_labels,
    labels_from_rows,
    load_classification_splits,
)
from finetune_lab.common import precision_flags, set_seed, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune DistilBERT as a text classifier."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/classification"),
        help="Directory containing train.csv, validation.csv, and optionally test.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/distilbert-ticket-classifier"),
        help="Where the trained model and metrics are written.",
    )
    parser.add_argument(
        "--model-name",
        default="distilbert-base-uncased",
        help="Any Hugging Face sequence-classification checkpoint.",
    )
    parser.add_argument("--epochs", type=float, default=4.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def build_datasets(
    data_dir: Path, tokenizer: AutoTokenizer, max_length: int
) -> tuple[dict[str, Dataset], list[str], dict[str, int]]:
    """Load CSV splits, encode labels, and tokenize all examples."""
    split_names = ["train", "validation"]
    if (data_dir / "test.csv").exists():
        split_names.append("test")

    rows = load_classification_splits(data_dir, tuple(split_names))
    labels = labels_from_rows(rows["train"])
    label_to_id = {label: index for index, label in enumerate(labels)}
    id_to_label = {index: label for label, index in label_to_id.items()}

    encoded_splits = {
        split: encode_labels(split_rows, label_to_id, split)
        for split, split_rows in rows.items()
    }
    print(encoded_splits)

    def tokenize(batch: dict[str, list]) -> dict[str, list]:
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
        )

    datasets: dict[str, Dataset] = {}
    for split, split_rows in encoded_splits.items():
        dataset = Dataset.from_list(split_rows)
        dataset = dataset.map(
            tokenize,
            batched=True,
            remove_columns=["text"],
        )
        datasets[split] = dataset
    print(dataset)
    print(f"Labels: {id_to_label}")
    for split, dataset in datasets.items():
        print(f"{split:>10}: {len(dataset)} examples")
    return datasets, labels, label_to_id


def compute_metrics(eval_prediction) -> dict[str, float]:
    logits, references = eval_prediction
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(references, predictions)),
        "macro_f1": float(
            f1_score(references, predictions, average="macro", zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(references, predictions).tolist(),
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    use_bf16, use_fp16 = precision_flags()

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    datasets, labels, label_to_id = build_datasets(
        args.data_dir, tokenizer, args.max_length
    )
    print(datasets.get("train")[0])
    id_to_label = {index: label for label, index in label_to_id.items()}

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(labels),
        id2label=id_to_label,
        label2id=label_to_id,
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
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=10,
        report_to="none",
        bf16=use_bf16,
        fp16=use_fp16,
        seed=args.seed,
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=datasets["train"],
        eval_dataset=datasets["validation"],
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    print("Starting DistilBERT fine-tuning...")
    trainer.train()

    validation_metrics = trainer.evaluate()
    test_metrics = None
    if "test" in datasets:
        test_metrics = trainer.evaluate(
            datasets["test"], metric_key_prefix="test"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    write_json(
        args.output_dir / "label_mapping.json",
        {
            "labels": labels,
            "label_to_id": label_to_id,
            "id_to_label": {str(key): value for key, value in id_to_label.items()},
        },
    )
    write_json(
        args.output_dir / "metrics.json",
        {"validation": validation_metrics, "test": test_metrics},
    )

    print("\nValidation metrics:", validation_metrics)
    if test_metrics is not None:
        print("Test metrics:", test_metrics)
    print(f"\nModel saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
