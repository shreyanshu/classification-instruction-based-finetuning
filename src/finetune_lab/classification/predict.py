"""Run the fine-tuned DistilBERT classifier on one or more texts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from finetune_lab.common import read_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict ticket categories.")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("artifacts/distilbert-ticket-classifier"),
        help="Directory produced by finetune_lab.classification.train.",
    )
    parser.add_argument(
        "--text",
        nargs="+",
        required=True,
        help="One or more ticket texts. Quote each text in the shell.",
    )
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument(
        "--json", action="store_true", help="Print machine-readable JSON output."
    )
    return parser.parse_args()


def load_id_to_label(model_dir: Path) -> dict[int, str]:
    mapping_path = model_dir / "label_mapping.json"
    if mapping_path.exists():
        mapping = read_json(mapping_path)
        return {int(key): value for key, value in mapping["id_to_label"].items()}

    config = read_json(model_dir / "config.json")
    return {int(key): value for key, value in config["id2label"].items()}


def main() -> None:
    args = parse_args()
    if not args.model_dir.exists():
        raise FileNotFoundError(
            f"Model directory does not exist: {args.model_dir}. "
            "Train it first with: python -m finetune_lab.classification.train"
        )

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)
    id_to_label = load_id_to_label(args.model_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    encoded = tokenizer(
        args.text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=args.max_length,
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}

    with torch.inference_mode():
        logits = model(**encoded).logits
        probabilities = torch.softmax(logits, dim=-1).cpu()

    predictions = []
    for text, row in zip(args.text, probabilities, strict=True):
        best_id = int(torch.argmax(row).item())
        predictions.append(
            {
                "text": text,
                "label": id_to_label[best_id],
                "confidence": round(float(row[best_id].item()), 4),
                "scores": {
                    id_to_label[index]: round(float(score.item()), 4)
                    for index, score in enumerate(row)
                },
            }
        )

    if args.json:
        print(json.dumps(predictions, indent=2))
        return

    for prediction in predictions:
        print(prediction["text"])
        print(
            f"  -> {prediction['label']} "
            f"(confidence: {prediction['confidence']:.3f})"
        )


if __name__ == "__main__":
    main()
