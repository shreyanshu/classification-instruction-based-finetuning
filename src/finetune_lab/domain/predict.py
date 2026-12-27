"""Fill in a masked word with the domain-adapted DistilBERT model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict a masked token with a domain-adapted model."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("artifacts/distilbert-banking-domain-mlm"),
        help="Directory produced by finetune_lab.domain.train.",
    )
    parser.add_argument(
        "--text",
        required=True,
        help="A sentence containing exactly one [MASK] token.",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument(
        "--json", action="store_true", help="Print machine-readable JSON output."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.model_dir.exists():
        raise FileNotFoundError(
            f"Model directory does not exist: {args.model_dir}. "
            "Train it first with: python -m finetune_lab.domain.train"
        )

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForMaskedLM.from_pretrained(args.model_dir)
    if tokenizer.mask_token is None or tokenizer.mask_token_id is None:
        raise ValueError("The tokenizer does not define a mask token.")

    if args.text.count(tokenizer.mask_token) != 1:
        raise ValueError(
            f"Provide exactly one {tokenizer.mask_token} token in --text."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    encoded = tokenizer(
        args.text,
        return_tensors="pt",
        truncation=True,
        max_length=args.max_length,
    )
    mask_positions = (
        encoded["input_ids"] == tokenizer.mask_token_id
    ).nonzero(as_tuple=False)
    if mask_positions.numel() == 0:
        raise ValueError("The text has no mask token after tokenization.")
    mask_index = int(mask_positions[0, 1].item())

    encoded = {key: value.to(device) for key, value in encoded.items()}

    with torch.inference_mode():
        logits = model(**encoded).logits[0, mask_index]
        probabilities = torch.softmax(logits, dim=-1)
        top_k = min(args.top_k, probabilities.numel())
        top_probabilities, top_ids = torch.topk(probabilities, k=top_k)

    predictions = []
    for token_id, score in zip(
        top_ids.tolist(), top_probabilities.tolist(), strict=True
    ):
        token = tokenizer.decode([token_id], skip_special_tokens=True).strip()
        if not token:
            token = tokenizer.convert_ids_to_tokens([token_id])[0]
        predictions.append({"token": token, "score": round(float(score), 4)})

    payload = {"text": args.text, "predictions": predictions}
    if args.json:
        print(json.dumps(payload, indent=2))
        return

    print(args.text)
    for rank, prediction in enumerate(predictions, start=1):
        print(f"  {rank}. {prediction['token']:<20} {prediction['score']:.4f}")


if __name__ == "__main__":
    main()
