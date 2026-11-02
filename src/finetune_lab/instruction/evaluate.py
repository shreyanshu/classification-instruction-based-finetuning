"""Evaluate the Qwen adapter on the held-out instruction JSONL file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from finetune_lab.common import write_json
from finetune_lab.instruction import (
    DEFAULT_SYSTEM_PROMPT,
    build_user_content,
    read_jsonl,
)
from finetune_lab.instruction.inference import (
    extract_json_object,
    generate_response,
    load_for_inference,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score JSON validity and field accuracy on test data."
    )
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=Path("artifacts/qwen3-4b-ticket-lora"),
    )
    parser.add_argument(
        "--data-file",
        type=Path,
        default=Path("data/instruction/test.jsonl"),
    )
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--system-prompt", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument(
        "--predictions-file",
        type=Path,
        default=None,
        help="Defaults to <adapter-dir>/test_predictions.jsonl.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = read_jsonl(args.data_file)
    if args.limit is not None:
        records = records[: args.limit]

    model, tokenizer, metadata = load_for_inference(
        args.adapter_dir,
        base_model=args.model_name,
        load_in_4bit=args.load_in_4bit,
    )
    system_prompt = (
        args.system_prompt
        or metadata.get("system_prompt")
        or DEFAULT_SYSTEM_PROMPT
    )

    predictions = []
    valid_json = 0
    category_correct = 0
    priority_correct = 0

    for index, record in enumerate(records, start=1):
        output = generate_response(
            model,
            tokenizer,
            instruction=record["instruction"],
            input_text=record["input"],
            system_prompt=system_prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            enable_thinking=args.enable_thinking,
        )
        parsed = extract_json_object(output)
        expected = extract_json_object(record["output"]) or {}

        if parsed is not None:
            valid_json += 1
            category_correct += int(
                str(parsed.get("category", "")).strip().lower()
                == str(expected.get("category", "")).strip().lower()
            )
            priority_correct += int(
                str(parsed.get("priority", "")).strip().lower()
                == str(expected.get("priority", "")).strip().lower()
            )

        predictions.append(
            {
                "input": build_user_content(
                    record["instruction"], record["input"]
                ),
                "expected": record["output"],
                "generated": output,
                "parsed": parsed,
            }
        )
        print(f"[{index}/{len(records)}] {output[:120]!r}")

    total = len(records)
    summary = {
        "examples": total,
        "json_valid": valid_json,
        "json_valid_rate": valid_json / total if total else 0.0,
        "category_accuracy": category_correct / total if total else 0.0,
        "priority_accuracy": priority_correct / total if total else 0.0,
    }

    predictions_file = (
        args.predictions_file
        or args.adapter_dir / "test_predictions.jsonl"
    )
    predictions_file.parent.mkdir(parents=True, exist_ok=True)
    with predictions_file.open("w", encoding="utf-8") as handle:
        for prediction in predictions:
            handle.write(json.dumps(prediction) + "\n")

    write_json(args.adapter_dir / "evaluation.json", summary)
    print("\n" + json.dumps(summary, indent=2))
    print(f"\nPredictions: {predictions_file.resolve()}")


if __name__ == "__main__":
    main()
