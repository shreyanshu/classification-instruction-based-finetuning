"""Compare base and adapted perplexity on held-out domain text."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from finetune_lab.common import write_json
from finetune_lab.domain import read_domain_jsonl
from finetune_lab.domain.generative.lm import (
    compute_perplexity,
    load_for_inference,
    load_run_metadata,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare base and adapted perplexity on domain text."
    )
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=Path("artifacts/smollm2-135m-banking-domain-lora"),
        help="Directory produced by finetune_lab.domain.generative.train.",
    )
    parser.add_argument(
        "--data-file",
        type=Path,
        default=Path("data/domain/test.jsonl"),
    )
    parser.add_argument(
        "--model-name",
        default=None,
        help="Override the base model stored in run_metadata.json.",
    )
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--skip-base",
        action="store_true",
        help="Only score the adapter, without loading the base model.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=None,
        help="Defaults to <adapter-dir>/evaluation.json.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = read_domain_jsonl(args.data_file)
    documents = [record["text"] for record in records]
    metadata = load_run_metadata(args.adapter_dir)
    base_model = args.model_name or metadata.get("base_model")

    base_metrics = None
    if not args.skip_base:
        print("Scoring the base model...")
        model, tokenizer, _ = load_for_inference(
            args.adapter_dir,
            base_model=base_model,
            use_adapter=False,
        )
        base_metrics = compute_perplexity(
            model,
            tokenizer,
            documents,
            max_length=args.max_length,
            batch_size=args.batch_size,
        )
        print(f"  base perplexity: {base_metrics['perplexity']:.3f}")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("Scoring the domain-adapted adapter...")
    model, tokenizer, _ = load_for_inference(
        args.adapter_dir,
        base_model=base_model,
        use_adapter=True,
    )
    adapted_metrics = compute_perplexity(
        model,
        tokenizer,
        documents,
        max_length=args.max_length,
        batch_size=args.batch_size,
    )
    print(f"  adapted perplexity: {adapted_metrics['perplexity']:.3f}")

    summary = {
        "data_file": str(args.data_file),
        "max_length": args.max_length,
        "base": base_metrics,
        "adapted": adapted_metrics,
    }
    if base_metrics is not None:
        improvement = (
            base_metrics["perplexity"] - adapted_metrics["perplexity"]
        ) / base_metrics["perplexity"]
        summary["perplexity_reduction"] = improvement
        summary["perplexity_reduction_percent"] = round(
            improvement * 100, 2
        )

    output_file = args.output_file or args.adapter_dir / "evaluation.json"
    write_json(output_file, summary)
    print("\n" + json.dumps(summary, indent=2))
    print(f"\nReport: {output_file.resolve()}")


if __name__ == "__main__":
    main()
