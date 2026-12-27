"""Continue a prompt with the domain-adapted causal LM."""

from __future__ import annotations

import argparse
from pathlib import Path

from finetune_lab.domain.generative.lm import (
    generate_completion,
    load_for_inference,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate domain-style text from the adapted model."
    )
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=Path("artifacts/smollm2-135m-banking-domain-lora"),
        help="Directory produced by finetune_lab.domain.generative.train.",
    )
    parser.add_argument(
        "--prompt",
        required=True,
        help="Text the model should continue.",
    )
    parser.add_argument(
        "--model-name",
        default=None,
        help="Override the base model stored in run_metadata.json.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="0 uses greedy decoding; values above 0 use sampling.",
    )
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument(
        "--base-only",
        action="store_true",
        help="Ignore the adapter and continue with the base model.",
    )
    parser.add_argument(
        "--show-prompt",
        action="store_true",
        help="Print the prompt before the generated continuation.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model, tokenizer, _ = load_for_inference(
        args.adapter_dir,
        base_model=args.model_name,
        use_adapter=not args.base_only,
    )

    if args.show_prompt:
        print("Prompt:")
        print(args.prompt)
        print("\nContinuation:")

    completion = generate_completion(
        model,
        tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    print(completion)


if __name__ == "__main__":
    main()
