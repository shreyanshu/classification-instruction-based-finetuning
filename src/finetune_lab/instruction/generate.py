"""Generate a response from the instruction-tuned Qwen adapter."""

from __future__ import annotations

import argparse
from pathlib import Path

from finetune_lab.instruction import DEFAULT_SYSTEM_PROMPT
from finetune_lab.instruction.inference import (
    generate_response,
    load_for_inference,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chat with the Qwen adapter.")
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=Path("artifacts/qwen3-4b-ticket-lora"),
        help="Directory produced by finetune_lab.instruction.train.",
    )
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--input", default="")
    parser.add_argument(
        "--model-name",
        default=None,
        help="Override the base model stored in run_metadata.json.",
    )
    parser.add_argument("--system-prompt", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="0 uses greedy decoding; values above 0 use sampling.",
    )
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Allow Qwen3 thinking mode when the tokenizer supports it.",
    )
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="Load the base model in 4-bit (requires CUDA + bitsandbytes).",
    )
    parser.add_argument(
        "--show-prompt",
        action="store_true",
        help="Print the formatted user content before the answer.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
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

    if args.show_prompt:
        print(f"System: {system_prompt}\n")
        print(f"User: {args.instruction}")
        if args.input:
            print(f"\nInput:\n{args.input}")
        print("\nAssistant:")

    answer = generate_response(
        model,
        tokenizer,
        instruction=args.instruction,
        input_text=args.input,
        system_prompt=system_prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        enable_thinking=args.enable_thinking,
    )
    print(answer)


if __name__ == "__main__":
    main()
