"""Instruction-tune Qwen3-4B with LoRA or 4-bit QLoRA.

The completion-only data collator masks the prompt tokens with -100, so the
loss is calculated only on the assistant's answer.
"""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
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
from finetune_lab.instruction import (
    DEFAULT_SYSTEM_PROMPT,
    build_messages,
    load_instruction_splits,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Instruction-tune Qwen3-4B with a PEFT LoRA adapter."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/instruction"),
        help="Directory containing train.jsonl and validation.jsonl.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/qwen3-4b-ticket-lora"),
        help="Directory for the adapter, tokenizer, and run metadata.",
    )
    parser.add_argument(
        "--model-name",
        default="Qwen/Qwen3-4B",
        help="Base Hugging Face causal-LM checkpoint.",
    )
    parser.add_argument(
        "--system-prompt",
        default=DEFAULT_SYSTEM_PROMPT,
        help="System message used for every training example.",
    )
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="Load the base model in NF4 (requires CUDA + bitsandbytes).",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


@dataclass
class CompletionOnlyCollator:
    """Pad batches and keep the loss mask (``-100``) over prompt tokens."""

    pad_token_id: int

    def __call__(
        self, features: list[dict[str, list[int]]]
    ) -> dict[str, torch.Tensor]:
        max_length = max(len(feature["input_ids"]) for feature in features)

        input_ids = []
        attention_masks = []
        labels = []

        for feature in features:
            pad_length = max_length - len(feature["input_ids"])
            input_ids.append(
                feature["input_ids"] + [self.pad_token_id] * pad_length
            )
            attention_masks.append(feature["attention_mask"] + [0] * pad_length)
            labels.append(feature["labels"] + [-100] * pad_length)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def tokenize_example(
    record: dict[str, Any],
    tokenizer: AutoTokenizer,
    system_prompt: str,
    max_length: int,
) -> dict[str, list[int]]:
    """Tokenize a chat example and mask all prompt tokens in the labels."""
    messages = build_messages(record, system_prompt)
    template_kwargs = {}
    if "enable_thinking" in (tokenizer.chat_template or ""):
        # Qwen3's non-thinking prompt contains an empty think block. Masking it
        # here keeps training consistent with generate.py's default mode.
        template_kwargs["enable_thinking"] = False

    prompt_text = tokenizer.apply_chat_template(
        messages[:-1],
        tokenize=False,
        add_generation_prompt=True,
        **template_kwargs,
    )
    full_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
        **template_kwargs,
    )

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]

    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError(
            "The tokenized assistant response does not start with the "
            "tokenized prompt. Check that the tokenizer has a chat template."
        )

    if len(prompt_ids) >= max_length:
        raise ValueError(
            f"A prompt is {len(prompt_ids)} tokens, which leaves no room under "
            f"--max-length {max_length}. Increase --max-length or shorten it."
        )

    # Qwen's chat template already ends with <|im_end|>, usually followed by a
    # newline. Only add the tokenizer EOS token when no end token is already
    # present near the end; otherwise we would train a duplicate stop token.
    eos_token_id = tokenizer.eos_token_id
    if eos_token_id is not None and eos_token_id not in full_ids[-4:]:
        full_ids.append(eos_token_id)

    full_ids = full_ids[:max_length]
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]

    if all(label == -100 for label in labels):
        raise ValueError(
            "An example has no assistant tokens left after truncation. "
            "Increase --max-length."
        )

    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }


def build_datasets(
    data_dir: Path,
    tokenizer: AutoTokenizer,
    system_prompt: str,
    max_length: int,
) -> dict[str, Dataset]:
    rows = load_instruction_splits(data_dir)
    datasets: dict[str, Dataset] = {}

    def tokenize(record: dict[str, Any]) -> dict[str, list[int]]:
        return tokenize_example(record, tokenizer, system_prompt, max_length)

    for split, split_rows in rows.items():
        dataset = Dataset.from_list(split_rows)
        # Supplying a fingerprint avoids datasets trying to pickle the local
        # tokenizer closure, which is not serializable.
        fingerprint = hashlib.sha256(
            (
                f"{dataset._fingerprint}|{tokenizer.name_or_path}|"
                f"{system_prompt}|{max_length}|{split}"
            ).encode("utf-8")
        ).hexdigest()
        dataset = dataset.map(
            tokenize,
            remove_columns=dataset.column_names,
            new_fingerprint=fingerprint,
        )
        datasets[split] = dataset
        print(f"{split:>10}: {len(dataset)} examples")

    return datasets


def load_tokenizer(model_name: str) -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer needs a pad token or an EOS token.")
        tokenizer.pad_token = tokenizer.eos_token
    if not tokenizer.chat_template:
        raise ValueError(
            f"{model_name} does not define a chat template. Choose an "
            "instruction-tuned Qwen checkpoint or provide a custom template."
        )
    return tokenizer


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Instruction-tuning Qwen3-4B requires an NVIDIA GPU. "
            "Use a machine with CUDA for this example."
        )

    use_bf16, use_fp16 = precision_flags()
    tokenizer = load_tokenizer(args.model_name)
    datasets = build_datasets(
        args.data_dir, tokenizer, args.system_prompt, args.max_length
    )

    model_kwargs: dict[str, Any] = {"device_map": "auto"}

    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=preferred_dtype(),
        )
    else:
        model_kwargs["torch_dtype"] = preferred_dtype()

    print(f"Loading base model: {args.model_name}")
    model = AutoModelForCausalLM.from_pretrained(args.model_name, **model_kwargs)
    model.config.use_cache = False

    if args.load_in_4bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    # model.print_trainable_parameters()

    trainable_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"Trainable params: {trainable_params} | Total params: {total_params} |"
        f" Trainable%: {100 * trainable_params / total_params:.4f}"
    )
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
    # Required when gradient checkpointing is used with a frozen base model.
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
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
        optim="paged_adamw_8bit" if args.load_in_4bit else "adamw_torch",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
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
        data_collator=CompletionOnlyCollator(tokenizer.pad_token_id),
    )

    print("Starting Qwen3-4B LoRA instruction tuning...")
    trainer.train()

    validation_metrics = trainer.evaluate()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    write_json(
        args.output_dir / "run_metadata.json",
        {
            "strategy": "qlora-4bit" if args.load_in_4bit else "lora",
            "base_model": args.model_name,
            "system_prompt": args.system_prompt,
            "max_length": args.max_length,
            "lora": {
                "r": args.lora_r,
                "alpha": args.lora_alpha,
                "dropout": args.lora_dropout,
            },
            "train_examples": len(datasets["train"]),
            "validation_examples": len(datasets["validation"]),
            "validation_metrics": validation_metrics,
        },
    )

    print("\nValidation metrics:", validation_metrics)
    print(f"\nAdapter saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
