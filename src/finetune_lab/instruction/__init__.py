"""Pure data helpers for the Qwen instruction-tuning example."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_SYSTEM_PROMPT = (
    "You are a support ticket triage assistant. Return only one JSON object "
    'with exactly three keys: "category", "priority", and "summary". '
    'The category must be one of "billing", "technical", or "account". '
    'The priority must be one of "low", "medium", or "high". '
    "Do not wrap the JSON in markdown fences or add any other text."
)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read instruction records with ``instruction``, ``input``, ``output``."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Could not find dataset file: {path}")

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number} is not valid JSON.") from exc

            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number} must be a JSON object.")

            instruction = str(record.get("instruction", "")).strip()
            output = str(record.get("output", "")).strip()
            input_text = str(record.get("input", "") or "").strip()

            if not instruction or not output:
                raise ValueError(
                    f"{path}:{line_number} needs non-empty 'instruction' and "
                    "'output' fields."
                )

            records.append(
                {
                    "instruction": instruction,
                    "input": input_text,
                    "output": output,
                }
            )

    if not records:
        raise ValueError(f"{path} contains no instruction records.")
    return records


def load_instruction_splits(
    data_dir: str | Path,
    split_names: tuple[str, ...] = ("train", "validation"),
) -> dict[str, list[dict[str, Any]]]:
    """Load one JSONL file per split from ``data_dir``."""
    data_dir = Path(data_dir)
    return {
        split: read_jsonl(data_dir / f"{split}.jsonl")
        for split in split_names
    }


def build_user_content(instruction: str, input_text: str = "") -> str:
    """Combine an instruction and optional input into one user message."""
    instruction = instruction.strip()
    input_text = input_text.strip()
    if input_text:
        return f"{instruction}\n\nInput:\n{input_text}"
    return instruction


def build_messages(
    record: dict[str, Any], system_prompt: str = DEFAULT_SYSTEM_PROMPT
) -> list[dict[str, str]]:
    """Convert one data record to the chat format expected by Qwen."""
    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": build_user_content(
                record["instruction"], record.get("input", "")
            ),
        },
        {"role": "assistant", "content": record["output"]},
    ]
