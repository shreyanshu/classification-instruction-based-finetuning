"""Pure data helpers for the domain-adaptive pretraining example."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

def read_domain_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read and validate JSONL passages with ``text`` and ``source`` fields."""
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

            text = str(record.get("text", "")).strip()
            source = str(record.get("source", "") or "").strip()
            if not text:
                raise ValueError(
                    f"{path}:{line_number} needs a non-empty 'text' field."
                )

            records.append({"text": text, "source": source or "unknown"})

    if not records:
        raise ValueError(f"{path} contains no domain passages.")
    return records


def load_domain_splits(
    data_dir: str | Path,
    split_names: tuple[str, ...] = ("train", "validation"),
) -> dict[str, list[dict[str, Any]]]:
    """Load one JSONL file per split from ``data_dir``."""
    data_dir = Path(data_dir)
    return {
        split: read_domain_jsonl(data_dir / f"{split}.jsonl")
        for split in split_names
    }
