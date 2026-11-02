"""Pure data helpers for the DistilBERT sequence-classification example."""

from __future__ import annotations

import csv
from pathlib import Path

REQUIRED_COLUMNS = {"text", "label"}


def read_labeled_csv(path: str | Path) -> list[dict[str, str]]:
    """Read and validate a two-column ``text,label`` CSV file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Could not find dataset file: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path} is empty or has no header row.")

        columns = {name.strip() for name in reader.fieldnames}
        missing = REQUIRED_COLUMNS - columns
        if missing:
            raise ValueError(f"{path} is missing column(s): {sorted(missing)}")

        rows: list[dict[str, str]] = []
        for line_number, row in enumerate(reader, start=2):
            text = (row.get("text") or "").strip()
            label = (row.get("label") or "").strip().lower()
            if not text or not label:
                raise ValueError(
                    f"{path}:{line_number} has an empty text or label value."
                )
            rows.append({"text": text, "label": label})

    if not rows:
        raise ValueError(f"{path} contains no data rows.")
    return rows


def load_classification_splits(
    data_dir: str | Path,
    split_names: tuple[str, ...] = ("train", "validation"),
) -> dict[str, list[dict[str, str]]]:
    """Load one CSV per split from ``data_dir``."""
    data_dir = Path(data_dir)
    return {
        split: read_labeled_csv(data_dir / f"{split}.csv")
        for split in split_names
    }


def labels_from_rows(rows: list[dict[str, str]]) -> list[str]:
    """Build a stable, sorted label list from the training rows."""
    labels = sorted({row["label"] for row in rows})
    if len(labels) < 2:
        raise ValueError(
            "Classification training data must contain at least two labels."
        )
    return labels


def encode_labels(
    rows: list[dict[str, str]], label_to_id: dict[str, int], split_name: str
) -> list[dict[str, str | int]]:
    """Replace string labels with integer ids and reject unknown labels."""
    encoded: list[dict[str, str | int]] = []
    for row in rows:
        label = row["label"]
        if label not in label_to_id:
            raise ValueError(
                f"{split_name} contains label {label!r}, which is not present "
                f"in the training labels {sorted(label_to_id)}."
            )
        encoded.append({"text": row["text"], "label": label_to_id[label]})
    return encoded
