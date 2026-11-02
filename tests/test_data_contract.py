from __future__ import annotations

import json
import unittest
from collections import Counter
from pathlib import Path

from finetune_lab.classification import (
    encode_labels,
    labels_from_rows,
    load_classification_splits,
)
from finetune_lab.instruction import (
    build_messages,
    build_user_content,
    load_instruction_splits,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ClassificationDataTests(unittest.TestCase):
    def test_splits_have_expected_shape(self) -> None:
        splits = load_classification_splits(
            PROJECT_ROOT / "data" / "classification",
            ("train", "validation", "test"),
        )
        self.assertEqual(len(splits["train"]), 72)
        self.assertEqual(len(splits["validation"]), 18)
        self.assertEqual(len(splits["test"]), 18)

        labels = labels_from_rows(splits["train"])
        self.assertEqual(labels, ["account", "billing", "technical"])
        self.assertEqual(
            Counter(row["label"] for row in splits["train"]),
            {"billing": 24, "technical": 24, "account": 24},
        )

    def test_labels_encode_and_unknown_labels_fail(self) -> None:
        rows = load_classification_splits(
            PROJECT_ROOT / "data" / "classification",
            ("train",),
        )["train"]
        labels = labels_from_rows(rows)
        label_to_id = {label: index for index, label in enumerate(labels)}
        encoded = encode_labels(rows[:2], label_to_id, "train")
        self.assertTrue(all(isinstance(row["label"], int) for row in encoded))

        with self.assertRaises(ValueError):
            encode_labels(
                [{"text": "hello", "label": "unexpected"}],
                label_to_id,
                "test",
            )


class InstructionDataTests(unittest.TestCase):
    def test_splits_are_valid_jsonl(self) -> None:
        splits = load_instruction_splits(
            PROJECT_ROOT / "data" / "instruction",
            ("train", "validation", "test"),
        )
        self.assertEqual(len(splits["train"]), 30)
        self.assertEqual(len(splits["validation"]), 9)
        self.assertEqual(len(splits["test"]), 9)

        for rows in splits.values():
            for row in rows:
                parsed = json.loads(row["output"])
                self.assertEqual(
                    set(parsed), {"category", "priority", "summary"}
                )
                self.assertIn(
                    parsed["category"], {"billing", "technical", "account"}
                )
                self.assertIn(
                    parsed["priority"], {"low", "medium", "high"}
                )

    def test_chat_messages_use_expected_roles(self) -> None:
        record = {
            "instruction": "Triage this ticket.",
            "input": "My card was declined.",
            "output": '{"category": "billing"}',
        }
        messages = build_messages(record)
        self.assertEqual(
            [message["role"] for message in messages],
            ["system", "user", "assistant"],
        )
        self.assertIn("My card was declined.", messages[1]["content"])
        self.assertIn("Input:", build_user_content("Triage", "hello"))


if __name__ == "__main__":
    unittest.main()
