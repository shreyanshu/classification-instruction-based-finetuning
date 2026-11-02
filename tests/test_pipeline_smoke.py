from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from finetune_lab.common import read_json, write_json
from finetune_lab.instruction.inference import extract_json_object
from finetune_lab.instruction.train import CompletionOnlyCollator


class PipelineSmokeTests(unittest.TestCase):
    def test_common_helpers(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.json"
            write_json(path, {"ok": True})
            self.assertEqual(read_json(path), {"ok": True})

    def test_completion_collator_masks_padding(self) -> None:
        collator = CompletionOnlyCollator(pad_token_id=0)
        batch = collator(
            [
                {
                    "input_ids": [10, 11, 12],
                    "attention_mask": [1, 1, 1],
                    "labels": [-100, 20, 21],
                },
                {
                    "input_ids": [13, 14],
                    "attention_mask": [1, 1],
                    "labels": [-100, 22],
                },
            ]
        )
        self.assertEqual(tuple(batch["input_ids"].shape), (2, 3))
        self.assertEqual(batch["labels"][1].tolist(), [-100, 22, -100])
        self.assertEqual(batch["attention_mask"][1].tolist(), [1, 1, 0])

    def test_json_extraction(self) -> None:
        parsed = extract_json_object(
            'prefix ```json\n{"category": "billing", "priority": "high"}```'
        )
        self.assertEqual(parsed["category"], "billing")
        self.assertIsNone(extract_json_object("no JSON here"))


if __name__ == "__main__":
    unittest.main()
