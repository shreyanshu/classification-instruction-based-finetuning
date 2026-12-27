from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from finetune_lab.common import read_json, write_json
from finetune_lab.domain.generative.lm import (
    DocumentCollator,
    perplexity_from_loss,
    tokenize_document,
)
from finetune_lab.domain.train import add_perplexity, compute_metrics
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

    def test_domain_metrics_ignore_unmasked_tokens(self) -> None:
        predictions = np.array([[1, 2, 3], [4, 5, 6]])
        labels = np.array([[-100, 2, 9], [-100, -100, -100]])
        metrics = compute_metrics((predictions, labels))
        self.assertEqual(metrics["masked_accuracy"], 0.5)

    def test_perplexity_from_loss(self) -> None:
        metrics = {"eval_loss": 0.0}
        add_perplexity(metrics, "eval")
        self.assertEqual(metrics["eval_perplexity"], 1.0)

    def test_generative_collator_masks_padding(self) -> None:
        collator = DocumentCollator(pad_token_id=0)
        batch = collator(
            [
                {
                    "input_ids": [10, 11, 12],
                    "attention_mask": [1, 1, 1],
                    "labels": [10, 11, 12],
                },
                {
                    "input_ids": [13, 14],
                    "attention_mask": [1, 1],
                    "labels": [13, 14],
                },
            ]
        )
        self.assertEqual(tuple(batch["input_ids"].shape), (2, 3))
        self.assertEqual(batch["labels"][1].tolist(), [13, 14, -100])
        self.assertEqual(batch["attention_mask"][1].tolist(), [1, 1, 0])

    def test_generative_tokenizer_appends_eos(self) -> None:
        class FakeTokenizer:
            eos_token_id = 2

            def __call__(self, text, **kwargs):
                return {"input_ids": [10, 11]}

        encoded = tokenize_document(
            "a domain passage", FakeTokenizer(), max_length=8
        )
        self.assertEqual(encoded["input_ids"], [10, 11, 2])
        self.assertEqual(encoded["labels"], [10, 11, 2])

    def test_generative_perplexity_from_loss(self) -> None:
        self.assertEqual(perplexity_from_loss(0.0), 1.0)
        self.assertEqual(perplexity_from_loss(1000.0), float("inf"))


if __name__ == "__main__":
    unittest.main()
