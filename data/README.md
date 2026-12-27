# Sample data

All three datasets are deliberately small and synthetic. They exercise the
training code end to end; they are not benchmarks and will not produce
generally useful models.

## `classification/`

CSV files with two columns:

| column | description |
| --- | --- |
| `text` | Support-ticket text |
| `label` | One of `billing`, `technical`, `account` |

- `train.csv`: 72 examples (24 per class)
- `validation.csv`: 18 examples used for model selection
- `test.csv`: 18 held-out examples for the final score

To use your own data, keep the same filenames and columns. Labels can change;
they are discovered from `train.csv`, and any validation/test label that does
not appear in training raises an error.

## `instruction/`

JSONL files. Each line is one object:

```json
{
  "instruction": "Triage this support ticket.",
  "input": "I was charged twice this month.",
  "output": "{\"category\": \"billing\", \"priority\": \"high\", \"summary\": \"Duplicate charge.\"}"
}
```

- `train.jsonl`: 30 examples
- `validation.jsonl`: 9 examples used for checkpoint selection
- `test.jsonl`: 9 held-out examples for generation scoring

The target is a JSON object with `category`, `priority`, and `summary`. The
system prompt in `src/finetune_lab/instruction/__init__.py` defines those
constraints. `input` may be omitted for tasks that do not need extra context.

For a real project, replace these files with your own examples. A few hundred
to a few thousand high-quality instructions is a more realistic starting point
for Qwen.

## `domain/`

Unlabelled JSONL files with retail-banking text. Each line is one passage:

```json
{
  "text": "A fixed deposit locks funds for a chosen tenure and pays a fixed interest rate.",
  "source": "deposits"
}
```

- `train.jsonl`: 40 passages
- `validation.jsonl`: 10 passages used for checkpoint selection
- `test.jsonl`: 10 held-out passages used for the final perplexity score

`text` is required. `source` is optional metadata used for inspection. The same
files feed both domain-adaptation examples:

- the MLM example masks tokens and trains an encoder;
- the generative example predicts the next token and trains a decoder.

The corpus has no labels because both objectives learn from the text itself. Do
not include `[MASK]` in the input; the MLM collator adds masking automatically,
and the generative example treats `[MASK]` as ordinary text.
