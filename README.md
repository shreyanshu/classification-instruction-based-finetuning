# Fine-Tuning Lab

Two small, end-to-end fine-tuning examples built with **Hugging Face
Transformers**:

1. **Classification fine-tuning** — `distilbert-base-uncased` learns to route
   support tickets into `billing`, `technical`, or `account`.
2. **Instruction fine-tuning** — `Qwen/Qwen3-4B` learns to return structured
   triage JSON. The sample uses **LoRA**, with optional **4-bit QLoRA** for
   smaller GPUs.

The project intentionally implements the training loops with the standard
`Trainer` + `datasets` + `peft` APIs instead of a higher-level trainer. That
makes the differences between the two strategies visible.

## What each example teaches

| | Classification | Instruction |
| --- | --- | --- |
| Base model | DistilBERT | Qwen3-4B |
| Head | Sequence-classification head | Causal LM head |
| Input | Raw text | Chat messages (`system` / `user` / `assistant`) |
| Target | One integer label | A sequence of answer tokens |
| Loss | Cross-entropy on the class logits | Next-token loss on the answer only |
| Prompt tokens | N/A | Masked with `-100` so they do not contribute to loss |
| Fine-tuning | Full model | LoRA / 4-bit QLoRA adapter |
| Main metric | Accuracy + macro F1 | JSON validity + field accuracy |

## Verified sample run

Both pipelines were run end to end on the included synthetic data:

| Pipeline | Setup | Result |
| --- | --- | --- |
| DistilBERT | 4 epochs, CPU | validation accuracy `0.944`, test accuracy `1.0` |
| Qwen3-4B | 4-bit QLoRA, 3 epochs, RTX 5070 Ti Laptop | JSON validity `100%`, category accuracy `100%`, priority accuracy `77.8%` |

These numbers only demonstrate that the pipelines work. The dataset is tiny and
synthetic, so do not treat the scores as meaningful model quality.

## Requirements

- Python **3.11 or 3.12** is recommended. The existing `.venv` uses Python
  3.14 and has been verified.
- DistilBERT training: CPU is sufficient for the sample.
- Qwen training: an NVIDIA GPU is required. 4-bit QLoRA needs roughly 8 GB of
  VRAM or more; the exact amount depends on sequence length and settings.
- Disk: several GB for the Qwen base model, plus adapters and checkpoints.

> The existing `.venv` is configured with `torch 2.14.1+cu130` and
> `bitsandbytes 0.50.2`, which works on the RTX 50-series / Blackwell GPU in
> this environment. PyPI may install a CPU-only PyTorch build on Windows; if
> `torch.cuda.is_available()` is `False`, install the CUDA wheel explicitly.

## Setup

From the project root in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For 4-bit QLoRA, also install the optional dependency:

```powershell
pip install -e ".[qlora]"
```

For an NVIDIA GPU, replace the CPU PyTorch wheel if necessary:

```powershell
pip uninstall -y torch
pip install torch==2.14.1+cu130 --index-url https://download.pytorch.org/whl/cu130
```

Verify CUDA:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The current environment reports:

```text
2.14.1+cu130 True NVIDIA GeForce RTX 5070 Ti Laptop GPU
```

> PowerShell uses a backtick (`) for line continuation, not a backslash.

If you use a Hugging Face model that requires authentication:

```powershell
hf auth login
```

## 1. DistilBERT classification

Train with the included synthetic ticket dataset:

```powershell
python -m finetune_lab.classification.train
```

Defaults:

- Data: `data/classification/`
- Output: `artifacts/distilbert-ticket-classifier/`
- 4 epochs, batch size 16, learning rate `5e-5`

The script writes the model, tokenizer, label mapping, and `metrics.json`.
Run a prediction:

```powershell
python -m finetune_lab.classification.predict `
  --text "The export file is empty after I download it." `
         "Please refund the duplicate charge."
```

Machine-readable output:

```powershell
python -m finetune_lab.classification.predict `
  --text "I cannot reset my password." `
  --json
```

Useful options:

```powershell
python -m finetune_lab.classification.train `
  --model-name distilbert-base-uncased `
  --epochs 3 `
  --batch-size 8 `
  --max-length 128
```

## 2. Qwen3-4B instruction tuning

The default is LoRA on a CUDA GPU:

```powershell
python -m finetune_lab.instruction.train
```

For GPUs with limited memory, use 4-bit QLoRA:

```powershell
python -m finetune_lab.instruction.train --load-in-4bit
```

Defaults:

- Data: `data/instruction/`
- Base model: `Qwen/Qwen3-4B`
- Output: `artifacts/qwen3-4b-ticket-lora/`
- LoRA rank 16, alpha 32, 3 epochs
- Batch size 1 with 8 gradient-accumulation steps

A newer, non-thinking 4B checkpoint is also available:

```powershell
python -m finetune_lab.instruction.train `
  --model-name Qwen/Qwen3-4B-Instruct-2507 `
  --load-in-4bit
```

The adapter directory contains:

```text
adapter_config.json
adapter_model.safetensors
run_metadata.json
tokenizer files
```

Generate an answer:

```powershell
python -m finetune_lab.instruction.generate `
  --adapter-dir artifacts/qwen3-4b-ticket-lora `
  --load-in-4bit `
  --instruction "Triage this support ticket." `
  --input "I was charged twice for the same month."
```

Score the adapter on the held-out `test.jsonl`:

```powershell
python -m finetune_lab.instruction.evaluate `
  --adapter-dir artifacts/qwen3-4b-ticket-lora `
  --load-in-4bit
```

This writes `evaluation.json` and `test_predictions.jsonl` into the adapter
directory. The score checks:

- whether the output parses as JSON,
- whether `category` matches,
- whether `priority` matches.

The `summary` field is not scored because there are many valid paraphrases.

### How the completion-only loss works

For each example the script:

1. Formats the system/user/assistant messages with
   `tokenizer.apply_chat_template`.
2. Tokenizes the prompt separately from the full conversation.
3. Sets the label of every prompt token to `-100`.
4. Leaves normal token ids on the assistant answer.
5. Pads each batch and trains only on the unmasked answer tokens.

That is the key difference from classification: in classification every
example has one supervised label, while instruction tuning supervises a
variable-length sequence of answer tokens.

## Project layout

```text
.
├── data/
│   ├── classification/       # train.csv, validation.csv, test.csv
│   └── instruction/          # train.jsonl, validation.jsonl, test.jsonl
├── src/finetune_lab/
│   ├── classification/
│   │   ├── __init__.py       # CSV loading and label encoding
│   │   ├── train.py          # DistilBERT Trainer pipeline
│   │   └── predict.py        # Inference CLI
│   ├── instruction/
│   │   ├── __init__.py       # JSONL loading and chat formatting
│   │   ├── train.py          # Qwen LoRA/QLoRA Trainer pipeline
│   │   ├── inference.py      # Model loading, generation, JSON parsing
│   │   ├── generate.py       # Interactive-style generation CLI
│   │   └── evaluate.py       # Held-out generation evaluation
│   └── common.py             # Seeding, JSON helpers, precision helpers
├── tests/
├── pyproject.toml
└── requirements.txt
```

Run the data contract tests with:

```powershell
python -m unittest discover -s tests -v
```

## Using your own data

### Classification

Keep the same three filenames and columns. Labels are inferred from
`train.csv`, so you do not need to edit the code when changing classes. See
`data/README.md` for the schema.

### Instruction tuning

Keep `instruction`, optional `input`, and `output` fields. The output can be
free-form text, but the included evaluation expects JSON. If you change the
output format:

- update `DEFAULT_SYSTEM_PROMPT` in `src/finetune_lab/instruction/__init__.py`,
- update `evaluate.py` to score the fields you care about,
- keep `test.jsonl` out of training.

For a real task, a few hundred to a few thousand examples is a much better
starting point than the 30-example demo.

## Practical notes

- The sample data is synthetic and tiny. It proves the pipeline works; it does
  not produce a production-quality model.
- DistilBERT is a good CPU-friendly classification baseline. For a larger
  accuracy ceiling, try `bert-base-uncased`, `roberta-base`, or
  `microsoft/deberta-v3-base`.
- Qwen3-4B is trained with LoRA rather than full fine-tuning. Full fine-tuning
  a 4B model needs much more memory and is usually unnecessary for a first
  project.
- The same adapter can be loaded with or without `--load-in-4bit`. Use QLoRA
  at inference when GPU memory is tight.
- If you run out of memory, reduce `--max-length`, keep batch size at 1, and
  increase `--gradient-accumulation-steps`. QLoRA is the biggest single
  reduction.
- On native Windows, data-loader workers are intentionally set to `0`. If
  `bitsandbytes` gives trouble, WSL2 or Linux is the most predictable option.
- Qwen3 may enter a "thinking" mode. Generation defaults to non-thinking mode
  when the tokenizer supports the `enable_thinking` template flag; pass
  `--enable-thinking` to opt in.

## Command summary

```powershell
# Classification
python -m finetune_lab.classification.train
python -m finetune_lab.classification.predict --text "..."

# Instruction tuning
pip install -e ".[qlora]"
python -m finetune_lab.instruction.train --load-in-4bit
python -m finetune_lab.instruction.generate --instruction "..." --input "..." --load-in-4bit
python -m finetune_lab.instruction.evaluate --load-in-4bit
```

## References

- DistilBERT: <https://huggingface.co/distilbert-base-uncased>
- Qwen3-4B: <https://huggingface.co/Qwen/Qwen3-4B>
- PEFT LoRA and QLoRA: <https://huggingface.co/docs/peft>
- Transformers `Trainer`: <https://huggingface.co/docs/transformers/main_classes/trainer>
- Chat templates: <https://huggingface.co/docs/transformers/chat_templating>

