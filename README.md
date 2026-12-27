# Fine-Tuning Lab

Four small, end-to-end fine-tuning examples built with **Hugging Face
Transformers**:

1. **Classification fine-tuning** — `distilbert-base-uncased` learns to route
   support tickets into `billing`, `technical`, or `account`.
2. **Instruction fine-tuning** — `Qwen/Qwen3-4B` learns to return structured
   triage JSON. The sample uses **LoRA**, with optional **4-bit QLoRA** for
   smaller GPUs.
3. **Domain-specific fine-tuning** — `distilbert-base-uncased` is adapted to
   retail-banking language with **masked language modeling (MLM)** on unlabelled
   policy text. This is domain-adaptive continued pretraining rather than task
   fine-tuning.
4. **Generative domain adaptation** — `HuggingFaceTB/SmolLM2-135M` continues
   pretraining on the same banking corpus with **LoRA**, then generates
   domain-style text. This is the decoder-only counterpart to the MLM example.

The project intentionally implements the training loops with the standard
`Trainer` + `datasets` + `peft` APIs instead of a higher-level trainer. That
makes the differences between the four strategies visible.

## What each example teaches

| | Classification | Instruction | Domain (MLM) | Domain (generative) |
| --- | --- | --- | --- | --- |
| Base model | DistilBERT | Qwen3-4B | DistilBERT | SmolLM2-135M |
| Head | Sequence-classification head | Causal LM head | Masked LM head | Causal LM head |
| Input | Raw text | Chat messages (`system` / `user` / `assistant`) | Unlabelled domain text | Unlabelled domain text |
| Target | One integer label | A sequence of answer tokens | Randomly masked tokens | Next token at every position |
| Loss | Cross-entropy on the class logits | Next-token loss on the answer only | Cross-entropy on the masked tokens | Next-token loss on all tokens |
| Prompt tokens | N/A | Masked with `-100` so they do not contribute to loss | N/A | N/A |
| Fine-tuning | Full model | LoRA / 4-bit QLoRA adapter | Full model, continued pretraining | LoRA, continued pretraining |
| Main metric | Accuracy + macro F1 | JSON validity + field accuracy | Masked accuracy + perplexity | Held-out perplexity + samples |

## Verified sample run

All four pipelines were run end to end on the included synthetic data:

| Pipeline | Setup | Result |
| --- | --- | --- |
| DistilBERT | 4 epochs, CPU | validation accuracy `0.944`, test accuracy `1.0` |
| Qwen3-4B | 4-bit QLoRA, 3 epochs, RTX 5070 Ti Laptop | JSON validity `100%`, category accuracy `100%`, priority accuracy `77.8%` |
| DistilBERT MLM adaptation | 4 epochs, GPU | validation loss `3.03` → `2.43`; masked accuracy `0.41` → `0.45`; test perplexity `11.27` |
| SmolLM2-135M generative adaptation | 5 epochs, LoRA, GPU | validation perplexity `41.73` → `28.69`; test perplexity `70.71` → `47.08` (`evaluate.py`) |

These numbers only demonstrate that the pipelines work. MLM evaluation masks a
random 15% of tokens on every pass, and the generative model is only 135M
parameters, so the domain-adaptation scores vary and are not meaningful model
quality. The datasets are tiny and synthetic.

## Requirements

- Python **3.11 or 3.12** is recommended. The existing `.venv` uses Python
  3.14 and has been verified.
- DistilBERT training (classification and MLM domain adaptation): CPU is
  sufficient for the sample.
- Generative domain adaptation (SmolLM2-135M LoRA): CPU works but a GPU is
  recommended; the included corpus trains in well under a minute on a GPU.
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

## 3. Domain-specific fine-tuning (MLM adaptation)

The third example adapts `distilbert-base-uncased` to retail-banking language
with masked language modeling. This is **continued pretraining**, not task
fine-tuning: the model learns domain vocabulary and phrasing from the text
itself, without class labels.

Train with the included synthetic banking corpus:

```powershell
python -m finetune_lab.domain.train
```

Defaults:

- Data: `data/domain/`
- Output: `artifacts/distilbert-banking-domain-mlm/`
- 4 epochs, batch size 16, learning rate `5e-5`, 15% masking

The script evaluates the base model first, then trains and evaluates the adapted
model. It reports masked-token accuracy and perplexity, writes `metrics.json`
and `run_metadata.json`, and saves the model and tokenizer. MLM masks a random
set of tokens on each evaluation pass, so the scores vary slightly between runs.

Inspect the learned vocabulary with a fill-mask prompt. The text must contain
exactly one `[MASK]`:

```powershell
python -m finetune_lab.domain.predict `
  --text "The borrower requested foreclosure of the personal [MASK]."
```

Example output after the default run:

```text
The borrower requested foreclosure of the personal [MASK].
  1. loan                 0.5471
  2. mortgage             0.0547
  3. account              0.0316
```

More probes:

```powershell
python -m finetune_lab.domain.predict --text "A [MASK] is a formal dispute raised when a cardholder does not recognise a card transaction."
python -m finetune_lab.domain.predict --text "A fixed deposit usually pays a higher interest rate than a savings [MASK]."
```

Machine-readable output:

```powershell
python -m finetune_lab.domain.predict `
  --text "The bank may charge a foreclosure fee when a borrower repays the outstanding [MASK] early." `
  --json
```

### Domain adaptation vs. task fine-tuning

- **Classification** teaches a classification head to map text to labels.
- **Instruction tuning** teaches a generative model to follow a prompt.
- **Domain adaptation** teaches a language model the vocabulary and writing
  style of a field such as banking, law, or medicine. It is usually a first
  stage; add a labelled head or an instruction stage afterwards if you need a
  specific task.

The adapted encoder can be used as a starting checkpoint for the classification
example:

```powershell
python -m finetune_lab.classification.train `
  --model-name artifacts/distilbert-banking-domain-mlm
```

## 4. Generative domain adaptation (SmolLM2 + LoRA)

The fourth example uses the same unlabelled `data/domain/` corpus but trains a
decoder-only causal LM. Every token is a next-token target, so the adapted model
can generate domain-style text instead of only filling in masks.

Train with the included banking corpus:

```powershell
python -m finetune_lab.domain.generative.train
```

Defaults:

- Data: `data/domain/`
- Base model: `HuggingFaceTB/SmolLM2-135M`
- Output: `artifacts/smollm2-135m-banking-domain-lora/`
- LoRA rank 16, alpha 32, 5 epochs
- Batch size 4 with 2 gradient-accumulation steps
- Max length 256

The script records baseline and adapted validation/test perplexity, writes
`metrics.json` and `run_metadata.json`, and saves the adapter and tokenizer. The
adapter adds about 4.9M trainable parameters to the 135M base model.

Generate a continuation:

```powershell
python -m finetune_lab.domain.generative.generate `
  --prompt "A fixed deposit locks funds for a chosen tenure and pays" `
  --max-new-tokens 40
```

Example output after the default run:

```text
interest on the principal. The interest rate is fixed and the principal is not changed.

Fixed deposit

A fixed deposit is a savings account that pays a fixed interest rate. The interest rate
```

Use `--base-only` to compare against the unadapted model, and
`--temperature 0.8` to sample instead of using greedy decoding.

Score the adapter on `test.jsonl` with token-weighted perplexity:

```powershell
python -m finetune_lab.domain.generative.evaluate
```

This writes `evaluation.json` and reports base perplexity `70.71` → adapted
`47.08`, about a 33% reduction.

### MLM vs. next-token adaptation

- **MLM** is encoder-only and masked-token based. Use it when the downstream
  task needs an encoder: classification, retrieval, embeddings, or token
  tagging. It cannot generate free-form text.
- **Next-token** adaptation is decoder-only and generative. Use it when the
  downstream model must write text, summarize, or chat.
- Both examples reuse the same JSONL passages; only the objective and model
  architecture change.

## Project layout

```text
.
├── data/
│   ├── classification/       # train.csv, validation.csv, test.csv
│   ├── instruction/          # train.jsonl, validation.jsonl, test.jsonl
│   └── domain/               # train.jsonl, validation.jsonl, test.jsonl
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
│   ├── domain/
│   │   ├── __init__.py       # Domain JSONL loading and validation
│   │   ├── train.py          # DistilBERT MLM adaptation
│   │   ├── predict.py        # Fill-mask CLI
│   │   └── generative/
│   │       ├── lm.py         # Causal-LM collator, perplexity, generation
│   │       ├── train.py      # SmolLM2 LoRA adaptation
│   │       ├── evaluate.py   # Base vs adapted perplexity
│   │       └── generate.py   # Prompt-continuation CLI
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

### Domain adaptation

Keep `train.jsonl` and `validation.jsonl` (and optionally `test.jsonl`) with one
JSON object per line:

```json
{"text": "A fixed deposit locks funds for a chosen tenure and pays a fixed interest rate.", "source": "deposits"}
```

`text` is required and `source` is an optional inspection tag. Both domain
examples read the `text` field. The corpus is unlabelled: use policy documents,
product manuals, support macros, or other in-domain prose. Do not put `[MASK]`
tokens in the training text; the MLM collator adds masking automatically. For a
real domain model, a few thousand passages is a more realistic starting point
than the 60-passage demo.

Both domain examples read these files. Use `finetune_lab.domain.train` when you
need an encoder for classification, retrieval, or embeddings, and
`finetune_lab.domain.generative.train` when you need a model that can generate
text.

If you need a classifier after MLM adaptation, pass the adapted directory to
`--model-name` in the classification example. For generation, use the
`domain.generative.generate` CLI.

## Practical notes

- The sample data is synthetic and tiny. It proves the pipeline works; it does
  not produce a production-quality model.
- DistilBERT is a good CPU-friendly classification baseline. For a larger
  accuracy ceiling, try `bert-base-uncased`, `roberta-base`, or
  `microsoft/deberta-v3-base`.
- Domain adaptation benefits more from additional in-domain text than from
  additional epochs. The 60-passage banking corpus is deliberately small; use
  the domain scores as a pipeline check, not a benchmark.
- MLM evaluation masks a random 15% of tokens on every pass. Compare the
  baseline and adapted metrics, and expect small run-to-run variation.
- The generative example uses SmolLM2-135M with LoRA. A 135M model is
  intentionally tiny; its samples demonstrate the pipeline, not production
  quality.
- `domain.generative.evaluate` reports token-weighted perplexity. Training
  metrics come from the Trainer and can differ slightly because batches are
  averaged differently.
- For better generation quality, increase the corpus size first, then try a
  larger base model such as Qwen2.5-0.5B or Qwen3-4B.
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

# Domain adaptation (encoder, MLM)
python -m finetune_lab.domain.train
python -m finetune_lab.domain.predict --text "The borrower requested foreclosure of the personal [MASK]."

# Generative domain adaptation (decoder, LoRA)
python -m finetune_lab.domain.generative.train
python -m finetune_lab.domain.generative.generate --prompt "A fixed deposit locks funds for a chosen tenure and pays"
python -m finetune_lab.domain.generative.evaluate
```

## References

- DistilBERT: <https://huggingface.co/distilbert-base-uncased>
- SmolLM2-135M: <https://huggingface.co/HuggingFaceTB/SmolLM2-135M>
- Qwen3-4B: <https://huggingface.co/Qwen/Qwen3-4B>
- PEFT LoRA and QLoRA: <https://huggingface.co/docs/peft>
- Masked language modeling: <https://huggingface.co/docs/transformers/tasks/masked_language_modeling>
- Transformers `Trainer`: <https://huggingface.co/docs/transformers/main_classes/trainer>
- Chat templates: <https://huggingface.co/docs/transformers/chat_templating>

