# Skill #1 — Data Extraction from Documents (Invoices)

Fine-tune a small local model (Qwen2.5-0.5B-Instruct) with LoRA so it reads
invoice text and outputs structured JSON. This is the first of 8 in-demand
skills being trained into small models and published as open source.

**Status: published. Adapter on GitHub
([syedsenterprises/invoice-extraction-lora](https://github.com/syedsenterprises/invoice-extraction-lora));
full merged model on Hugging Face at
[https://huggingface.co/syedsenterprises/invoice-extraction-qwen2.5-0.5b](https://huggingface.co/syedsenterprises/invoice-extraction-qwen2.5-0.5b).
99.5% mean field accuracy on 50 held-out invoices.**

## What the model learns

Input: plain invoice text (any layout). Output: JSON with exactly these fields:

| Field | Type | Notes |
|---|---|---|
| `vendor_name` | string | |
| `invoice_number` | string or null | null when the invoice has none |
| `invoice_date` | string, `YYYY-MM-DD` | input dates come in many formats; output is always ISO |
| `currency` | `"INR"` or `"USD"` | |
| `subtotal` | number | sum of line totals |
| `tax_amount` | number or null | null when the invoice has no tax |
| `total_amount` | number | subtotal + tax (or subtotal when tax is null) |
| `line_items` | array of `{description, quantity, unit_price, line_total}` | |

Missing fields are **null, never invented**. That rule is in the instruction
of every training example.

## Files

| File | What it is |
|---|---|
| `dataset.jsonl` | 300 training examples, SFT format (`instruction` + `input` + `output`) |
| `eval.jsonl` | 50 held-out evaluation examples, same format |
| `generate_dataset.py` | The generator that made both files (re-run to regenerate) |
| `train.py` | LoRA fine-tuning + evaluation script |
| `test_one.py` | Run the trained adapter on one invoice (`python test_one.py test_invoice.txt`) |
| `test_invoice.txt` | A fresh test invoice, never seen in training |
| `adapter/` | The trained LoRA adapter (`adapter_model.safetensors`, config, tokenizer files) + `eval_results.json` |
| `README.md` | This file |

## The dataset

- **300 train + 50 eval**, generated synthetically with a fixed seed (42).
- **All vendors, buyers, items and amounts are fictional.** No real company
  names, no real personal data. Vendor names like "Sharma Trading Company"
  and "Bluepeak Office Supply" were invented for this dataset.
- **Currencies:** INR (143 train / 23 eval) and USD (157 train / 27 eval).
- **Varied input dates:** `12 Mar 2026`, `March 12, 2026`, `12/03/2026`,
  `2026-03-12`, `12th March 2026`, `12-Mar-2026`. Output is always
  `YYYY-MM-DD`.
- **Varied layouts:** labelled key-value blocks, table-style columns, and
  messy layouts with noise lines, wrapped descriptions and inconsistent
  spacing.
- **Amounts with commas** in the input (`1,30,134.94`); plain numbers in
  the JSON output.
- **Edge cases included:** no tax (46 train / 4 eval), no invoice number
  (29 train / 7 eval), 4–5 line items (100 train / 21 eval), explicit 0% tax.
- Every example was machine-checked: valid JSON, valid ISO dates, and
  arithmetic consistency (`line_total = qty × unit_price`,
  `subtotal = Σ line_total`, `total = subtotal + tax`).

## Run it on Kaggle

Training runs on Kaggle's free GPU, **not** on a laptop (a 4 GB laptop GPU
cannot train even a 0.5B model comfortably; Kaggle's T4 can).

1. Go to [kaggle.com](https://www.kaggle.com) → **Create → New Notebook**.
2. In the notebook settings (right panel), set **Accelerator → GPU T4 x2**.
   (Two T4s, 16 GB VRAM each. The script fits easily on one; the second is
   used automatically if present.)
3. Upload `dataset.jsonl`, `eval.jsonl` and `train.py` to the notebook
   (Add data → Upload, or drag the files into the notebook file browser).
4. In the first cell, install the dependencies:
   ```python
   !pip install -q "transformers>=4.46" "peft>=0.13" "trl>=0.12" "torchao>=0.16" datasets accelerate
   ```
   Note: `torchao>=0.16` is required — the first run on 10 Dec 2026 failed
   because Kaggle's image ships torchao 0.10.0 and the installed peft
   refuses anything below 0.16.0 (`ImportError` in `get_peft_model`).
5. Run the training:
   ```python
   !python train.py
   ```
   This trains the LoRA adapter (3 epochs) and then evaluates it on
   `eval.jsonl`. **Expected time: roughly 15–30 minutes.** The free Kaggle
   quota is 30 GPU-hours per week, so one run uses under 2% of it.
6. When it finishes, download the `output/` folder from the notebook.
   It contains the LoRA adapter (`adapter_model.safetensors` + config),
   the tokenizer files, and `eval_results.json`.

### Training settings

- Base model: **Qwen/Qwen2.5-0.5B-Instruct**
- LoRA: r=16, alpha=32, dropout 0.05, targeting all attention + MLP
  projections (`q/k/v/o/gate/up/down`)
- Batch 4 per device × grad-accum 4, lr 2e-4, cosine schedule, 3 epochs,
  max sequence length 1024, fp16 (T4 has no bf16 support)
- Only the adapter is saved — about 9M trainable parameters, tens of MB.

## Evaluate

`train.py` evaluates automatically after training. It generates JSON for
each of the 50 eval invoices (greedy decoding, deterministic) and reports:

- **JSON parse success rate** — did the output parse as JSON at all?
- **Per-field exact-match accuracy** for all 8 fields (numbers compared to
  2 decimal places; `line_items` must match as a whole array).
- **Mean field accuracy** — the single number to compare.

To see what the fine-tune actually added, compare against the base model:

```python
!python train.py --eval-base            # base Qwen2.5-0.5B-Instruct, no training
!python train.py --eval-adapter ./output  # the fine-tuned adapter
```

The base model will score low (it has never been taught this exact JSON
schema); the fine-tuned model should score far higher. If the fine-tuned
mean accuracy is not clearly above the base, something is wrong — check the
sample failures printed at the end of the eval output.

Other options: `--epochs N`, `--max-eval N` (evaluate on fewer examples),
`--no-eval` (train only), `--output-dir PATH`.

## Results (trained 10 Dec 2026, Kaggle GPU T4 x2)

- **Mean field accuracy: 99.5%** on the 50 held-out eval invoices.
- JSON parse success: 50/50 (100%). Every field 100% except `line_items`
  at 96% (48/50).
- Training: 300 examples, 3 epochs, 57 steps in ~3 minutes. Loss fell
  from 0.016 to 0.0006.
- Live test on a brand-new invoice (Metro Office Mart, never seen in
  training): all 8 fields extracted correctly, including converting
  "12 Mar 2026" to "2026-03-12". Reproduce it with
  `python test_one.py test_invoice.txt` (needs the adapter in `adapter/`).
- The merged model on Hugging Face was trained again in a fresh Kaggle
  session (same script, same data) and scored **99.8%** mean field
  accuracy on the same 50 eval invoices (line_items 49/50).

## Usage

Load the adapter and extract from one invoice:

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

BASE = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(
    BASE, torch_dtype=torch.float16, device_map="auto")
model = PeftModel.from_pretrained(model, "./adapter")
model.eval()

INSTRUCTION = ("Extract the structured data from this invoice and output it "
    "as JSON with the following fields: vendor_name, invoice_number, "
    "invoice_date (YYYY-MM-DD), currency, subtotal, tax_amount, "
    "total_amount, line_items (an array of objects with description, "
    "quantity, unit_price, line_total). Use null for any field that is "
    "missing from the invoice. Do not invent values.")

invoice_text = open("invoice.txt").read()
prompt = tokenizer.apply_chat_template(
    [{"role": "user", "content": INSTRUCTION + "\n\n" + invoice_text}],
    tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=512, do_sample=False,
                     pad_token_id=tokenizer.eos_token_id)
print(tokenizer.decode(
    out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

Or use the ready-made script (same thing, one command):

```bash
python test_one.py test_invoice.txt
```

## Step-by-step guide

1. Install Python 3.10+ and the dependencies:
   `pip install torch transformers peft accelerate`
2. Clone this repo. The adapter is in `adapter/`; the base model
   downloads automatically from Hugging Face on first run (~1 GB).
3. Put your invoice text in a plain `.txt` file (copy-paste from a PDF,
   or the output of your OCR tool).
4. Run `python test_one.py your-invoice.txt`.
5. The script prints the extracted JSON. Check it against the invoice —
   especially the amounts — before using it anywhere important.

For many invoices, loop over your files (one call per invoice). The model
handles one invoice per call; there is no built-in batching.

## Pros

- **Accurate on clean invoices:** 99.5% mean field accuracy on 50
  held-out invoices; 100% on every field except line items (96%).
- **Small and fast:** 0.5B base model + a 33 MB adapter. Loads in seconds
  on a GPU and runs on a laptop CPU too.
- **Free and open source (Apache 2.0):** no per-document fee, no API key,
  no vendor lock-in.
- **Private:** runs entirely on your own machine. Invoice data never
  leaves your computer.
- **Handles real-world messiness:** multiple date formats, amounts with
  commas, missing fields (returns null, never invents a value), INR and USD.
- **Reproducible:** dataset, generator, training script and eval results
  are all in this repo.

## Cons

- **Invoices only.** Receipts, purchase orders, contracts and other
  documents need their own training.
- **Synthetic training data.** Real invoices are messier (scans,
  handwriting, stamps, logos). Expect lower accuracy on real-world scans
  until real (anonymised) data is added.
- **One invoice per call.** No built-in batching; processing many invoices
  means looping, which is slower than a batched pipeline.
- **1024-token limit.** A very long invoice (many pages, dozens of line
  items) may not fit in one call.
- **Needs a human check.** Do not use the output for tax or payment
  decisions without a person verifying the amounts.

## Machine requirements

### To use the model (inference)

- Python 3.10 or newer.
- RAM: 8 GB minimum, 16 GB recommended.
- GPU (optional but faster): any GPU with 2 GB or more VRAM. The model
  is ~1 GB in fp16.
- CPU only: works, but slower than GPU (expect roughly tens of seconds
  per invoice on a modern laptop CPU — not measured precisely).
- Disk: ~2 GB for the base model, adapter, and Python packages.
- Internet: only for the first download of the base model from Hugging
  Face (~1 GB). After that, it runs fully offline.

### To train it yourself (fine-tuning)

- A GPU with at least 8 GB VRAM (a Kaggle free T4, 16 GB, was used here).
  A 4 GB laptop GPU cannot train even a 0.5B model comfortably.
- 16 GB RAM, ~5 GB disk.
- Kaggle's free GPU (30 hours/week) is enough — one training run took
  ~3 minutes.

## Publish (open source)

**Hugging Face — done, for the full model:**

- Merged model (base + adapter, ~1 GB) is live at
  [https://huggingface.co/syedsenterprises/invoice-extraction-qwen2.5-0.5b](https://huggingface.co/syedsenterprises/invoice-extraction-qwen2.5-0.5b).
  Use it directly with `transformers` — no adapter step needed. The
  GitHub repo above still holds the adapter, code and dataset.

**GitHub — yes, this is where the contribution goes:**

- `train.py`, `generate_dataset.py`, `README.md`
- `dataset.jsonl` and `eval.jsonl` (synthetic data, safe to share)
- The LoRA adapter from `output/` (`adapter_model.safetensors`,
  `adapter_config.json`, tokenizer files) — tens of MB, fits GitHub fine.

**GitHub — no, never:**

- Full model weights. A merged 0.5B model is ~1 GB and GitHub caps single
  files at 100 MB. Anyone who wants the full model can load the base model
  from Hugging Face and apply the adapter.

### Licence

- Base model **Qwen2.5-0.5B-Instruct is Apache 2.0**, which allows
  fine-tuning, redistribution and commercial use. Credit Qwen in the README.
- Publish the adapter, code and dataset under **Apache 2.0** as well, so
  everything stays compatible.
- The dataset is synthetic and fictional, so there are no privacy or
  copyright issues in sharing it.

## Limitations — read before trusting the model

- The training data is **synthetic**: real invoices are messier (scans,
  handwriting, stamps, logos, multi-page, tables split across pages).
  Expect lower accuracy on real-world scans until real (anonymised) data
  is added.
- The model only handles **invoices**. Receipts, purchase orders and
  contracts are different document types and need their own datasets.
- Numbers are only as good as the input text. If the invoice text itself
  is wrong (bad OCR), the output will be wrong.
- Do not use the output for financial or tax decisions without a human
  checking it. This is a demo-grade skill, not an audited product.
- The eval set is only 50 examples. A high score there is encouraging,
  not proof.

## Next steps

1. ~~Run `train.py` on Kaggle and record the eval numbers.~~ Done — 99.5%.
2. ~~Publish the adapter + code + dataset to GitHub.~~ Done —
   [syedsenterprises/invoice-extraction-lora](https://github.com/syedsenterprises/invoice-extraction-lora).
   Full merged model also on Hugging Face —
   [syedsenterprises/invoice-extraction-qwen2.5-0.5b](https://huggingface.co/syedsenterprises/invoice-extraction-qwen2.5-0.5b).
3. Skill #2 in the sequence: customer-support Q&A for one business.
