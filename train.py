#!/usr/bin/env python3
"""LoRA fine-tune Qwen2.5-0.5B-Instruct for invoice data extraction (skill #1).

What it does
------------
Reads dataset.jsonl (SFT format: instruction + input invoice text + output JSON)
and fine-tunes a LoRA adapter so the model reads invoice text and outputs
structured JSON with: vendor_name, invoice_number, invoice_date (YYYY-MM-DD),
currency, subtotal, tax_amount, total_amount, line_items. Missing fields -> null.

Runs on Kaggle (GPU T4 x2, 16 GB VRAM) inside the free quota.
Expected time: ~15-30 minutes for 3 epochs on 300 examples.

Usage (Kaggle notebook, GPU T4 x2):
    pip install -q "transformers>=4.46" "peft>=0.13" "trl>=0.12" "torchao>=0.16" datasets accelerate
    # torchao>=0.16 is required: Kaggle ships torchao 0.10.0, and peft
    # refuses anything below 0.16.0 (ImportError in get_peft_model).
    python train.py                      # train + evaluate the fine-tuned model
    python train.py --eval-base          # evaluate the BASE model only (no training)
    python train.py --eval-adapter ./output   # evaluate a saved adapter (no training)
    python train.py --no-eval            # train only

Outputs
-------
./output/  - LoRA adapter weights (adapter_model.safetensors + config),
             tokenizer files, and eval_results.json after evaluation.
Only the adapter is saved - never the full model weights. The adapter is
small (tens of MB) and is what gets published to GitHub (see README.md).
"""
import argparse
import json
import os
import re

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

FIELDS = [
    "vendor_name",
    "invoice_number",
    "invoice_date",
    "currency",
    "subtotal",
    "tax_amount",
    "total_amount",
    "line_items",
]


# ------------------------------------------------------------------ data
def load_sft_dataset(path):
    """dataset.jsonl -> HF dataset with 'prompt' and 'completion' columns.

    The prompt is the Qwen chat template applied to the user turn
    (instruction + invoice text); the completion is the JSON answer.
    trl trains on the completion tokens only for prompt-completion data.
    """
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    rows = {"prompt": [], "completion": []}
    with open(path, encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line)
            user_text = ex["instruction"].strip() + "\n\n" + ex["input"].strip()
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_text}],
                tokenize=False,
                add_generation_prompt=True,
            )
            rows["prompt"].append(prompt)
            rows["completion"].append(ex["output"].strip() + tokenizer.eos_token)
    return Dataset.from_dict(rows)


# ------------------------------------------------------------------ model
def load_model_and_tokenizer(adapter_path=None):
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16,  # T4 has no bf16; use fp16
        attn_implementation="sdpa",
        device_map="auto",
    )
    model.config.use_cache = False

    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
        print(f"Loaded adapter from {adapter_path}")
    return model, tokenizer


# ------------------------------------------------------------------ train
def train(args):
    model, tokenizer = load_model_and_tokenizer()
    train_ds = load_sft_dataset(args.data)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    sft_config = SFTConfig(
        output_dir=args.output_dir,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        num_train_epochs=args.epochs,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        logging_steps=10,
        save_strategy="epoch",
        max_length=1024,
        packing=False,
        completion_only_loss=True,
        fp16=True,  # T4: fp16, not bf16
        report_to=[],
        seed=42,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        processing_class=tokenizer,
    )
    trainer.train()

    # Save only the LoRA adapter (+ tokenizer). Never the full weights.
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"\nAdapter saved to {args.output_dir}")
    return model, tokenizer


# ------------------------------------------------------------------ eval
def extract_json(text):
    """Parse model output as JSON; tolerate trailing text after the object."""
    text = text.strip()
    try:
        return json.loads(text), True
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0)), True
        except json.JSONDecodeError:
            pass
    return None, False


def values_equal(a, b):
    """Exact match for strings; numbers compared to 2 decimal places."""
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(round(float(a), 2) - round(float(b), 2)) < 0.005
    return a == b


def line_items_equal(a, b):
    if a is None or b is None:
        return a is None and b is None
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if set(x) != set(y):
            return False
        if not all(values_equal(x[k], y[k]) for k in x):
            return False
    return True


def evaluate(model, tokenizer, eval_path, max_examples=None):
    model.eval()
    tokenizer.padding_side = "left"
    device = next(model.parameters()).device

    with open(eval_path, encoding="utf-8") as f:
        examples = [json.loads(line) for line in f]
    if max_examples:
        examples = examples[:max_examples]

    totals = {field: 0 for field in FIELDS}
    n_parse_ok = 0
    failures = []

    for ex in examples:
        user_text = ex["instruction"].strip() + "\n\n" + ex["input"].strip()
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False,  # greedy: deterministic scoring
                pad_token_id=tokenizer.eos_token_id,
            )
        gen = tokenizer.decode(
            out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )
        pred, ok = extract_json(gen)
        expected = json.loads(ex["output"])
        if ok:
            n_parse_ok += 1
        if pred is None:
            if len(failures) < 3:
                failures.append((expected, gen[:400]))
            continue
        for field in FIELDS:
            if field == "line_items":
                hit = line_items_equal(pred.get(field), expected.get(field))
            else:
                hit = values_equal(pred.get(field), expected.get(field))
            totals[field] += int(hit)
        if len(failures) < 3 and any(
            not values_equal(pred.get(f), expected.get(f))
            for f in FIELDS if f != "line_items"
        ):
            failures.append((expected, pred))

    n = len(examples)
    print(f"\n===== EVAL ({n} examples, {eval_path}) =====")
    print(f"JSON parse success : {n_parse_ok}/{n} ({100 * n_parse_ok / n:.1f}%)")
    mean_acc = 0.0
    for field in FIELDS:
        acc = 100 * totals[field] / n
        mean_acc += acc
        print(f"  {field:<16}: {totals[field]:>3}/{n}  ({acc:5.1f}%)")
    mean_acc /= len(FIELDS)
    print(f"Mean field accuracy: {mean_acc:.1f}%")

    if failures:
        print("\n--- sample failures (expected vs got) ---")
        for expected, got in failures[:3]:
            print("EXPECTED:", json.dumps(expected)[:300])
            print("GOT     :", str(got)[:300])
            print()

    return {
        "n": n,
        "parse_ok": n_parse_ok,
        "per_field": {f: totals[f] / n for f in FIELDS},
        "mean_field_accuracy": mean_acc / 100,
    }


# ------------------------------------------------------------------ main
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="dataset.jsonl", help="training file")
    p.add_argument("--eval-data", default="eval.jsonl", help="evaluation file")
    p.add_argument("--output-dir", default="./output", help="adapter output dir")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--max-eval", type=int, default=50,
                   help="max eval examples (default: all 50)")
    p.add_argument("--eval-base", action="store_true",
                   help="evaluate the base model only, no training")
    p.add_argument("--eval-adapter", default=None,
                   help="path to a saved adapter to evaluate (no training)")
    p.add_argument("--no-eval", action="store_true",
                   help="train only, skip evaluation")
    args = p.parse_args()

    if args.eval_base:
        print("Evaluating BASE model (no training)...")
        model, tokenizer = load_model_and_tokenizer()
        results = evaluate(model, tokenizer, args.eval_data, args.max_eval)
        print("\nBase-model results:", json.dumps(results, indent=2))
        print("\nTo compare: run `python train.py` then "
              "`python train.py --eval-adapter ./output` and compare the "
              "mean field accuracy above with the fine-tuned one.")
        return

    if args.eval_adapter:
        print(f"Evaluating adapter at {args.eval_adapter} (no training)...")
        model, tokenizer = load_model_and_tokenizer(args.eval_adapter)
        results = evaluate(model, tokenizer, args.eval_data, args.max_eval)
        print("\nAdapter results:", json.dumps(results, indent=2))
        return

    model, tokenizer = train(args)
    if args.no_eval:
        print("Skipped evaluation (--no-eval).")
        return
    results = evaluate(model, tokenizer, args.eval_data, args.max_eval)
    with open(os.path.join(args.output_dir, "eval_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nEval results written to {args.output_dir}/eval_results.json")


if __name__ == "__main__":
    main()
