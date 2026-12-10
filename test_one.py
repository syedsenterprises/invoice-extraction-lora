#!/usr/bin/env python3
"""Test the fine-tuned invoice extractor on one invoice.

Usage: python test_one.py test_invoice.txt
Loads the LoRA adapter from ./output and prints the extracted JSON.
Uses the exact instruction the model was trained with.
"""
import argparse
import json

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

INSTRUCTION = (
    "Extract the structured data from this invoice and output it as JSON "
    "with the following fields: vendor_name, invoice_number, invoice_date "
    "(YYYY-MM-DD), currency, subtotal, tax_amount, total_amount, line_items "
    "(an array of objects with description, quantity, unit_price, line_total). "
    "Use null for any field that is missing from the invoice. Do not invent values."
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("invoice_file", help="plain-text invoice to extract from")
    p.add_argument("--adapter", default="./adapter",
                   help="path to the saved LoRA adapter")
    args = p.parse_args()

    with open(args.invoice_file, encoding="utf-8") as f:
        invoice_text = f.read()

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        device_map="auto",
    )
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    user_text = INSTRUCTION + "\n\n" + invoice_text.strip()
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    gen = tokenizer.decode(
        out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
    )
    print("=== MODEL OUTPUT ===")
    print(gen)
    try:
        parsed = json.loads(gen.strip())
        print("\n=== PARSED JSON (valid) ===")
        print(json.dumps(parsed, indent=2))
    except json.JSONDecodeError:
        print("\n(output did not parse as JSON)")


if __name__ == "__main__":
    main()
