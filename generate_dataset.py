#!/usr/bin/env python3
"""Generate a synthetic invoice dataset for SFT (skill #1: data extraction).

Outputs (in this directory):
  dataset.jsonl  - 300 training examples
  eval.jsonl     - 50 held-out evaluation examples

Every example is SFT format:
  {"instruction": ..., "input": <invoice text>, "output": <JSON string>}

All vendors, buyers, items and numbers are fictional. No real company names,
no real personal data. Currency is INR or USD. Dates appear in varied formats
in the input; the output always uses YYYY-MM-DD. Missing fields are null.
"""
import json
import os
import random
from datetime import date, timedelta

random.seed(42)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

INSTRUCTION = (
    "Extract the structured data from this invoice and output it as JSON with the following fields: "
    "vendor_name, invoice_number, invoice_date (YYYY-MM-DD), currency, subtotal, tax_amount, "
    "total_amount, line_items (an array of objects with description, quantity, unit_price, line_total). "
    "Use null for any field that is missing from the invoice. Do not invent values."
)

# ---------------------------------------------------------------- vendors
# (name, currency, city) - all fictional
VENDORS = [
    ("Sharma Trading Company", "INR", "Hyderabad"),
    ("Kaveri Office Supplies", "INR", "Bengaluru"),
    ("Narmada Electronics Pvt. Ltd.", "INR", "Pune"),
    ("Deccan Stationery House", "INR", "Hyderabad"),
    ("Apex Computer Peripherals", "INR", "Mumbai"),
    ("Sri Lakshmi Traders", "INR", "Vijayawada"),
    ("Himalaya Print Solutions", "INR", "New Delhi"),
    ("Godavari Textiles", "INR", "Rajahmundry"),
    ("Vindhya Hardware Stores", "INR", "Indore"),
    ("Malabar Spices Export Co.", "INR", "Kochi"),
    ("Coastal Packaging Industries", "INR", "Chennai"),
    ("Sunrise Paper Mart", "INR", "Jaipur"),
    ("Bluepeak Office Supply", "USD", "Denver"),
    ("Northgate Electronics LLC", "USD", "Austin"),
    ("Summit Paper Company", "USD", "Portland"),
    ("Cedar Ridge Hardware", "USD", "Nashville"),
    ("Lakeside Print Works", "USD", "Chicago"),
    ("Prairie State Supplies", "USD", "Omaha"),
    ("Ironwood Tools Inc.", "USD", "Detroit"),
    ("Silverline Logistics LLC", "USD", "Atlanta"),
    ("Brightpath Consulting Group", "USD", "Seattle"),
    ("Clearwater Business Labs", "USD", "Tampa"),
    ("Redwood Furniture Co.", "USD", "Sacramento"),
    ("Maple Grove Foods", "USD", "Burlington"),
]

BUYERS = [
    "Accounts Department",
    "Green Valley School",
    "City Central Library",
    "Sunrise Clinic",
    "Blue Hills Hotel",
    "Riverdale College",
    "Northside Community Centre",
    "Hilltop Dental Care",
]

# (description, INR low, INR high, USD low, USD high)
ITEMS = [
    ("A4 Copier Paper (500 sheets)", 240, 320, 6, 9),
    ("Ballpoint Pens (Box of 50)", 180, 260, 5, 8),
    ("Stapler - Heavy Duty", 450, 650, 12, 20),
    ("Printer Toner Cartridge", 2200, 3800, 45, 75),
    ("Wireless Mouse", 550, 950, 12, 22),
    ("USB-C Cable (1m)", 299, 499, 8, 14),
    ("Desk Organizer", 350, 700, 9, 16),
    ("Filing Cabinet (4 Drawer)", 6500, 9500, 140, 220),
    ("Whiteboard Markers (Pack of 8)", 240, 380, 6, 10),
    ("Sticky Notes (Pack of 12)", 180, 300, 4, 7),
    ("Laptop Charger 65W", 1200, 1800, 25, 40),
    ("HDMI Cable (2m)", 450, 750, 10, 16),
    ("External Hard Drive 1TB", 4200, 5800, 55, 85),
    ("Bluetooth Keyboard", 1100, 1900, 28, 45),
    ("Webcam HD 1080p", 1800, 2800, 35, 60),
    ("Monitor Stand", 900, 1500, 22, 38),
    ("Power Strip (6 Socket)", 650, 950, 14, 24),
    ("SSD 512GB", 3800, 5200, 45, 70),
    ("Website Maintenance (Monthly)", 5000, 12000, 120, 300),
    ("Logo Design", 8000, 15000, 200, 450),
    ("SEO Audit", 6000, 10000, 150, 300),
    ("Consulting Hours", 1500, 3000, 40, 90),
    ("Software Licence (Annual)", 9000, 20000, 199, 499),
    ("Cloud Hosting (Monthly)", 2500, 6000, 50, 150),
    ("Delivery Charges", 150, 500, 8, 25),
    ("Installation Service", 1000, 2500, 25, 60),
    ("Office Chair (Ergonomic)", 5500, 8500, 120, 210),
    ("Meeting Room Table", 12000, 18000, 260, 420),
    ("LED Desk Lamp", 700, 1200, 15, 28),
]

MONTHS_FULL = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
MONTHS_SHORT = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]


def fmt_inr(n):
    """Format a number with Indian digit grouping: 125430.50 -> 1,25,430.50"""
    s = f"{n:,.2f}"  # US grouping first, then regroup
    int_part, _, dec = s.partition(".")
    int_part = int_part.replace(",", "")
    if len(int_part) <= 3:
        grouped = int_part
    else:
        last3 = int_part[-3:]
        rest = int_part[:-3]
        groups = []
        while len(rest) > 2:
            groups.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.append(rest)
        groups.reverse()
        grouped = ",".join(groups) + "," + last3
    return f"{grouped}.{dec}"


def fmt_usd(n):
    return f"{n:,.2f}"


def fmt_money(n, currency):
    return fmt_inr(n) if currency == "INR" else fmt_usd(n)


def money(n, currency, symbol_style="symbol"):
    """Render an amount with its currency symbol/prefix."""
    if currency == "INR":
        prefix = "Rs. " if symbol_style == "rs" else "\u20b9"
    else:
        prefix = "$"
    return f"{prefix}{fmt_money(n, currency)}"


def render_date(d, currency):
    """Render a date in one of several formats (input side only)."""
    style = random.choice(
        ["iso", "dmon", "mon_d", "slash", "ordinal", "dmon_dash", "dmon"]
    )
    if style == "iso":
        return d.isoformat()
    if style == "dmon":
        return f"{d.day} {MONTHS_SHORT[d.month - 1]} {d.year}"
    if style == "mon_d":
        return f"{MONTHS_FULL[d.month - 1]} {d.day}, {d.year}"
    if style == "slash":
        # Day-first for INR invoices, month-first for USD invoices.
        if currency == "INR":
            return f"{d.day:02d}/{d.month:02d}/{d.year}"
        return f"{d.month:02d}/{d.day:02d}/{d.year}"
    if style == "ordinal":
        suffix = "th"
        if d.day % 10 == 1 and d.day != 11:
            suffix = "st"
        elif d.day % 10 == 2 and d.day != 12:
            suffix = "nd"
        elif d.day % 10 == 3 and d.day != 13:
            suffix = "rd"
        return f"{d.day}{suffix} {MONTHS_FULL[d.month - 1]} {d.year}"
    if style == "dmon_dash":
        return f"{d.day:02d}-{MONTHS_SHORT[d.month - 1]}-{d.year}"
    return d.isoformat()


def make_invoice_number(d):
    """Varied invoice-number formats; ~10% missing."""
    if random.random() < 0.10:
        return None
    n = random.randint(100, 9999)
    style = random.choice(["inv_year", "si", "inv_plain", "bill", "hash", "year_inv"])
    if style == "inv_year":
        return f"INV-{d.year}-{n:04d}"
    if style == "si":
        return f"SI/{d.year}/{n:04d}"
    if style == "inv_plain":
        return f"INV-{n}"
    if style == "bill":
        return f"BILL-{n}"
    if style == "hash":
        return f"#{n:05d}"
    return f"{d.year}-INV-{n:04d}"


def pick_tax_rate(currency):
    """~15% of invoices have no tax; ~3% have an explicit 0% tax."""
    r = random.random()
    if r < 0.15:
        return None
    if r < 0.18:
        return 0
    if currency == "INR":
        return random.choice([18, 18, 18, 12, 5])
    return random.choice([8.5, 6.25, 7.0])


def make_example():
    vendor, currency, city = random.choice(VENDORS)
    buyer = random.choice(BUYERS)
    start = date(2025, 1, 1)
    inv_date = start + timedelta(days=random.randint(0, 700))
    inv_no = make_invoice_number(inv_date)
    tax_rate = pick_tax_rate(currency)

    n_items = random.randint(1, 5)
    chosen = random.sample(ITEMS, n_items)
    line_items = []
    for desc, inr_lo, inr_hi, usd_lo, usd_hi in chosen:
        if currency == "INR":
            unit = round(random.uniform(inr_lo, inr_hi), 2)
            qty = random.randint(1, 20)
        else:
            unit = round(random.uniform(usd_lo, usd_hi), 2)
            qty = random.randint(1, 12)
        line_items.append({
            "description": desc,
            "quantity": qty,
            "unit_price": round(unit, 2),
            "line_total": round(qty * unit, 2),
        })

    subtotal = round(sum(i["line_total"] for i in line_items), 2)
    if tax_rate is None:
        tax_amount = None
    else:
        tax_amount = round(subtotal * tax_rate / 100, 2)
    total = round(subtotal + (tax_amount or 0), 2)

    record = {
        "vendor_name": vendor,
        "invoice_number": inv_no,
        "invoice_date": inv_date.isoformat(),
        "currency": currency,
        "subtotal": subtotal,
        "tax_amount": tax_amount,
        "total_amount": total,
        "line_items": line_items,
    }
    text = render_invoice(record, inv_date, city, buyer, tax_rate)
    return {"instruction": INSTRUCTION, "input": text, "output": json.dumps(record)}


def render_invoice(rec, inv_date, city, buyer, tax_rate):
    layout = random.choice(["labeled", "table", "messy"])
    if layout == "labeled":
        return render_labeled(rec, inv_date, city, buyer, tax_rate)
    if layout == "table":
        return render_table(rec, inv_date, city, buyer, tax_rate)
    return render_messy(rec, inv_date, city, buyer, tax_rate)


def tax_label(rec, tax_rate):
    if tax_rate is None:
        return None
    if rec["currency"] == "INR":
        return f"GST ({tax_rate:g}%)" if tax_rate else "GST (0%)"
    return f"Sales Tax ({tax_rate:g}%)" if tax_rate else "Sales Tax (0%)"


def render_labeled(rec, inv_date, city, buyer, tax_rate):
    cur = rec["currency"]
    sym = "rs" if (cur == "INR" and random.random() < 0.25) else "symbol"
    lines = []
    lines.append("INVOICE")
    lines.append("")
    lines.append(rec["vendor_name"])
    lines.append(f"Shop 12, MG Road, {city}")
    lines.append(f"Email: billing@{rec['vendor_name'].split()[0].lower()}.example")
    lines.append("")
    if rec["invoice_number"]:
        lines.append(f"Invoice Number: {rec['invoice_number']}")
    lines.append(f"Invoice Date: {render_date(inv_date, cur)}")
    lines.append(f"Bill To: {buyer}")
    lines.append("")
    lines.append("Items:")
    for i, item in enumerate(rec["line_items"], 1):
        lines.append(
            f"{i}. {item['description']} | Qty: {item['quantity']} | "
            f"Unit Price: {money(item['unit_price'], cur, sym)} | "
            f"Amount: {money(item['line_total'], cur, sym)}"
        )
    lines.append("")
    lines.append(f"Subtotal: {money(rec['subtotal'], cur, sym)}")
    label = tax_label(rec, tax_rate)
    if label:
        lines.append(f"{label}: {money(rec['tax_amount'], cur, sym)}")
    lines.append(f"Total Amount: {money(rec['total_amount'], cur, sym)}")
    lines.append("")
    lines.append(random.choice([
        "Payment due within 15 days. Thank you for your business!",
        "Please pay within 30 days of the invoice date.",
        "Thank you for shopping with us.",
    ]))
    return "\n".join(lines)


def render_table(rec, inv_date, city, buyer, tax_rate):
    cur = rec["currency"]
    lines = []
    lines.append(rec["vendor_name"])
    if rec["invoice_number"]:
        lines.append(f"Invoice No: {rec['invoice_number']}")
    lines.append(f"Date: {render_date(inv_date, cur)}")
    lines.append(f"Bill To: {buyer}")
    lines.append("-" * 60)
    lines.append(f"{'Description':<32}{'Qty':>5}{'Unit Price':>12}{'Amount':>11}")
    for item in rec["line_items"]:
        lines.append(
            f"{item['description']:<32}{item['quantity']:>5}"
            f"{fmt_money(item['unit_price'], cur):>12}"
            f"{fmt_money(item['line_total'], cur):>11}"
        )
    lines.append("-" * 60)
    lines.append(f"{'Subtotal':>48}{fmt_money(rec['subtotal'], cur):>12}")
    label = tax_label(rec, tax_rate)
    if label:
        lines.append(f"{label:>48}{fmt_money(rec['tax_amount'], cur):>12}")
    lines.append(f"{'TOTAL':>48}{fmt_money(rec['total_amount'], cur):>12}")
    return "\n".join(lines)


def render_messy(rec, inv_date, city, buyer, tax_rate):
    cur = rec["currency"]
    sym = "rs" if (cur == "INR" and random.random() < 0.5) else "symbol"
    lines = []
    lines.append(random.choice(["*** TAX INVOICE ***", "INVOICE", "Tax Invoice"]))
    lines.append(f"From: {rec['vendor_name']}, {city}")
    lines.append(f"To: {buyer}")
    if rec["invoice_number"]:
        lines.append(f"Inv: {rec['invoice_number']}    Dt: {render_date(inv_date, cur)}")
    else:
        lines.append(f"Dt: {render_date(inv_date, cur)}")
    lines.append("")
    for item in rec["line_items"]:
        desc = item["description"]
        # Occasionally wrap a long description across two lines.
        if len(desc) > 28 and random.random() < 0.4:
            cut = desc.rfind(" ", 0, 28)
            desc = desc[:cut] + "\n  " + desc[cut + 1:]
        lines.append(
            f"{desc} - {item['quantity']} x "
            f"{money(item['unit_price'], cur, sym)} = "
            f"{money(item['line_total'], cur, sym)}"
        )
    lines.append("")
    lines.append(f"Sub Total {money(rec['subtotal'], cur, sym)}")
    label = tax_label(rec, tax_rate)
    if label:
        lines.append(f"{label} {money(rec['tax_amount'], cur, sym)}")
    lines.append(f"Grand Total {money(rec['total_amount'], cur, sym)}")
    lines.append(random.choice([
        "PLEASE PAY WITHIN 15 DAYS. Thank you!",
        "E. & O.E.",
        "Goods once sold will not be taken back.",
        "Thank you for your business!",
        "",
    ]))
    return "\n".join(lines)


def main():
    examples = [make_example() for _ in range(350)]
    random.shuffle(examples)
    train, evl = examples[:300], examples[300:]

    with open(os.path.join(OUT_DIR, "dataset.jsonl"), "w", encoding="utf-8") as f:
        for ex in train:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    with open(os.path.join(OUT_DIR, "eval.jsonl"), "w", encoding="utf-8") as f:
        for ex in evl:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    def stats(rows, name):
        n_inr = sum(1 for r in rows if json.loads(r["output"])["currency"] == "INR")
        n_no_tax = sum(1 for r in rows if json.loads(r["output"])["tax_amount"] is None)
        n_no_inv = sum(1 for r in rows if json.loads(r["output"])["invoice_number"] is None)
        n_multi = sum(1 for r in rows if len(json.loads(r["output"])["line_items"]) >= 4)
        print(f"{name}: {len(rows)} examples, INR={n_inr}, USD={len(rows) - n_inr}, "
              f"no-tax={n_no_tax}, no-invoice-number={n_no_inv}, 4+ items={n_multi}")

    stats(train, "train")
    stats(evl, "eval")
    print("Wrote dataset.jsonl and eval.jsonl")


if __name__ == "__main__":
    main()
