"""Turn a raw Kaggle expense CSV into the two files this project trains on.

Usage (from project root):
    1. Download the CSV from Kaggle and put it in  data/raw/
    2. python -m src.prepare_data                       (auto-finds the single CSV in data/raw/)
       python -m src.prepare_data data/raw/yourfile.csv
       If a column is guessed wrong, name it:  --date-col Date --amount-col Amount --text-col Note --category-col Category

Creates:
    data/expenses.csv             description, category        -> trains the categorizer
    data/sample_transactions.csv  date, amount, description, category, planted_outlier(0)  -> forecast + anomaly
    data/categories.json          the category list the app and database will use
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MIN_ROWS_PER_CATEGORY = 20      # rarer categories are merged into "Other" (too few examples to learn)

ALIASES = {
    "date": ["date", "datetime", "transaction date", "time", "timestamp"],
    "amount": ["amount", "amt", "inr", "value", "debit"],
    "text": ["note", "notes", "description", "desc", "narration", "merchant", "details", "remarks"],
    "category": ["category", "categories", "cat"],
    "type": ["income/expense", "income expense", "type", "transaction type"],
}


def read_csv_any_encoding(path):
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise SystemExit(f"Could not read {path}")


def pick(cols_lower, key, override):
    if override:
        if override.lower() not in cols_lower:
            raise SystemExit(f"Column '{override}' not found. Columns are: {list(cols_lower.values())}")
        return cols_lower[override.lower()]
    for alias in ALIASES[key]:
        if alias in cols_lower:
            return cols_lower[alias]
    return None


def parse_dates(series):
    """Try month-first and day-first; keep whichever parses more rows (day > 12 settles it)."""
    s = series.astype(str).str.strip()
    a = pd.to_datetime(s, dayfirst=False, errors="coerce")
    b = pd.to_datetime(s, dayfirst=True, errors="coerce")
    use_b = b.notna().sum() >= a.notna().sum()
    print(f"  date format guess: {'day-first (dd/mm/yyyy)' if use_b else 'month-first / ISO'}")
    return b if use_b else a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", help="path to the raw Kaggle CSV (default: the only CSV in data/raw/)")
    ap.add_argument("--date-col")
    ap.add_argument("--amount-col")
    ap.add_argument("--text-col", help="column holding the short description / note")
    ap.add_argument("--category-col")
    ap.add_argument("--type-col", help="column saying Income vs Expense, if the file has one")
    args = ap.parse_args()

    if args.csv:
        path = Path(args.csv)
    else:
        found = sorted((DATA / "raw").glob("*.csv"))
        if len(found) != 1:
            raise SystemExit(f"Put exactly one CSV in {DATA / 'raw'} (found {len(found)}), or pass the path.")
        path = found[0]
    print(f"Reading {path}")
    raw = read_csv_any_encoding(path)
    print(f"  {raw.shape[0]} rows, columns: {list(raw.columns)}")

    cols = {c.lower().strip(): c for c in raw.columns}
    c_date = pick(cols, "date", args.date_col)
    c_amt = pick(cols, "amount", args.amount_col)
    c_txt = pick(cols, "text", args.text_col)
    c_cat = pick(cols, "category", args.category_col)
    c_type = pick(cols, "type", args.type_col)
    missing = [n for n, c in [("date", c_date), ("amount", c_amt), ("description", c_txt), ("category", c_cat)] if c is None]
    if missing:
        raise SystemExit(f"Could not find columns for: {missing}. Use --date-col/--amount-col/--text-col/--category-col.")
    print(f"  using -> date: {c_date} | amount: {c_amt} | description: {c_txt} | category: {c_cat} | type: {c_type}")

    df = pd.DataFrame({
        "date": parse_dates(raw[c_date]),
        "amount": pd.to_numeric(raw[c_amt].astype(str).str.replace(r"[^\d.\-]", "", regex=True), errors="coerce"),
        "description": raw[c_txt].astype("string").fillna("").str.strip(),   # missing text -> "" (dropped below)
        "category": raw[c_cat].astype("string").fillna("").str.strip(),
    })
    n0 = len(df)

    # keep expenses only
    if c_type is not None:
        is_expense = raw[c_type].astype(str).str.lower().str.contains("expense")
        df = df[is_expense.values]
        print(f"  kept {len(df)} 'expense' rows of {n0} (dropped income/transfers)")
    elif (df["amount"] < 0).mean() > 0.5:
        df = df[df["amount"] < 0]
        df["amount"] = df["amount"].abs()
        print(f"  amounts are negative for spending: kept {len(df)} negative rows, converted to positive")
    else:
        df = df[df["amount"] > 0]

    # drop unusable rows and report how many
    before = len(df)
    blank = {"", "nan", "none", "null", "<na>"}
    df = df[df["date"].notna() & df["amount"].notna() & (df["amount"] > 0)]
    df = df[~df["description"].str.lower().isin(blank) & ~df["category"].str.lower().isin(blank)]
    print(f"  dropped {before - len(df)} rows with missing/invalid date, amount, note or category -> {len(df)} left")
    if len(df) < 200:
        print("  WARNING: under 200 usable rows. Models will be weak. Check the column choices above.")

    # tidy category names, merge rare ones into Other
    df["category"] = df["category"].str.replace(r"\s+", " ", regex=True).str.title()
    # The categorizer trains on UNIQUE (description, category) pairs, so count those, not raw rows.
    uniq_counts = df[["description", "category"]].drop_duplicates()["category"].value_counts()
    rare = [c for c in uniq_counts.index if uniq_counts[c] < MIN_ROWS_PER_CATEGORY and c != "Other"]
    if rare:
        print(f"  merged {len(rare)} rare categories (< {MIN_ROWS_PER_CATEGORY} unique notes) into 'Other': {rare[:10]}")
        df.loc[df["category"].isin(rare), "category"] = "Other"
    expenses = df[["description", "category"]].drop_duplicates()
    ucounts = expenses["category"].value_counts()
    categories = sorted(set(df["category"]) | {"Other"})
    print("\nRows per category (all transactions):\n" + df["category"].value_counts().to_string())
    print("\nUnique notes per category (what the categorizer trains on):\n" + ucounts.to_string())
    if ucounts.get("Other", 0) < MIN_ROWS_PER_CATEGORY:
        print("  'Other' has too few unique notes to learn from, so it is left out of categorizer training "
              "(it stays in the app as the 'not sure' fallback).")
        expenses = expenses[expenses["category"] != "Other"]

    # write outputs
    DATA.mkdir(exist_ok=True)
    expenses = expenses.sample(frac=1, random_state=42)
    expenses.to_csv(DATA / "expenses.csv", index=False)
    tx = df.assign(date=df["date"].dt.strftime("%Y-%m-%d"), planted_outlier=0)
    tx = tx[["date", "amount", "description", "category", "planted_outlier"]].sort_values("date")
    tx.to_csv(DATA / "sample_transactions.csv", index=False)
    (DATA / "categories.json").write_text(json.dumps(categories, indent=2))

    months = df["date"].dt.to_period("M").nunique()
    print(f"\nWrote data/expenses.csv ({len(expenses)} unique rows), "
          f"data/sample_transactions.csv ({len(tx)} rows, {months} months), data/categories.json ({len(categories)} categories)")
    if months < 12:
        print("WARNING: under 12 months of history. The forecast script needs at least 12 months.")
    print("\nNext: python -m src.eda | python -m src.train_categorizer | python -m src.train_forecast | python -m src.anomaly")


if __name__ == "__main__":
    main()
