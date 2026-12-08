"""SQLite storage for expenses and budgets. All queries are parameterized (prevents SQL injection)."""
import json
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

DB_PATH = Path(__file__).resolve().parent.parent / "expenses.db"
DEFAULT_CATEGORIES = ["Food", "Travel", "Bills", "Shopping", "Entertainment", "Health", "Education", "Other"]


def load_categories():
    """Category list written by generate_dataset.py or prepare_data.py; default 8 if the file is missing."""
    try:
        cats = json.loads((DB_PATH.parent / "data" / "categories.json").read_text())
        if isinstance(cats, list) and cats:
            return cats
    except (OSError, ValueError):
        pass
    return DEFAULT_CATEGORIES


CATEGORIES = load_categories()
UPDATABLE = {"date", "amount", "description", "category"}


def get_conn(db_path=None):
    conn = sqlite3.connect(db_path or DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path=None):
    with get_conn(db_path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS expenses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                amount REAL NOT NULL CHECK (amount > 0),
                description TEXT NOT NULL,
                category TEXT NOT NULL,
                predicted_category TEXT,
                is_anomaly INTEGER DEFAULT 0
            )""")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS budgets (
                category TEXT PRIMARY KEY,
                monthly_limit REAL NOT NULL CHECK (monthly_limit > 0)
            )""")


def validate(date, amount, description, category):
    try:
        datetime.strptime(str(date), "%Y-%m-%d")
    except ValueError:
        raise ValueError("date must be in YYYY-MM-DD format")
    if not isinstance(amount, (int, float)) or amount <= 0:
        raise ValueError("amount must be a number greater than 0")
    if not str(description).strip():
        raise ValueError("description cannot be empty")
    if category not in CATEGORIES:
        raise ValueError(f"category must be one of {CATEGORIES}")


def add_expense(date, amount, description, category, predicted_category=None, is_anomaly=0, db_path=None):
    validate(date, amount, description, category)
    with get_conn(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO expenses (date, amount, description, category, predicted_category, is_anomaly) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (str(date), float(amount), description.strip(), category, predicted_category, int(is_anomaly)),
        )
        return cur.lastrowid


def get_expenses(db_path=None) -> pd.DataFrame:
    with get_conn(db_path) as conn:
        return pd.read_sql_query("SELECT * FROM expenses ORDER BY date DESC, id DESC", conn)


def update_expense(expense_id, db_path=None, **fields):
    fields = {k: v for k, v in fields.items() if k in UPDATABLE}   # whitelist column names
    if not fields:
        raise ValueError("nothing to update")
    sets = ", ".join(f"{col} = ?" for col in fields)
    with get_conn(db_path) as conn:
        conn.execute(f"UPDATE expenses SET {sets} WHERE id = ?", (*fields.values(), expense_id))


def delete_expense(expense_id, db_path=None):
    with get_conn(db_path) as conn:
        conn.execute("DELETE FROM expenses WHERE id = ?", (expense_id,))


def set_budget(category, monthly_limit, db_path=None):
    if category not in CATEGORIES or monthly_limit <= 0:
        raise ValueError("invalid category or limit")
    with get_conn(db_path) as conn:
        conn.execute(
            "INSERT INTO budgets (category, monthly_limit) VALUES (?, ?) "
            "ON CONFLICT(category) DO UPDATE SET monthly_limit = excluded.monthly_limit",
            (category, float(monthly_limit)),
        )


def get_budgets(db_path=None) -> dict:
    with get_conn(db_path) as conn:
        return {r["category"]: r["monthly_limit"] for r in conn.execute("SELECT * FROM budgets")}
