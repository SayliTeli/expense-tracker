"""Run from project root:  pytest -q   (or: python tests/test_core.py)"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib  # noqa: E402

from src import database as db  # noqa: E402
from src.preprocess import clean_text  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
C1, C2 = db.CATEGORIES[0], db.CATEGORIES[1]      # whatever categories the current data defines


def fresh_db():
    path = Path(tempfile.mkdtemp()) / "test.db"
    db.init_db(path)
    return path


def test_add_and_read_back():
    path = fresh_db()
    db.add_expense("2026-11-01", 250.0, "swiggy order", C1, db_path=path)
    df = db.get_expenses(path)
    assert len(df) == 1 and df.loc[0, "amount"] == 250.0 and df.loc[0, "category"] == C1


def test_rejects_bad_input():
    path = fresh_db()
    for args in [("2026-11-01", -5, "x", C1), ("2026-11-01", 0, "x", C1),
                 ("01/11/2026", 10, "x", C1), ("2026-11-01", 10, "   ", C1),
                 ("2026-11-01", 10, "x", "NotACategory")]:
        try:
            db.add_expense(*args, db_path=path)
        except ValueError:
            continue
        raise AssertionError(f"should have been rejected: {args}")
    assert len(db.get_expenses(path)) == 0


def test_update_and_delete():
    path = fresh_db()
    eid = db.add_expense("2026-11-01", 100.0, "uber", C1, db_path=path)
    db.update_expense(eid, db_path=path, amount=150.0, category=C2)
    row = db.get_expenses(path).iloc[0]
    assert row["amount"] == 150.0 and row["category"] == C2
    db.delete_expense(eid, path)
    assert db.get_expenses(path).empty


def test_sql_injection_is_harmless():
    path = fresh_db()
    db.add_expense("2026-11-01", 10.0, "x'); DROP TABLE expenses;--", C1, db_path=path)
    assert len(db.get_expenses(path)) == 1       # table still exists, text stored as plain text


def test_budget_upsert():
    path = fresh_db()
    db.set_budget(C1, 5000, path)
    db.set_budget(C1, 6000, path)
    assert db.get_budgets(path) == {C1: 6000.0}


def test_clean_text():
    assert clean_text("SWIGY #4821!!") == "swigy"
    assert clean_text("  Paid   to  Uber ") == "paid to uber"


def test_categorizer_returns_known_category():
    model = joblib.load(ROOT / "models" / "categorizer.pkl")
    for text in ["zomato dinner", "", "???", "a" * 500, "brand new unseen merchant"]:
        assert model.predict([clean_text(text)])[0] in db.CATEGORIES


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
