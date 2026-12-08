"""Helpers for the spending forecast. Shared by training and the app so features are built the same way."""
import pandas as pd

FEATURES = ["lag1", "lag2", "roll3"]


def monthly_totals(df: pd.DataFrame) -> pd.DataFrame:
    """Transactions -> table of monthly totals (rows = months, columns = categories). Missing months = 0."""
    d = df.copy()
    d["month"] = pd.to_datetime(d["date"]).dt.to_period("M").dt.to_timestamp()
    pivot = d.pivot_table(index="month", columns="category", values="amount", aggfunc="sum").fillna(0)
    full_range = pd.date_range(pivot.index.min(), pivot.index.max(), freq="MS")
    return pivot.reindex(full_range, fill_value=0)


def make_features(pivot: pd.DataFrame) -> pd.DataFrame:
    """One row per (month, category). Features use ONLY past months, so there is no data leakage.

    lag1  = last month's spend      lag2 = spend two months ago
    roll3 = average of the previous 3 months
    """
    parts = []
    for cat in pivot.columns:
        s = pivot[cat]
        part = pd.DataFrame({"month": s.index, "category": cat, "amount": s.values})
        part["lag1"] = s.shift(1).values
        part["lag2"] = s.shift(2).values
        part["roll3"] = s.shift(1).rolling(3).mean().values
        parts.append(part)
    return pd.concat(parts).dropna().reset_index(drop=True)


def to_matrix(rows: pd.DataFrame, categories) -> pd.DataFrame:
    """Numeric features + one-hot category columns (so ONE model can serve every category)."""
    X = rows[FEATURES].copy()
    for c in categories:
        X["cat_" + c] = (rows["category"] == c).astype(int)
    return X


def predict_next_month(pivot: pd.DataFrame, bundle: dict) -> pd.Series:
    """Predict next month's spend per category from the last 3 months. Needs >= 3 months of history."""
    if len(pivot) < 3:
        raise ValueError("need at least 3 months of history to forecast")
    rows = []
    for cat in pivot.columns:
        s = pivot[cat]
        rows.append({"category": cat, "lag1": s.iloc[-1], "lag2": s.iloc[-2], "roll3": s.iloc[-3:].mean()})
    frame = pd.DataFrame(rows)
    pred = bundle["model"].predict(to_matrix(frame, bundle["categories"]))
    return pd.Series(pred.clip(min=0), index=frame["category"], name="forecast")
