"""Anomaly detection with Isolation Forest.   Train from project root:  python -m src.anomaly

An 'anomaly' = an amount that is unusual FOR ITS CATEGORY (Rs 5,000 is normal for Shopping, odd for Food).
So the key feature is the amount's z-score within its own category.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "anomaly.pkl"


def build_features(amounts, categories, stats, cat_codes) -> pd.DataFrame:
    amounts = pd.Series(amounts, dtype=float).reset_index(drop=True)
    cats = pd.Series(categories).reset_index(drop=True)
    mean = cats.map(lambda c: stats.get(c, {"mean": 0.0})["mean"])
    std = cats.map(lambda c: stats.get(c, {"std": 1.0})["std"]).replace(0, 1.0)
    return pd.DataFrame({
        "z": (amounts - mean) / std,
        "log_amount": np.log1p(amounts),
        "cat_code": cats.map(lambda c: cat_codes.get(c, -1)),
    })


def train(df: pd.DataFrame, contamination=0.02) -> dict:
    stats = df.groupby("category")["amount"].agg(["mean", "std"]).fillna(1.0).to_dict("index")
    cat_codes = {c: i for i, c in enumerate(sorted(df["category"].unique()))}
    X = build_features(df["amount"], df["category"], stats, cat_codes)
    model = IsolationForest(n_estimators=200, contamination=contamination, random_state=42).fit(X)
    return {"model": model, "stats": stats, "cat_codes": cat_codes}


def is_anomaly(bundle: dict, amount: float, category: str) -> bool:
    X = build_features([amount], [category], bundle["stats"], bundle["cat_codes"])
    return bool(bundle["model"].predict(X)[0] == -1)


if __name__ == "__main__":
    tx = pd.read_csv(ROOT / "data" / "sample_transactions.csv")
    bundle = train(tx)           # NOTE: the 'planted_outlier' column is NOT used for training
    X = build_features(tx["amount"], tx["category"], bundle["stats"], bundle["cat_codes"])
    flagged = bundle["model"].predict(X) == -1
    planted = tx["planted_outlier"].to_numpy() == 1

    caught, total_flagged = int((flagged & planted).sum()), int(flagged.sum())
    has_planted = planted.sum() > 0
    recall = caught / planted.sum() if has_planted else None
    precision = caught / max(total_flagged, 1) if has_planted else None
    print(f"Transactions: {len(tx)} | flagged as unusual: {total_flagged} ({total_flagged / len(tx):.1%})")
    if has_planted:
        print(f"Planted outliers: {int(planted.sum())} | caught: {caught} (recall {recall:.0%}, precision {precision:.0%})")
        print("\nFlagged rows that were NOT planted (check by eye: are they reasonable?):")
        print(tx[flagged & ~planted][["date", "amount", "description", "category"]].to_string())
    else:
        print("\nNo planted outliers (real data), so there is no recall number. Check the flagged rows by eye:")
        print(tx[flagged][["date", "amount", "description", "category"]].sort_values("amount", ascending=False)
              .head(20).to_string())

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    (ROOT / "reports").mkdir(exist_ok=True)
    with open(ROOT / "reports" / "anomaly_metrics.json", "w") as f:
        json.dump({"flagged": total_flagged, "planted": int(planted.sum()), "caught": caught,
                   "recall": recall, "precision": precision}, f, indent=2)

    print("\nSingle-transaction checks:")
    top_cats = tx["category"].value_counts().index[:2]
    for cat in top_cats:
        typical = tx.loc[tx["category"] == cat, "amount"].median()
        for mult in (1, 15):
            amt = round(typical * mult)
            print(f"  Rs {amt:>8} in {cat:<14} ({mult}x its typical amount) -> anomaly: {is_anomaly(bundle, amt, cat)}")
