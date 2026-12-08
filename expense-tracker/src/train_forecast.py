"""Train the next-month spending forecast.   Run from project root:  python -m src.train_forecast

Key ideas: time-based split (never random), compare against simple baselines, report MAE.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error

from src.forecast_utils import make_features, monthly_totals, to_matrix

ROOT = Path(__file__).resolve().parent.parent
TEST_MONTHS = 4

tx = pd.read_csv(ROOT / "data" / "sample_transactions.csv")
pivot = monthly_totals(tx)
categories = list(pivot.columns)
if len(pivot) < 12:
    raise SystemExit(f"Only {len(pivot)} months of data. The forecast needs at least 12 months of history.")
rows = make_features(pivot)
print(f"{len(pivot)} months x {len(categories)} categories -> {len(rows)} training rows")

# Time-based split: the model trains on the past and is tested on the most recent months.
cutoff = sorted(rows["month"].unique())[-TEST_MONTHS]
train, test = rows[rows["month"] < cutoff], rows[rows["month"] >= cutoff]
print(f"Train months: {train['month'].min():%Y-%m} to {train['month'].max():%Y-%m} | "
      f"Test months: {test['month'].min():%Y-%m} to {test['month'].max():%Y-%m}\n")

X_train, X_test = to_matrix(train, categories), to_matrix(test, categories)
results = {
    "Baseline: same as last month": mean_absolute_error(test["amount"], test["lag1"]),
    "Baseline: 3-month average": mean_absolute_error(test["amount"], test["roll3"]),
}
models = {
    "LinearRegression": LinearRegression(),
    "Ridge": Ridge(alpha=10.0),
    "RandomForest": RandomForestRegressor(n_estimators=200, random_state=42, min_samples_leaf=2),
}
fitted = {}
for name, m in models.items():
    fitted[name] = m.fit(X_train, train["amount"])
    results[name] = mean_absolute_error(test["amount"], fitted[name].predict(X_test))

print("Mean Absolute Error on the held-out recent months (lower is better, in rupees):")
for name, mae in sorted(results.items(), key=lambda kv: kv[1]):
    print(f"  {mae:9.1f}  {name}")

ml_best = min(models, key=lambda n: results[n])
beats = results[ml_best] < min(results["Baseline: same as last month"], results["Baseline: 3-month average"])
print(f"\nBest ML model: {ml_best} | beats both baselines: {beats}")

# Refit the chosen model on ALL data before saving (more data = better forecast for next month).
final = models[ml_best].fit(to_matrix(rows, categories), rows["amount"])
(ROOT / "models").mkdir(exist_ok=True)
(ROOT / "reports").mkdir(exist_ok=True)
joblib.dump({"model": final, "categories": categories, "name": ml_best}, ROOT / "models" / "forecast.pkl")
with open(ROOT / "reports" / "forecast_metrics.json", "w") as f:
    json.dump({"mae": results, "best_ml_model": ml_best, "beats_baselines": bool(beats)}, f, indent=2)

# Example: forecast the next month from the full history.
from src.forecast_utils import predict_next_month  # noqa: E402

nxt = predict_next_month(pivot, {"model": final, "categories": categories})
print("\nForecast for next month (Rs):")
print(nxt.round(0).to_string())
