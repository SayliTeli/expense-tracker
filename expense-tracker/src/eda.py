"""Exploratory Data Analysis (EDA).   Run from project root:  python -m src.eda

Looks at both CSVs BEFORE modelling: shape, missing values, duplicates, class balance, text length,
amount distribution, monthly trend, outliers. Prints findings and saves charts to reports/eda/.
"""
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")           # draw charts to files, no window needed
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.preprocess import clean_text  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports" / "eda"
OUT.mkdir(parents=True, exist_ok=True)


def section(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


# ----------------------------------------------------------------------------------------------
# PART 1: expenses.csv  (text data for the categorizer)
# ----------------------------------------------------------------------------------------------
section("PART 1: data/expenses.csv (for the categorizer)")
exp = pd.read_csv(ROOT / "data" / "expenses.csv")
print("Shape (rows, columns):", exp.shape)
print("\nColumn types:\n", exp.dtypes.to_string())
print("\nMissing values:\n", exp.isna().sum().to_string())
print("\nDuplicate rows:", int(exp.duplicated().sum()))

counts = exp["category"].value_counts()
print("\nRows per category (class balance):\n", counts.to_string())
ratio = counts.max() / counts.min()
print(f"\nLargest / smallest class ratio: {ratio:.2f}  ->",
      "balanced enough" if ratio < 2 else "IMBALANCED: consider class weights or more data")

exp["clean"] = exp["description"].apply(clean_text)
exp["n_words"] = exp["clean"].str.split().str.len()
exp["n_chars"] = exp["description"].str.len()
print("\nDescription length (characters):\n", exp["n_chars"].describe().round(1).to_string())
print("\nEmpty after cleaning:", int((exp["clean"] == "").sum()))

print("\nTop 6 words per category (after cleaning):")
stop = {"upi", "order", "paid", "to", "payment", "pos", "mumbai"}   # words shared by every category
for cat in sorted(exp["category"].unique()):
    words = Counter(w for t in exp.loc[exp["category"] == cat, "clean"] for w in t.split() if w not in stop)
    print(f"  {cat:<14}", ", ".join(w for w, _ in words.most_common(6)))

shared = {w for w in set(" ".join(exp["clean"]).split())
          if exp.loc[exp["clean"].str.split().apply(lambda ws: w in ws), "category"].nunique() > 1}
print(f"\nWords that appear in more than one category (ambiguous): {len(shared)}")
print("  examples:", ", ".join(sorted(shared)[:15]))

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
counts.sort_values().plot.barh(ax=ax[0], color="#4c72b0")
ax[0].set_title("Rows per category")
ax[1].hist(exp["n_chars"], bins=20, color="#55a868")
ax[1].set_title("Description length (characters)")
plt.tight_layout()
plt.savefig(OUT / "expenses_overview.png", dpi=120)
plt.close()

# ----------------------------------------------------------------------------------------------
# PART 2: sample_transactions.csv  (amounts over time for forecast + anomaly)
# ----------------------------------------------------------------------------------------------
section("PART 2: data/sample_transactions.csv (for forecast and anomaly detection)")
tx = pd.read_csv(ROOT / "data" / "sample_transactions.csv", parse_dates=["date"])
print("Shape (rows, columns):", tx.shape)
print("Date range:", tx["date"].min().date(), "to", tx["date"].max().date())
print("\nColumn types:\n", tx.dtypes.to_string())
print("\nMissing values:\n", tx.isna().sum().to_string())
print("Duplicate rows:", int(tx.duplicated().sum()))
print("Non-positive amounts:", int((tx["amount"] <= 0).sum()))

print("\nAmount summary per category (Rs):")
summary = tx.groupby("category")["amount"].agg(["count", "mean", "median", "std", "min", "max"]).round(0)
print(summary.to_string())
skew = tx["amount"].skew()
print(f"\nSkewness of amount: {skew:.2f} (above 1 = strongly right-skewed, a few very large values)")

tx["month"] = tx["date"].dt.to_period("M").dt.to_timestamp()
monthly = tx.groupby("month")["amount"].sum()
print(f"\nMonthly total: min Rs {monthly.min():,.0f} | mean Rs {monthly.mean():,.0f} | max Rs {monthly.max():,.0f}")
print("Highest-spend months:", ", ".join(f"{d:%b %Y}" for d in monthly.nlargest(3).index))

share = tx.groupby("category")["amount"].sum().sort_values(ascending=False)
print("\nShare of total spending:")
print((share / share.sum() * 100).round(1).astype(str).add("%").to_string())

# Outliers by the IQR rule, per category (EDA only; the anomaly model is trained separately)
def iqr_outliers(s):
    q1, q3 = s.quantile([0.25, 0.75])
    return (s > q3 + 1.5 * (q3 - q1)) | (s < q1 - 1.5 * (q3 - q1))

tx["iqr_outlier"] = tx.groupby("category")["amount"].transform(iqr_outliers)
print("\nOutliers by IQR rule per category:")
print(tx.groupby("category")["iqr_outlier"].sum().to_string())
print(f"Total IQR outliers: {int(tx['iqr_outlier'].sum())} of {len(tx)} rows "
      f"({tx['iqr_outlier'].mean():.1%})")
print("Note: the IQR rule also flags normal right-skewed purchases, so it over-reports vs Isolation Forest.")

fig, ax = plt.subplots(2, 2, figsize=(13, 9))
monthly.plot(ax=ax[0, 0], marker="o", color="#c44e52")
ax[0, 0].set_title("Total spending per month")
(share / share.sum() * 100).sort_values().plot.barh(ax=ax[0, 1], color="#4c72b0")
ax[0, 1].set_title("Share of total spending (%)")
tx.boxplot(column="amount", by="category", ax=ax[1, 0], rot=45)
ax[1, 0].set_yscale("log")
ax[1, 0].set_title("Amount spread by category (log scale)")
ax[1, 0].set_ylabel("Rs")
ax[1, 1].hist(tx["amount"].clip(upper=5000), bins=40, color="#55a868")
ax[1, 1].set_title("Amount distribution (clipped at Rs 5,000)")
fig.suptitle("")
plt.tight_layout()
plt.savefig(OUT / "transactions_overview.png", dpi=120)
plt.close()

pivot = tx.pivot_table(index="month", columns="category", values="amount", aggfunc="sum").fillna(0)
pivot.plot(figsize=(12, 5), title="Monthly spend by category")
plt.ylabel("Rs")
plt.tight_layout()
plt.savefig(OUT / "monthly_by_category.png", dpi=120)
plt.close()

section("KEY FINDINGS TO CARRY INTO MODELLING")
print(f"1. Categorizer data: {len(exp)} rows, {int(exp.isna().sum().sum())} missing values, "
      f"class ratio {ratio:.2f} ({'balanced' if ratio < 2 else 'IMBALANCED: consider class weights or more data'}).")
print("2. Some words are shared across categories, so a few ambiguous rows are expected (some classes will get mixed up).")
print(f"3. Amounts are right-skewed (skew {skew:.1f}), so use z-scores/log amounts and judge outliers per category.")
print(f"4. {share.index[0]} is the largest spending category ({share.iloc[0] / share.sum():.0%} of the total), "
      "so forecast errors will be dominated by the biggest categories.")
print(f"5. {len(monthly)} months of history: little data for seasonality, so keep forecast models simple.")
print(f"\nCharts saved in: {OUT}")
