"""Create the starter datasets.  Run from the project root:  python data/generate_dataset.py

expenses.csv            -> labelled descriptions (for the text classifier)
sample_transactions.csv -> 24 months of fake history (for forecast + anomaly detection)

These are STARTER data. Add your own real descriptions to expenses.csv to make the model yours.
"""
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd

random.seed(42)
np.random.seed(42)
OUT = Path(__file__).parent

TERMS = {
    "Food": ["swiggy", "zomato", "dominos", "mcdonalds", "kfc", "starbucks", "cafe coffee day", "chai point",
             "bigbasket", "blinkit", "zepto", "dmart groceries", "canteen lunch", "biryani", "pizza",
             "tea stall", "bakery", "vegetables", "milk", "fruit shop", "dinner with friends", "breakfast",
             "restaurant", "street food", "burger king", "haldirams"],
    "Travel": ["uber", "ola", "rapido", "irctc ticket", "redbus", "indigo flight", "makemytrip", "metro recharge",
               "petrol", "fuel", "parking", "toll fastag", "auto rickshaw", "bus pass", "train ticket",
               "cab to airport", "oyo hotel booking", "airasia flight", "local train pass", "bike service petrol"],
    "Bills": ["electricity bill", "jio recharge", "airtel postpaid", "wifi broadband", "gas cylinder", "water bill",
              "house rent", "society maintenance", "tata play dth", "insurance premium", "loan emi",
              "credit card bill", "mobile recharge", "bsnl landline", "vi prepaid", "property tax"],
    "Shopping": ["amazon", "flipkart", "myntra", "ajio", "meesho", "nykaa", "shoes", "tshirt", "jeans",
                 "mobile cover", "headphones", "ikea", "croma", "decathlon", "gift", "watch", "bag",
                 "reliance trends", "lenskart", "home decor"],
    "Entertainment": ["netflix", "spotify", "hotstar", "prime video", "bookmyshow", "movie tickets", "pvr cinemas",
                      "inox", "gaming topup", "steam games", "youtube premium", "concert pass", "bowling",
                      "amusement park", "sony liv", "playstation store", "comedy show"],
    "Health": ["apollo pharmacy", "medplus", "1mg", "doctor consultation", "hospital", "dental checkup",
               "gym membership", "cult fit", "lab test", "eye checkup", "medicines", "physiotherapy",
               "practo", "health checkup", "pharmeasy", "yoga class"],
    "Education": ["udemy", "coursera", "tuition fees", "books", "stationery", "exam fee", "unacademy", "byjus",
                  "college fees", "library fine", "online course", "coaching", "notebooks",
                  "geeksforgeeks", "linkedin learning", "certification fee"],
    "Other": ["atm withdrawal", "donation", "bank charges", "transfer to friend", "repair", "laundry", "haircut",
              "salon", "temple offering", "courier", "misc", "pet food", "plumber", "cash given",
              "stamp duty", "photo printing", "tailor"],
}

# Hard / ambiguous cases on purpose, so the model is not trained on only "easy" rows
HARD = [
    ("amazon prime membership", "Entertainment"), ("amazon order", "Shopping"), ("amazon pay bill payment", "Bills"),
    ("gym shoes", "Shopping"), ("gym fees", "Health"), ("hotel dinner", "Food"), ("hotel booking", "Travel"),
    ("book tickets for movie", "Entertainment"), ("buy books for exam", "Education"),
    ("netflix and chill snacks", "Food"), ("recharge", "Bills"), ("medicine delivery", "Health"),
    ("cab fare", "Travel"), ("lunch", "Food"), ("online class fee", "Education"), ("school fees", "Education"),
    ("monthly rent", "Bills"), ("grocery shopping", "Food"), ("clothes shopping", "Shopping"),
    ("flight tickets", "Travel"), ("spotify premium family", "Entertainment"), ("doctor fees", "Health"),
    ("birthday gift", "Shopping"), ("petrol pump", "Travel"), ("electric scooter charging", "Travel"),
    ("udemy python course", "Education"),
]

FORMATS = [
    lambda t: t,
    lambda t: f"upi {t}",
    lambda t: f"{t} order",
    lambda t: f"paid to {t}",
    lambda t: f"{t.upper()} {random.randint(100, 9999)}",
    lambda t: f"{t} payment",
    lambda t: f"pos {t} mumbai",
    lambda t: f"{t} #{random.randint(10, 999)}",
]


def typo(s):
    """Drop one random letter 15% of the time, to mimic messy bank text."""
    if len(s) < 5 or random.random() > 0.15:
        return s
    i = random.randrange(1, len(s) - 1)
    return s[:i] + s[i + 1:]


def make_expenses(per_category=70):
    rows = []
    for cat, terms in TERMS.items():
        for _ in range(per_category):
            rows.append((typo(random.choice(FORMATS)(random.choice(terms))), cat))
    rows += HARD
    df = pd.DataFrame(rows, columns=["description", "category"]).drop_duplicates()
    return df.sample(frac=1, random_state=42).reset_index(drop=True)


# monthly transaction count and typical (median) amount in rupees
CONFIG = {
    "Food": (28, 280), "Travel": (14, 220), "Shopping": (5, 1400), "Entertainment": (4, 450),
    "Health": (2, 700), "Education": (1.5, 1200), "Other": (5, 350),
}


def make_transactions(start="2024-12-01", months=24):
    rows = []
    for m in range(months):
        month_start = pd.Timestamp(start) + pd.DateOffset(months=m)
        days = month_start.days_in_month
        inflation = 1 + 0.005 * m
        for cat, (n, median) in CONFIG.items():
            season = 1.0
            if cat == "Shopping" and month_start.month in (10, 11, 12):
                season = 1.6          # festive shopping: bigger baskets
            if cat == "Travel" and month_start.month in (5, 12):
                season = 1.4          # holiday travel: more trips
            count = np.random.poisson(n * (season if cat == "Travel" else 1))
            amt_median = median * inflation * (season if cat == "Shopping" else 1)
            for _ in range(count):
                amt = np.random.lognormal(math.log(amt_median), 0.45)
                day = month_start + pd.Timedelta(days=random.randrange(days))
                desc = typo(random.choice(FORMATS)(random.choice(TERMS[cat])))
                rows.append((day, round(amt, 2), desc, cat, 0))
        # fixed monthly bills
        summer = 900 if month_start.month in (4, 5, 6, 7) else 0
        elec = 1200 + summer + random.randint(-150, 150)
        for desc, amt in [("house rent", 15000), ("wifi broadband", 799),
                          ("jio recharge", 299), ("electricity bill", elec)]:
            rows.append((month_start + pd.Timedelta(days=random.randrange(1, 8)), float(amt), desc, "Bills", 0))
    df = pd.DataFrame(rows, columns=["date", "amount", "description", "category", "planted_outlier"])
    # plant 10 obvious outliers (never in Bills) so the anomaly detector can be measured
    for idx in df[df["category"] != "Bills"].sample(10, random_state=1).index:
        df.loc[idx, "amount"] = round(df.loc[idx, "amount"] * random.uniform(8, 15), 2)
        df.loc[idx, "planted_outlier"] = 1
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    return df.sort_values("date").reset_index(drop=True)


if __name__ == "__main__":
    exp = make_expenses()
    exp.to_csv(OUT / "expenses.csv", index=False)
    tx = make_transactions()
    tx.to_csv(OUT / "sample_transactions.csv", index=False)
    (OUT / "categories.json").write_text(json.dumps(sorted(TERMS), indent=2))
    print("expenses.csv:", exp.shape)
    print(exp["category"].value_counts().to_string())
    print("sample_transactions.csv:", tx.shape, "| planted outliers:", int(tx["planted_outlier"].sum()))
