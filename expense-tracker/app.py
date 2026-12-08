"""Smart Expense Tracker - Streamlit app.   Run:  streamlit run app.py

Train the models first:  python data/generate_dataset.py
                         python -m src.train_categorizer
                         python -m src.train_forecast
                         python -m src.anomaly
"""
from datetime import date

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from src import anomaly as anomaly_mod
from src import database as db
from src.forecast_utils import monthly_totals, predict_next_month
from src.preprocess import clean_text

ROOT = db.DB_PATH.parent
FALLBACK = "Other" if "Other" in db.CATEGORIES else db.CATEGORIES[-1]
CONFIDENCE_THRESHOLD = 0.5      # below this the model is "not sure", so we ask the user

st.set_page_config(page_title="Smart Expense Tracker", page_icon="💸", layout="wide")
db.init_db()


@st.cache_resource          # load each model once, not on every click
def load_models():
    return (joblib.load(ROOT / "models" / "categorizer.pkl"),
            joblib.load(ROOT / "models" / "forecast.pkl"),
            joblib.load(ROOT / "models" / "anomaly.pkl"))


categorizer, forecast_bundle, anomaly_bundle = load_models()
# make sure every category the model can predict is also a valid category in the app
for _c in categorizer.classes_:
    if _c not in db.CATEGORIES:
        db.CATEGORIES.append(_c)


def predict_category(description: str):
    """Return (category, confidence). Low confidence -> 'Other' so the user can correct it."""
    cleaned = clean_text(description)
    if not cleaned:
        return FALLBACK, 0.0
    probs = categorizer.predict_proba([cleaned])[0]
    best = probs.argmax()
    return (categorizer.classes_[best], float(probs[best]))


page = st.sidebar.radio("Go to", ["Add expense", "Expenses", "Dashboard", "Forecast", "Import CSV", "Budgets"])


# ---------------------------------------------------------------- Add expense
if page == "Add expense":
    st.title("Add expense")
    description = st.text_input("Description", placeholder="e.g. swiggy order, uber ride, netflix")
    guess, conf = predict_category(description) if description else (FALLBACK, 0.0)
    if description:
        if conf >= CONFIDENCE_THRESHOLD:
            st.caption(f"Predicted category: **{guess}** ({conf:.0%} confident)")
        else:
            st.caption(f"Not sure ({conf:.0%} confident). Please pick the category yourself.")
            guess = FALLBACK
    c1, c2, c3 = st.columns(3)
    amount = c1.number_input("Amount (Rs)", min_value=0.0, step=10.0)
    when = c2.date_input("Date", value=date.today())
    category = c3.selectbox("Category", db.CATEGORIES, index=db.CATEGORIES.index(guess))

    if st.button("Save expense", type="primary"):
        try:
            flagged = anomaly_mod.is_anomaly(anomaly_bundle, amount, category) if amount > 0 else False
            db.add_expense(str(when), amount, description, category,
                           predicted_category=guess if description else None, is_anomaly=int(flagged))
            st.success("Saved.")
            if flagged:
                st.warning(f"Unusual transaction: Rs {amount:,.0f} is high for {category}. Please double-check it.")
            spent = db.get_expenses()
            spent = spent[(spent["category"] == category) & (spent["date"].str[:7] == str(when)[:7])]["amount"].sum()
            limit = db.get_budgets().get(category)
            if limit:
                if spent > limit:
                    st.error(f"Over budget for {category}: Rs {spent:,.0f} of Rs {limit:,.0f}")
                elif spent >= 0.8 * limit:
                    st.warning(f"{category} is at {spent / limit:.0%} of its monthly budget")
        except ValueError as e:
            st.error(str(e))


# ---------------------------------------------------------------- Expenses
elif page == "Expenses":
    st.title("Expenses")
    df = db.get_expenses()
    if df.empty:
        st.info("No expenses yet. Add one, or import a CSV.")
    else:
        months = ["All"] + sorted(df["date"].str[:7].unique(), reverse=True)
        month = st.selectbox("Month", months)
        cat = st.selectbox("Category", ["All"] + db.CATEGORIES)
        view = df if month == "All" else df[df["date"].str[:7] == month]
        view = view if cat == "All" else view[view["category"] == cat]
        st.dataframe(view, use_container_width=True, hide_index=True)
        st.metric("Total shown", f"Rs {view['amount'].sum():,.0f}")
        del_id = st.number_input("Delete expense with id", min_value=0, step=1)
        if st.button("Delete") and del_id:
            db.delete_expense(int(del_id))
            st.rerun()


# ---------------------------------------------------------------- Dashboard
elif page == "Dashboard":
    st.title("Dashboard")
    df = db.get_expenses()
    if df.empty:
        st.info("Add some expenses to see charts.")
    else:
        df["month"] = df["date"].str[:7]
        this_month = sorted(df["month"].unique())[-1]
        cur = df[df["month"] == this_month]
        prev_months = sorted(df["month"].unique())[:-1]
        prev_total = df[df["month"] == prev_months[-1]]["amount"].sum() if prev_months else 0
        c1, c2, c3 = st.columns(3)
        c1.metric(f"Spent in {this_month}", f"Rs {cur['amount'].sum():,.0f}",
                  f"{cur['amount'].sum() - prev_total:,.0f} vs last month" if prev_months else None, delta_color="inverse")
        c2.metric("Transactions", len(cur))
        c3.metric("Unusual transactions", int(cur["is_anomaly"].sum()))
        left, right = st.columns(2)
        left.plotly_chart(px.pie(cur, names="category", values="amount", title="Spending by category"),
                          use_container_width=True)
        trend = df.groupby("month")["amount"].sum().reset_index()
        right.plotly_chart(px.line(trend, x="month", y="amount", markers=True, title="Monthly spending"),
                           use_container_width=True)
        budgets = db.get_budgets()
        if budgets:
            st.subheader("Budgets this month")
            spent = cur.groupby("category")["amount"].sum()
            for c, limit in budgets.items():
                used = float(spent.get(c, 0))
                st.progress(min(used / limit, 1.0), text=f"{c}: Rs {used:,.0f} / Rs {limit:,.0f}")


# ---------------------------------------------------------------- Forecast
elif page == "Forecast":
    st.title("Next month forecast")
    df = db.get_expenses()
    use_demo = df["date"].str[:7].nunique() < 3 if not df.empty else True
    if use_demo:
        st.info("You need at least 3 months of your own data. Showing the demo history instead.")
        df = pd.read_csv(ROOT / "data" / "sample_transactions.csv")
    pivot = monthly_totals(df)
    pred = predict_next_month(pivot, forecast_bundle)
    last = pivot.iloc[-1]
    out = pd.DataFrame({"Last month": last.round(0), "Forecast": pred.reindex(last.index).round(0)})
    st.dataframe(out, use_container_width=True)
    st.plotly_chart(px.bar(out.reset_index().melt(id_vars="category"), x="category", y="value",
                           color="variable", barmode="group"), use_container_width=True)
    st.caption(f"Model: {forecast_bundle['name']}. See reports/forecast_metrics.json for how it compares with simple baselines.")


# ---------------------------------------------------------------- Import CSV
elif page == "Import CSV":
    st.title("Import bank statement")
    st.caption("CSV needs columns: date (YYYY-MM-DD), amount, description")
    file = st.file_uploader("Upload CSV", type="csv")
    if file:
        raw = pd.read_csv(file)
        missing = {"date", "amount", "description"} - set(raw.columns)
        if missing:
            st.error(f"Missing columns: {', '.join(sorted(missing))}")
        else:
            raw["category"] = [predict_category(d)[0] if predict_category(d)[1] >= CONFIDENCE_THRESHOLD else FALLBACK
                               for d in raw["description"]]
            st.write("Preview (change categories if needed):")
            edited = st.data_editor(raw, use_container_width=True, hide_index=True,
                                    column_config={"category": st.column_config.SelectboxColumn(options=db.CATEGORIES)})
            if st.button("Save all", type="primary"):
                ok, bad = 0, 0
                for _, r in edited.iterrows():
                    try:
                        flagged = anomaly_mod.is_anomaly(anomaly_bundle, float(r["amount"]), r["category"])
                        db.add_expense(str(r["date"])[:10], float(r["amount"]), str(r["description"]),
                                       r["category"], is_anomaly=int(flagged))
                        ok += 1
                    except (ValueError, TypeError):
                        bad += 1
                st.success(f"Imported {ok} rows. Skipped {bad} invalid rows.")


# ---------------------------------------------------------------- Budgets
elif page == "Budgets":
    st.title("Monthly budgets")
    current = db.get_budgets()
    for c in db.CATEGORIES:
        col1, col2 = st.columns([3, 1])
        value = col1.number_input(c, min_value=0.0, step=500.0, value=float(current.get(c, 0)), key=f"b_{c}")
        if col2.button("Save", key=f"s_{c}") and value > 0:
            db.set_budget(c, value)
            st.success(f"{c} budget set to Rs {value:,.0f}")
