# Smart Expense Tracker (with machine learning)

A Streamlit app that tracks expenses and uses three small ML models:

1. **Categorizer** - predicts the category from a description ("swiggy order" -> Food)
2. **Forecast** - predicts next month's spend per category
3. **Anomaly detector** - flags amounts that are unusual for their category

Built with Python, scikit-learn, pandas, SQLite, Plotly and Streamlit.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Option A: bundled synthetic starter data (works out of the box)

```bash
python data/generate_dataset.py      # creates data/expenses.csv, data/sample_transactions.csv, data/categories.json
python -m src.eda                    # exploratory analysis + charts in reports/eda/
python -m src.train_categorizer      # trains + saves models/categorizer.pkl
python -m src.train_forecast         # trains + saves models/forecast.pkl
python -m src.anomaly                # trains + saves models/anomaly.pkl
python tests/test_core.py
streamlit run app.py
```

### Option B: real Kaggle data (recommended for your resume)

1. Download the CSV from https://www.kaggle.com/datasets/tharunprabu/my-expenses-data (free Kaggle login needed).
2. Put it in `data/raw/`.
3. Run the converter, then the same steps as above:

```bash
python -m src.prepare_data           # converts the Kaggle CSV into the project's CSVs + category list
python -m src.eda
python -m src.train_categorizer
python -m src.train_forecast
python -m src.anomaly
python tests/test_core.py
streamlit run app.py
```

`prepare_data` prints which columns it picked and what it dropped. If it guesses a column wrong, name it:
`python -m src.prepare_data --date-col Date --amount-col Amount --text-col Note --category-col Category`.
It keeps expenses only, drops rows with a blank note, merges categories with fewer than 20 unique notes into "Other",
and uses the dataset's OWN categories everywhere (training, database, app).

## Results on the bundled synthetic data (re-run to get your own numbers on Kaggle data)

| Model | Method | Result |
|---|---|---|
| Categorizer | char n-gram TF-IDF + Logistic Regression (C=10), picked by 5-fold CV | CV accuracy 91.3%; held-out test accuracy 93.4%, macro F1 0.93 (106 test rows) |
| Forecast | Ridge on lag1, lag2, 3-month average + category | MAE Rs 1,769 vs Rs 1,728 for the plain 3-month-average baseline. It does NOT beat the baseline yet (only 24 months of data) |
| Anomaly | Isolation Forest on within-category z-score | Caught 10 of 10 planted outliers; flagged 13 rows in total (precision 77%) |

### Honest limitations
- The starter data is **generated from templates**, so the same merchants appear in train and test. Real bank text will score lower. Add your own real descriptions to `data/expenses.csv` and retrain.
- Test set is small (106 rows), so accuracy has a wide error bar.
- The planted outliers are obvious (8-15x normal), so 10/10 is an easy test.
- The forecast does not beat a simple baseline on this data. Real usage history should help.

## Project structure

```
data/generate_dataset.py     creates the synthetic CSV datasets
data/raw/                    put the Kaggle CSV here (Option B)
src/prepare_data.py          converts a raw Kaggle CSV into the project's CSVs
src/eda.py                   exploratory data analysis + charts
src/preprocess.py            text cleaning (shared by training and app)
src/database.py              SQLite CRUD + validation
src/train_categorizer.py     compares models with cross-validation, saves the best
src/forecast_utils.py        monthly totals + lag features
src/train_forecast.py        time-based split, baselines, saves the model
src/anomaly.py               Isolation Forest train + predict
tests/test_core.py           unit tests
app.py                       the Streamlit app
reports/                     saved metrics (json/csv)
```

## Future work
- Retrain the categorizer from corrections users make in the app
- Sentence embeddings instead of TF-IDF
- Detect recurring payments (rent, subscriptions)
- User login and per-user data
