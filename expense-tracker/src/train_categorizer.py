"""Train the expense categorizer.   Run from project root:  python -m src.train_categorizer

Steps: load -> clean -> split -> compare models with cross-validation -> evaluate best on test set -> save.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from src.preprocess import clean_text

ROOT = Path(__file__).resolve().parent.parent

df = pd.read_csv(ROOT / "data" / "expenses.csv").drop_duplicates()
df["clean"] = df["description"].apply(clean_text)
df = df[df["clean"] != ""]

# 1) Split FIRST. The test set is never touched until the very end.
X_train, X_test, y_train, y_test = train_test_split(
    df["clean"], df["category"], test_size=0.2, stratify=df["category"], random_state=42
)
print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows")

# 2) Candidate models. char_wb n-grams see pieces of words, which helps with typos like 'swigy'.
candidates = {
    "word tfidf + LogisticRegression": Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("clf", LogisticRegression(max_iter=1000))]),
    "word tfidf + NaiveBayes": Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("clf", MultinomialNB())]),
    "char tfidf + LogisticRegression": Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))),
        ("clf", LogisticRegression(max_iter=1000))]),
    # C controls regularization: bigger C = trusts the training data more = sharper probabilities.
    "char tfidf + LogisticRegression (C=10)": Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))),
        ("clf", LogisticRegression(max_iter=2000, C=10))]),
}

# 3) Choose using cross-validation on the TRAIN set only (not the test set).
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = {}
for name, pipe in candidates.items():
    scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
    cv_scores[name] = float(scores.mean())
    print(f"CV accuracy  {scores.mean():.3f} (+/- {scores.std():.3f})  {name}")

best_name = max(cv_scores, key=cv_scores.get)
model = candidates[best_name].fit(X_train, y_train)
print(f"\nBest by cross-validation: {best_name}")

# 4) Final, one-time evaluation on the untouched test set.
pred = model.predict(X_test)
acc = accuracy_score(y_test, pred)
f1 = f1_score(y_test, pred, average="macro")
print(f"\nTEST accuracy: {acc:.3f} | macro F1: {f1:.3f}\n")
print(classification_report(y_test, pred, zero_division=0))

labels = sorted(df["category"].unique())
cm = pd.DataFrame(confusion_matrix(y_test, pred, labels=labels), index=labels, columns=labels)
print("Confusion matrix (rows = true, columns = predicted):")
print(cm.to_string())

# 5) Save the model + metrics.
(ROOT / "models").mkdir(exist_ok=True)
(ROOT / "reports").mkdir(exist_ok=True)
joblib.dump(model, ROOT / "models" / "categorizer.pkl")
cm.to_csv(ROOT / "reports" / "categorizer_confusion_matrix.csv")
with open(ROOT / "reports" / "categorizer_metrics.json", "w") as f:
    json.dump({"best_model": best_name, "cv_accuracy": cv_scores, "test_accuracy": acc, "test_macro_f1": f1,
               "train_rows": len(X_train), "test_rows": len(X_test)}, f, indent=2)

# 6) Sanity check on messy inputs.
for text in ["zomato dinner", "ola cab to airport", "SWIGY 4821", "netflix", "apolo pharmacy", "random thing"]:
    print(f"{text!r:28} -> {model.predict([clean_text(text)])[0]}")
