"""Text cleaning shared by training AND the app.

Using the exact same function in both places avoids "training-serving skew":
a model trained on cleaned text but fed raw text at prediction time performs worse.
"""
import re


def clean_text(text) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)   # keep letters only (drops digits, symbols)
    return re.sub(r"\s+", " ", text).strip()
