"""Predicts a bank transaction's spending category from its description text.

Categories come pre-labeled in the dataset (e.g. "Groceries", "Dining Out"),
so this is a supervised text-classification problem: TF-IDF over the
transaction description, feeding a multinomial Naive Bayes classifier.
"""
from __future__ import annotations

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

DATA_PATH = "data/transactions.xlsx"


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    return pd.read_excel(path)


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2))),
        ("clf", MultinomialNB()),
    ])


def train(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Trains on Description -> Category. Drops categories with only a single
    example, since they can't be both trained on and stratified into a test
    split."""
    counts = df["Category"].value_counts()
    usable = df[df["Category"].isin(counts[counts >= 2].index)]

    X_train, X_test, y_train, y_test = train_test_split(
        usable["Description"], usable["Category"], test_size=test_size, random_state=random_state, stratify=usable["Category"]
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions, zero_division=0)

    return pipeline, accuracy, report


def categorize(pipeline: Pipeline, description: str) -> str:
    return pipeline.predict([description])[0]
