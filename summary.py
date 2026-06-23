"""Monthly spending summary: total debits per category per month."""
from __future__ import annotations

import pandas as pd

from categorizer import load_data


def monthly_category_summary(df: pd.DataFrame) -> pd.DataFrame:
    debits = df[df["Transaction Type"] == "debit"]
    pivot = debits.pivot_table(index="Month", columns="Category", values="Amount", aggfunc="sum", fill_value=0.0)
    return pivot.round(2)


def top_categories(df: pd.DataFrame, n: int = 5) -> pd.Series:
    debits = df[df["Transaction Type"] == "debit"]
    return debits.groupby("Category")["Amount"].sum().sort_values(ascending=False).head(n).round(2)


if __name__ == "__main__":
    df = load_data()
    print("Top spending categories (all-time):")
    print(top_categories(df))
    print("\nMonthly spend by category (last 3 months shown):")
    print(monthly_category_summary(df).tail(3))
