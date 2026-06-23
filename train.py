"""Trains the expense categorizer and reports accuracy.

Usage:
    python train.py
"""
from __future__ import annotations

from categorizer import categorize, load_data, train


def main() -> None:
    df = load_data()
    print(f"Loaded {len(df)} transactions, {df['Category'].nunique()} categories.\n")

    pipeline, accuracy, report = train(df)
    print(f"Test accuracy: {accuracy:.3f}\n")
    print(report)

    examples = ["Starbucks Coffee", "Shell Gas Station", "Whole Foods Market", "Netflix Subscription"]
    print("Example predictions on new descriptions:")
    for desc in examples:
        print(f"  {desc!r:30s} -> {categorize(pipeline, desc)}")


if __name__ == "__main__":
    main()
