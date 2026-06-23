# Smart Expense Categorizer

Automatically categorizes personal bank transactions (e.g. "Starbucks Coffee" -> Coffee Shops, "Shell Gas Station" -> Gas & Fuel) using a TF-IDF + Naive Bayes text classifier trained on 806 labeled transactions, plus a monthly spending summary report.

## What it does

1. **Categorizer**: trains a TF-IDF (unigram + bigram) vectorizer over transaction descriptions, feeding a Multinomial Naive Bayes classifier that predicts one of 22 spending categories.
2. **Summary report**: aggregates debit transactions into a monthly category-spend pivot table and a top-categories ranking.

## Key Features

- Text classification on real-world, messy transaction descriptions (merchant names, not clean labels)
- Drops singleton categories before the train/test split so stratification doesn't break on classes with only one example
- Monthly spending pivot table and top-category ranking for a quick financial summary
- Test suite checking the model beats the trivial "always predict the most common category" baseline, not just that it runs

## Results (measured)

```
Loaded 806 transactions, 22 categories.
Test accuracy: 0.950

Example predictions on new descriptions:
  'Starbucks Coffee'             -> Coffee Shops
  'Shell Gas Station'            -> Gas & Fuel
  'Whole Foods Market'           -> Groceries
  'Netflix Subscription'         -> Movies & Dvds

Top spending categories (all-time):
  Credit Card Payment    $33,041.36
  Mortgage & Rent        $24,754.50
  Home Improvement       $19,092.87
  Groceries               $2,795.21
  Utilities                $2,776.00
```

A few rare categories (e.g. "Television", "Electronics & Software", each with only 1-2 test examples) score 0 precision/recall -- there's simply not enough data for the model to learn them reliably; see Limitations.

## Tech Stack

- Python, pandas, scikit-learn (`TfidfVectorizer`, `MultinomialNB`)
- openpyxl (reading the source `.xlsx`)

## Prerequisites

- Python 3.9+

## Getting Started / How to Run

```bash
pip install -r requirements.txt

# Train and evaluate the categorizer
python train.py

# Print a monthly spending summary
python summary.py

# Run tests
pytest tests/ -v
```

## Example Usage (as a library)

```python
from categorizer import load_data, train, categorize

df = load_data()
pipeline, accuracy, report = train(df)

category = categorize(pipeline, "Trader Joe's")
print(category)  # e.g. 'Groceries'
```

## Limitations

- A handful of categories have only 1-3 examples total, which is too little data to learn or evaluate reliably -- they're included for completeness but the model's predictions on them shouldn't be trusted.
- The classifier only uses description text; it ignores `Amount` and `Account Name`, which likely carry useful signal too (e.g. a $1,200 "Payment" is probably rent, not a coffee).
- [Insert any further feature engineering or model improvements you make here]

## License

[Insert your license choice here, e.g. MIT]
