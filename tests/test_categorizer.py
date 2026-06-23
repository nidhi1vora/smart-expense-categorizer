from categorizer import categorize, load_data, train
from summary import monthly_category_summary, top_categories


def test_load_data_has_expected_columns():
    df = load_data()
    assert {"Date", "Description", "Amount", "Transaction Type", "Category", "Month"}.issubset(df.columns)


def test_train_runs_and_beats_trivial_baseline():
    df = load_data()
    pipeline, accuracy, report = train(df)

    most_common_share = df["Category"].value_counts(normalize=True).iloc[0]
    assert accuracy > most_common_share, "model should beat just always predicting the most common category"
    assert "precision" in report


def test_categorize_returns_a_known_category():
    df = load_data()
    pipeline, _, _ = train(df)
    prediction = categorize(pipeline, "Grocery Store Purchase")
    assert prediction in df["Category"].unique()


def test_monthly_summary_and_top_categories():
    df = load_data()
    summary = monthly_category_summary(df)
    assert summary.shape[0] > 0

    top = top_categories(df, n=3)
    assert len(top) == 3
    assert top.is_monotonic_decreasing
