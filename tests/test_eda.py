"""Tests for eda.py, on tiny hand-made tables (no real dataset needed)."""
import pandas as pd

from churn_pipeline.eda import encode, strong_pairs


def make_encoded_input() -> pd.DataFrame:
    """4 customers with one column of each kind that encode() must handle."""
    return pd.DataFrame({
        "Churn": ["Yes", "No", "No", "Yes"],
        "ChurnFlag": [1, 0, 0, 1],
        "HasCreditCard": ["Yes", "No", "Yes", "Yes"],          # binary
        "CreditRating": ["3-Good", "1-Highest", "7-Lowest", "3-Good"],  # ordinal
        "ServiceArea": ["NYC1", "NYC1", "LAX1", "NYC1"],      # high cardinality -> frequency
        "PrizmCode": ["Town", "Rural", "Town", "Other"],      # nominal -> one-hot
        "Occupation": ["Other", "Other", "Crafts", "Other"],
        "MaritalStatus": ["Yes", "No", "Unknown", "Yes"],
        "HandsetPrice": ["30", "Unknown", "30", "60"],
        "MonthlyMinutes": [100.0, 200.0, 300.0, 400.0],
    })


def test_encode_leaves_only_numbers():
    encoded = encode(make_encoded_input())
    assert encoded.select_dtypes(include="object").columns.empty
    assert encoded["CreditRating"].tolist() == [3, 1, 7, 3]   # order kept
    assert encoded["ServiceArea"].tolist() == [3, 3, 1, 3]    # customers per area
    assert encoded["HasCreditCard"].tolist() == [1, 0, 1, 1]
    assert "PrizmCode_Town" in encoded.columns and "Churn" not in encoded.columns


def test_strong_pairs_finds_each_pair_once():
    df = pd.DataFrame({
        "ChurnFlag": [0, 1, 0, 1, 0],
        "a": [1, 2, 3, 4, 5],
        "b": [10, 20, 30, 40, 50],   # same ranks as a -> Spearman 1.0
        "c": [5, 1, 4, 2, 3],        # unrelated
    })
    pairs = strong_pairs(df)
    assert list(pairs.index) == [("a", "b")]   # once, not also ("b", "a")
    assert pairs.iloc[0] == 1.0
