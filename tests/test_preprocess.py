"""Tests for preprocess.py, on tiny hand-made tables (no real dataset needed)."""
import numpy as np
import pandas as pd

from churn_pipeline.preprocess import (
    USAGE_COLS, add_missing_flags, impute_numeric_median, mark_hidden_missing, preprocess,
)


def make_customers() -> pd.DataFrame:
    """5 customers: customer 0 has no usage data, customer 1 has AgeHH1 = 0, customer 2 a blank age."""
    df = pd.DataFrame({col: [np.nan, 10.0, 20.0, 30.0, 40.0] for col in USAGE_COLS})
    df["AgeHH1"] = [40.0, 0.0, np.nan, 50.0, 60.0]
    df["AgeHH2"] = [0.0, 0.0, 35.0, np.nan, 45.0]
    df["ServiceArea"] = ["A", "A", None, "B", "A"]
    df["Churn"] = ["Yes", "No", "No", "Yes", "No"]
    return df


def test_agehh1_zero_becomes_missing_but_agehh2_zero_stays():
    df = mark_hidden_missing(make_customers())
    assert np.isnan(df.loc[1, "AgeHH1"])   # impossible age -> unknown
    assert df.loc[0, "AgeHH2"] == 0        # 0 = no second adult, a real answer


def test_flags_record_the_original_gaps():
    df = add_missing_flags(mark_hidden_missing(make_customers()))
    assert df["UsageMissing"].tolist() == [1, 0, 0, 0, 0]
    assert df["AgeUnknown"].tolist() == [0, 1, 1, 0, 0]   # the zero AND the blank


def test_imputation_uses_median_not_mean():
    # The outlier 1000 pulls the mean to 251.5; the median stays 2.5.
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 1000.0, np.nan]})
    filled = impute_numeric_median(df)
    assert filled.loc[4, "x"] == 2.5
    assert filled["x"].isna().sum() == 0


def test_preprocess_leaves_no_gaps_and_does_not_change_input():
    raw = make_customers()
    before = raw.copy()
    imputed, scaled = preprocess(raw)
    assert imputed.isna().sum().sum() == 0
    assert imputed.loc[2, "ServiceArea"] == "A"   # most common value
    pd.testing.assert_frame_equal(raw, before)    # input untouched
    assert scaled["UsageMissing"].tolist() == [1, 0, 0, 0, 0]   # flags are not scaled
