"""Step 1.4 — EDA: correlations, binning and encoding.

Input is the imputed data in real units (from preprocess.preprocess), so results read in
minutes and dollars rather than scaled values.
"""
import logging

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from scipy.stats.contingency import association

TARGET = "Churn"
TARGET_FLAG = "ChurnFlag"
BAND_COLS = ["TenureBand", "EquipmentAgeBand", "RevenueBand"]
# ServiceArea has 747 values: too many tiny groups for chi-square, and frequency-encoded instead.
HIGH_CARDINALITY = "ServiceArea"
NOMINAL_COLS = ["PrizmCode", "Occupation", "MaritalStatus", "HandsetPrice"]
YES_NO = {"Yes": 1, "No": 0, "Known": 1, "Unknown": 0}

logger = logging.getLogger(__name__)  # standard logging: works in notebook, tests and Prefect


def add_churn_flag(df: pd.DataFrame) -> pd.DataFrame:
    """Add Churn as 0/1 so it can be correlated with numeric columns."""
    df = df.copy()
    df[TARGET_FLAG] = (df[TARGET] == "Yes").astype(int)
    logger.info(f"Churn rate: {df[TARGET_FLAG].mean():.2%} of {len(df):,} customers")
    return df


def churn_correlations(df: pd.DataFrame) -> pd.Series:
    """Point-biserial correlation (Pearson with 0/1 churn) per numeric column, strongest first."""
    numeric = df.select_dtypes(include="number").drop(columns=TARGET_FLAG)
    corr = numeric.corrwith(df[TARGET_FLAG])
    corr = corr.reindex(corr.abs().sort_values(ascending=False).index)
    logger.info(f"Point-biserial: strongest link to churn is {corr.index[0]} ({corr.iloc[0]:+.4f})")
    return corr


def strong_pairs(df: pd.DataFrame, threshold: float = 0.8) -> pd.Series:
    """Numeric column pairs with |Spearman r| above the threshold (duplicate information).

    Spearman, not Pearson: rank-based, so skew and outliers do not distort it.
    """
    numeric = df.select_dtypes(include="number").drop(columns=TARGET_FLAG)
    corr = numeric.corr(method="spearman")
    upper = np.triu(np.ones(corr.shape, dtype=bool), k=1)  # each pair once, no diagonal
    pairs = corr.where(upper).stack()
    strong = pairs[pairs.abs() > threshold].sort_values(key=abs, ascending=False)
    logger.info(f"Spearman: {len(strong)} numeric pairs with |r| > {threshold}")
    return strong


def categorical_association(df: pd.DataFrame) -> pd.DataFrame:
    """Chi-square p-value and Cramer's V for each text column vs churn, strongest first.

    Cramer's V is needed because with 51k rows almost every chi-square is "significant".
    """
    text_cols = [c for c in df.select_dtypes(include="object").columns
                 if c not in (TARGET, HIGH_CARDINALITY)]
    rows = []
    for col in text_cols:
        table = pd.crosstab(df[col], df[TARGET])
        _, p_value, _, _ = chi2_contingency(table)
        rows.append({"column": col, "categories": table.shape[0], "p_value": p_value,
                     "cramers_v": association(table, method="cramer")})
    result = pd.DataFrame(rows).set_index("column").sort_values("cramers_v", ascending=False)
    logger.info(f"Chi-square on {len(result)} text columns: strongest {result.index[0]} "
                f"(Cramer's V {result['cramers_v'].iloc[0]:.4f}), {(result['p_value'] >= 0.05).sum()} not significant")
    return result


def add_bins(df: pd.DataFrame) -> pd.DataFrame:
    """Add tenure bands (fixed, yearly) and quantile bands for skewed handset age and revenue."""
    df = df.copy()
    df["TenureBand"] = pd.cut(df["MonthsInService"],
                              bins=[0, 12, 24, 36, df["MonthsInService"].max()],
                              labels=["6-12", "13-24", "25-36", "37+"])
    df["EquipmentAgeBand"] = pd.qcut(df["CurrentEquipmentDays"], q=5)
    df["RevenueBand"] = pd.qcut(df["MonthlyRevenue"], q=5)
    logger.info(f"Bins added: {', '.join(BAND_COLS)}")
    return df


def churn_by_band(df: pd.DataFrame, band_col: str) -> pd.DataFrame:
    """Churn % and customer count for each bin of one band column."""
    summary = df.groupby(band_col, observed=True)[TARGET_FLAG].agg(["mean", "count"])
    summary.columns = ["churn_%", "customers"]
    summary["churn_%"] = (summary["churn_%"] * 100).round(2)
    return summary


def encode(df: pd.DataFrame) -> pd.DataFrame:
    """Turn every text column into numbers; returns a model-ready table.

    yes/no -> 0/1; CreditRating -> 1-7 (real order); ServiceArea -> customer count
    (747 one-hot columns would be too many); unordered categories -> one-hot.
    Bands are dropped: they repeat information already in the numeric columns.
    """
    df = df.drop(columns=[TARGET, *[c for c in BAND_COLS if c in df.columns]])
    # Yes/no columns are every text column that is not handled specially. Not "has 2 values":
    # on a small sample a nominal column (e.g. MaritalStatus) can show only 2 values (bug found in 4e).
    special_cols = {"CreditRating", HIGH_CARDINALITY, *NOMINAL_COLS}
    binary_cols = [c for c in df.select_dtypes(include="object").columns if c not in special_cols]
    for col in binary_cols:
        df[col] = df[col].map(YES_NO)
    unmapped = [c for c in binary_cols if df[c].isna().any()]
    if unmapped:  # fail loudly instead of silently creating missing values
        raise ValueError(f"Unexpected values in yes/no columns: {unmapped}")
    df["CreditRating"] = df["CreditRating"].str[0].astype(int)
    df[HIGH_CARDINALITY] = df[HIGH_CARDINALITY].map(df[HIGH_CARDINALITY].value_counts())
    encoded = pd.get_dummies(df, columns=NOMINAL_COLS, dtype=int)
    logger.info(f"Encoded: {len(binary_cols)} yes/no, 1 ordinal, 1 frequency, {len(NOMINAL_COLS)} one-hot "
                f"-> {encoded.shape[0]:,} x {encoded.shape[1]}")
    return encoded
