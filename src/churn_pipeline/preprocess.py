"""Step 1.3 — Pre-processing: summary statistics, missing values, imputation, normalization.

Every function returns a new DataFrame and leaves its input unchanged, so steps can be
chained and re-run safely (in the notebook and in the Prefect flow).
"""
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

ID_COL = "CustomerID"
TARGET = "Churn"
# These 6 columns are missing for the same 156 customers (step 1.2c).
USAGE_COLS = ["MonthlyRevenue", "MonthlyMinutes", "TotalRecurringCharge",
              "DirectorAssistedCalls", "OverageMinutes", "RoamingCalls"]
FLAG_COLS = ["UsageMissing", "AgeUnknown"]

logger = logging.getLogger(__name__)  # standard logging: works in notebook, tests and Prefect


def load_raw(path: Path) -> pd.DataFrame:
    """Load the raw CSV and drop the ID column (an identifier, never a feature)."""
    df = pd.read_csv(path).drop(columns=ID_COL)
    logger.info(f"Loaded {len(df):,} rows x {df.shape[1]} columns ({ID_COL} dropped)")
    return df


def summary_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Summary statistics for numeric columns, one row per column."""
    return df.describe().T


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """Count and percent of missing values, only for columns that have any."""
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    return pd.DataFrame({"missing": missing, "percent": (missing / len(df) * 100).round(2)})


def mark_hidden_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Turn placeholder values into real missing values.

    AgeHH1 = 0 is an impossible age, so it means "unknown". AgeHH2 zeros are kept
    (mostly "no second adult"), and HandsetPrice "Unknown" stays a category (step 1.3b).
    """
    df = df.copy()
    zeros = int((df["AgeHH1"] == 0).sum())
    df["AgeHH1"] = df["AgeHH1"].replace(0, np.nan)
    logger.info(f"AgeHH1: {zeros:,} zeros marked as missing (impossible age)")
    return df


def add_missing_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Add 0/1 flags for missing usage and age. Must run BEFORE imputation.

    Missingness carries signal: the 156 no-usage customers churn at 44.87% vs 28.82%.
    """
    df = df.copy()
    df["UsageMissing"] = df[USAGE_COLS].isna().all(axis=1).astype(int)
    df["AgeUnknown"] = df["AgeHH1"].isna().astype(int)
    logger.info(f"Flags added: UsageMissing={df['UsageMissing'].sum():,}, AgeUnknown={df['AgeUnknown'].sum():,}")
    return df


def impute_numeric_median(df: pd.DataFrame) -> pd.DataFrame:
    """Fill numeric gaps with each column's median.

    Median, not mean: 10 of 13 gap columns are strongly skewed (step 1.3a).
    """
    df = df.copy()
    numeric_cols = df.select_dtypes(include="number").columns
    cols_to_fill = [c for c in numeric_cols if df[c].isna().any()]
    filled = int(df[cols_to_fill].isna().sum().sum())
    df[cols_to_fill] = df[cols_to_fill].fillna(df[cols_to_fill].median())
    logger.info(f"Median imputation: {filled:,} values filled in {len(cols_to_fill)} numeric columns")
    return df


def fill_text_mode(df: pd.DataFrame) -> pd.DataFrame:
    """Fill text gaps (e.g. ServiceArea) with the most common value; text has no median."""
    df = df.copy()
    text_cols = [c for c in df.select_dtypes(include="object").columns if df[c].isna().any()]
    for col in text_cols:
        gaps = int(df[col].isna().sum())
        df[col] = df[col].fillna(df[col].mode()[0])
        logger.info(f"{col}: {gaps} gaps filled with most common value '{df[col].mode()[0]}'")
    return df


def scale_robust(df: pd.DataFrame) -> pd.DataFrame:
    """Scale numeric columns with (value - median) / IQR; 0/1 flags are left as they are.

    RobustScaler, not min-max: outliers would squash 75% of customers into 0-0.1 (step 1.3c).
    """
    df = df.copy()
    cols = [c for c in df.select_dtypes(include="number").columns if c not in FLAG_COLS]
    df[cols] = RobustScaler().fit_transform(df[cols])
    logger.info(f"RobustScaler applied to {len(cols)} numeric columns ({len(FLAG_COLS)} flags left as 0/1)")
    return df


def preprocess(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all cleaning steps in order. Returns (imputed in real units, scaled)."""
    df = mark_hidden_missing(df_raw)
    df = add_missing_flags(df)
    df = impute_numeric_median(df)
    df_imputed = fill_text_mode(df)
    return df_imputed, scale_robust(df_imputed)
