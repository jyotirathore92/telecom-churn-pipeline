"""Step 1.5 — DataOps: automate pre-processing (1.3) and EDA (1.4) as a Prefect flow.

Each task is a thin wrapper around tested functions in src/churn_pipeline, so the flow adds
orchestration and logging only, no new data logic. Run locally with:
    python flows/churn_flow.py
"""
import json
import logging
import os
from datetime import datetime, timezone

# Forward our package's standard-logging lines to Prefect Cloud. Must be set before Prefect is
# imported (for cloud runs it is also set on the deployment, step 5c).
os.environ.setdefault("PREFECT_LOGGING_EXTRA_LOGGERS", "churn_pipeline")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from prefect import flow, get_run_logger, task  # noqa: E402
from prefect.artifacts import create_markdown_artifact, create_table_artifact  # noqa: E402
from prefect.cache_policies import NO_CACHE  # noqa: E402

from churn_pipeline import charts, eda  # noqa: E402
from churn_pipeline import importance as imp  # noqa: E402
from churn_pipeline.ingest import PROJECT_ROOT, download_dataset  # noqa: E402
from churn_pipeline.preprocess import load_raw, missing_report, preprocess, summary_stats  # noqa: E402

# Prefect attaches its Cloud log handler to our logger, but an unset level inherits the root
# logger's WARNING and would drop our INFO lines (found in step 5b-2).
logging.getLogger("churn_pipeline").setLevel(logging.INFO)

# NO_CACHE: every scheduled run should really recompute, and hashing large DataFrames
# to build cache keys would only cost time.
TASK_OPTIONS = {"cache_policy": NO_CACHE}


@task(retries=2, retry_delay_seconds=10, **TASK_OPTIONS)
def ingest() -> pd.DataFrame:
    """1.2: download from Kaggle if needed and load. Retries: the network is the likeliest failure."""
    raw = load_raw(download_dataset())
    get_run_logger().info(f"Ingested {raw.shape[0]:,} rows x {raw.shape[1]} columns")
    return raw


@task(**TASK_OPTIONS)
def profile_data(raw: pd.DataFrame) -> dict:
    """1.3: data types, summary statistics and missing values (the 'display' requirements)."""
    logger = get_run_logger()
    dtypes = raw.dtypes.astype(str).value_counts().to_dict()
    stats = summary_stats(raw)
    missing = missing_report(raw)
    logger.info(f"Data types: {dtypes}")
    logger.info(f"Summary statistics for {len(stats)} numeric columns; "
                f"MonthlyMinutes mean {stats.loc['MonthlyMinutes', 'mean']:.1f}, median {stats.loc['MonthlyMinutes', '50%']:.1f}")
    logger.info(f"{len(missing)} columns have missing values; most: {missing.index[0]} ({missing['percent'].iloc[0]}%)")

    # 1.3 asks to DISPLAY these: table artifacts show them on the Cloud dashboard next to the run.
    stats_table = stats.round(2).reset_index(names="column")
    stats_table.insert(1, "dtype", raw[stats_table["column"]].dtypes.astype(str).values)
    create_table_artifact(key="summary-statistics", table=stats_table.to_dict("records"),
                          description="1.3 Summary statistics and data types of numeric columns (raw data)")
    create_table_artifact(key="missing-values", table=missing.reset_index(names="column").to_dict("records"),
                          description="1.3 Missing values per column before imputation")
    return {"rows": len(raw), "columns": raw.shape[1], "columns_with_missing": len(missing)}


@task(**TASK_OPTIONS)
def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """1.3: hidden missing values, flags, median imputation, robust normalization."""
    imputed, scaled = preprocess(raw)
    missing_left = int(imputed.isna().sum().sum())
    get_run_logger().info(f"Clean data: {imputed.shape[0]:,} x {imputed.shape[1]}, missing values left: {missing_left}")
    return imputed, {"missing_left": missing_left, "usage_missing": int(imputed["UsageMissing"].sum()),
                     "age_unknown": int(imputed["AgeUnknown"].sum()), "scaled_shape": list(scaled.shape)}


@task(**TASK_OPTIONS)
def correlations(imputed: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """1.4: point-biserial, Spearman pairs, chi-square + Cramer's V."""
    df = eda.add_churn_flag(imputed)
    corr = eda.churn_correlations(df)
    pairs = eda.strong_pairs(df)
    assoc = eda.categorical_association(df)
    get_run_logger().info(f"Top 5 numeric links to churn: {corr.head(5).round(4).to_dict()}")
    return df, {"churn_rate": round(float(df["ChurnFlag"].mean()), 4),
                "top_numeric": {k: round(float(v), 4) for k, v in corr.head(5).items()},
                "strong_pairs": len(pairs),
                "top_categorical": {k: round(float(v), 4) for k, v in assoc["cramers_v"].head(3).items()}}


@task(**TASK_OPTIONS)
def bin_and_encode(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """1.4: binning (churn % per band) and encoding into a model-ready table."""
    binned = eda.add_bins(df)
    handset = eda.churn_by_band(binned, "EquipmentAgeBand")["churn_%"]
    get_run_logger().info(f"Churn % by handset-age band: {[float(v) for v in handset]}")
    encoded = eda.encode(binned)
    return binned, encoded, {"handset_band_churn_pct": [float(v) for v in handset],
                             "encoded_shape": list(encoded.shape)}


@task(**TASK_OPTIONS)
def feature_importance(encoded: pd.DataFrame, sample_size: int | None, n_estimators: int) -> dict:
    """1.4: random-forest built-in importance (sampled to keep scheduled runs light)."""
    ranking, pr_auc = imp.builtin_importance(encoded, sample_size=sample_size, n_estimators=n_estimators)
    get_run_logger().info(f"Top 10 features: {list(ranking.index[:10])}")
    return {"pr_auc": round(float(pr_auc), 4), "top_features": list(ranking.index[:10]),
            "sample_size": sample_size, "n_estimators": n_estimators}


@task(**TASK_OPTIONS)
def make_charts(binned: pd.DataFrame) -> list[str]:
    """1.4: univariate and bivariate charts. Off by default: nobody views charts every 2 minutes."""
    charts.apply_style()
    average = binned["ChurnFlag"].mean() * 100
    rates = eda.churn_by_band(binned, "EquipmentAgeBand")["churn_%"]
    rates.index = [f"{max(int(b.left), 0)}-{int(b.right)}" for b in rates.index]
    figures = [
        charts.churn_balance(binned),
        charts.skewed_histogram(binned["MonthlyMinutes"], "Monthly minutes", "02_monthly_minutes_hist"),
        charts.churn_rate_bars(rates, average, "Churn by handset age", "Current handset age (days)",
                               "04_churn_by_equipment_age"),
        charts.box_by_churn(binned, "MonthsInService", "Months in service", "06_tenure_by_churn_box"),
    ]
    for fig in figures:
        plt.close(fig)  # free memory: a long-running worker should not keep figures open
    get_run_logger().info(f"{len(figures)} charts saved to outputs/charts")
    return [f"{len(figures)} charts"]


@task(**TASK_OPTIONS)
def publish_summary(summary: dict) -> None:
    """Save the run summary as JSON and show it as a table artifact on the Prefect dashboard."""
    out_dir = PROJECT_ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    rows = [f"| {key} | {value} |" for key, value in summary.items()]
    table = "\n".join(["| Metric | Value |", "|---|---|", *rows])
    create_markdown_artifact(key="churn-run-summary", markdown=table,
                             description="Key results of this churn pipeline run")
    get_run_logger().info("Run summary saved to outputs/run_summary.json and published as an artifact")


@flow(name="churn-pipeline")
def churn_pipeline(sample_size: int | None = 10_000, n_estimators: int = 100, make_charts_flag: bool = False) -> dict:
    """Automated 1.3 pre-processing and 1.4 EDA for the Cell2Cell churn data."""
    logger = get_run_logger()
    logger.info(f"Starting run: sample_size={sample_size}, n_estimators={n_estimators}, charts={make_charts_flag}")

    raw = ingest()
    profile = profile_data(raw)
    imputed, cleaning = clean(raw)
    df, corr = correlations(imputed)
    binned, encoded, bins = bin_and_encode(df)
    importance = feature_importance(encoded, sample_size, n_estimators)
    if make_charts_flag:
        make_charts(binned)

    summary = {"run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               **profile, **cleaning, **corr, **bins, **importance}
    publish_summary(summary)
    logger.info(f"Finished: PR-AUC {importance['pr_auc']}, churn rate {corr['churn_rate']:.2%}")
    return summary


if __name__ == "__main__":
    churn_pipeline()
