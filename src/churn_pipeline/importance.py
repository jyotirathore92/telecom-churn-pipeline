"""Step 1.4 — Feature importance with a random forest.

builtin_importance is light enough for the scheduled pipeline (optionally on a sample);
permutation_ranking is slower and used only in the notebook (step 1.4c).
"""
import logging

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

TARGET_FLAG = "ChurnFlag"
SEED = 42

logger = logging.getLogger(__name__)  # standard logging: works in notebook, tests and Prefect


def split_data(df_encoded: pd.DataFrame, sample_size: int | None = None):
    """Stratified 80/20 split, optionally on a stratified sample to save time.

    Stratified so train, test (and the sample) keep the 28.82% churn rate.
    """
    if sample_size is not None and sample_size < len(df_encoded):
        df_encoded, _ = train_test_split(df_encoded, train_size=sample_size,
                                         stratify=df_encoded[TARGET_FLAG], random_state=SEED)
        logger.info(f"Using a stratified sample of {sample_size:,} rows")
    X = df_encoded.drop(columns=TARGET_FLAG)
    y = df_encoded[TARGET_FLAG]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


def train_forest(X_train: pd.DataFrame, y_train: pd.Series, n_estimators: int = 200) -> RandomForestClassifier:
    """Random forest: max_depth limits time and overfitting; balanced weights handle the 29/71 split."""
    model = RandomForestClassifier(n_estimators=n_estimators, max_depth=12, class_weight="balanced",
                                   n_jobs=-1, random_state=SEED)
    return model.fit(X_train, y_train)


def builtin_importance(df_encoded: pd.DataFrame, sample_size: int | None = None,
                       n_estimators: int = 200) -> tuple[pd.Series, float]:
    """Train a forest and return (built-in importance, strongest first; test PR-AUC).

    PR-AUC is a sanity check: importance only means something if the model beats the
    random baseline (= churn rate, about 0.29).
    """
    X_train, X_test, y_train, y_test = split_data(df_encoded, sample_size)
    model = train_forest(X_train, y_train, n_estimators)
    pr_auc = average_precision_score(y_test, model.predict_proba(X_test)[:, 1])
    importance = pd.Series(model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
    logger.info(f"Random forest ({n_estimators} trees, {len(X_train):,} training rows): "
                f"test PR-AUC {pr_auc:.4f} vs baseline {y_test.mean():.4f}; top feature {importance.index[0]}")
    return importance, pr_auc


def permutation_ranking(model: RandomForestClassifier, X_test: pd.DataFrame, y_test: pd.Series,
                        n_rows: int = 5000) -> pd.DataFrame:
    """Drop in test PR-AUC when each column is shuffled (mean and spread over 5 repeats).

    Slower but more faithful than built-in importance, which favours many-valued columns.
    """
    X_sample = X_test.sample(n=min(n_rows, len(X_test)), random_state=SEED)
    result = permutation_importance(model, X_sample, y_test.loc[X_sample.index],
                                    scoring="average_precision", n_repeats=5,
                                    random_state=SEED, n_jobs=-1)
    logger.info(f"Permutation importance on {len(X_sample):,} test rows, 5 repeats")
    ranking = pd.DataFrame({"mean": result.importances_mean, "std": result.importances_std},
                           index=X_test.columns)
    return ranking.sort_values("mean", ascending=False)
