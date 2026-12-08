"""Step 1.4 — Univariate and bivariate charts, saved as PNG for the report.

Used by the EDA notebook. The scheduled pipeline leaves charts off by default (free-plan minutes).
Each function draws one chart, saves it and returns the figure. Titles that state a finding
are passed in by the caller, so a chart never claims something the data did not show.
"""
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

from churn_pipeline.ingest import PROJECT_ROOT

CHART_DIR = PROJECT_ROOT / "outputs" / "charts"
# Colours by job (validated for colour-blind safety): one blue for single series,
# a fixed blue/orange pair so "Churn = Yes" is always orange, blue-grey-red for +/- correlation.
BLUE, ORANGE, INK, GREY = "#257de0", "#f47230", "#191919", "#999999"
CHURN_COLORS = {"No": BLUE, "Yes": ORANGE}
DIVERGING = LinearSegmentedColormap.from_list("blue_grey_red", [BLUE, "#efefef", "#ec4647"])

logger = logging.getLogger(__name__)  # standard logging: works in notebook, tests and Prefect


def apply_style() -> None:
    """Thin, quiet axes and a light grid so the data stands out."""
    plt.rcParams.update({
        "figure.dpi": 110, "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY,
        "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True,
    })


def save_chart(fig, name: str, out_dir: Path = CHART_DIR) -> Path:
    """Save a chart as a 150-dpi PNG and return its path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    logger.info(f"Chart saved: {path.name}")
    return path


def churn_balance(df: pd.DataFrame, name: str = "01_churn_balance"):
    """Univariate: number and share of churners vs stayers."""
    counts = df["Churn"].value_counts().reindex(["No", "Yes"])
    fig, ax = plt.subplots(figsize=(5, 3.5))
    bars = ax.bar(counts.index, counts.values, color=[BLUE, ORANGE], width=0.5)
    ax.bar_label(bars, labels=[f"{n:,} ({n / len(df):.1%})" for n in counts.values], padding=3)
    ax.set(title=f"About {round(counts['Yes'] / len(df) * 10)} in 10 customers churned",
           xlabel="Churn", ylabel="Customers", ylim=(0, counts.max() * 1.12))
    ax.grid(axis="x", visible=False)
    save_chart(fig, name)
    return fig


def skewed_histogram(values: pd.Series, xlabel: str, name: str):
    """Univariate: histogram with mean and median lines; the top 1% is hidden to show the shape."""
    cap = values.quantile(0.99)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.hist(values[values <= cap], bins=50, color=BLUE, edgecolor="white", linewidth=0.5)
    top = ax.get_ylim()[1]
    for value, label, style, height in [(values.median(), "median", "-", 0.92),
                                        (values.mean(), "mean", "--", 0.80)]:
        ax.axvline(value, color=INK, linestyle=style, linewidth=1.2)
        ax.annotate(f"{label} {value:.0f}", (value, top * height), xytext=(4, 0), textcoords="offset points")
    shape, side = ("right-skewed", "above") if values.mean() > values.median() else ("left-skewed", "below")
    ax.set(title=f"{xlabel} are {shape}: the mean sits {side} the median",
           xlabel=f"{xlabel} (top 1%, above {cap:.0f}, not shown)", ylabel="Customers")
    save_chart(fig, name)
    return fig


def histogram(values: pd.Series, title: str, xlabel: str, name: str):
    """Univariate: plain histogram."""
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.hist(values, bins=50, color=BLUE, edgecolor="white", linewidth=0.5)
    ax.set(title=title, xlabel=xlabel, ylabel="Customers")
    save_chart(fig, name)
    return fig


def churn_rate_bars(rates: pd.Series, average: float, title: str, xlabel: str, name: str):
    """Bivariate: churn % per group, with the overall average as a dashed reference line."""
    fig, ax = plt.subplots(figsize=(7, 3.8))
    bars = ax.bar(rates.index.astype(str), rates.values, color=BLUE, width=0.6)
    # White background keeps labels readable where the average line crosses them.
    ax.bar_label(bars, labels=[f"{v:.1f}%" for v in rates.values], padding=3, zorder=3,
                 bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.axhline(average, color=INK, linestyle="--", linewidth=1)
    # Label outside the plot on the right, so it never collides with a bar.
    ax.annotate(f"average {average:.1f}%", (1, average), xycoords=ax.get_yaxis_transform(),
                xytext=(4, 0), textcoords="offset points", ha="left", va="center")
    ax.set(title=title, xlabel=xlabel, ylabel="Churn rate (%)", ylim=(0, rates.max() * 1.18))
    ax.grid(axis="x", visible=False)
    save_chart(fig, name)
    return fig


def box_by_churn(df: pd.DataFrame, column: str, ylabel: str, name: str):
    """Bivariate (numeric vs categorical): distribution of one column for stayers vs churners."""
    fig, ax = plt.subplots(figsize=(6, 3.8))
    sns.boxplot(data=df, x="Churn", y=column, order=["No", "Yes"], hue="Churn", palette=CHURN_COLORS,
                legend=False, width=0.5, linewidth=1, fliersize=2, saturation=1, ax=ax)
    medians = df.groupby("Churn")[column].median()
    ax.set(title=f"{ylabel}: median {medians['No']:.0f} (stayers) vs {medians['Yes']:.0f} (churners)",
           xlabel="Churn", ylabel=ylabel)
    ax.grid(axis="x", visible=False)
    save_chart(fig, name)
    return fig


def correlation_heatmap(corr: pd.DataFrame, title: str, name: str, label_above: float = 0.5):
    """Bivariate: correlation matrix on a diverging scale; only |r| >= label_above is labelled."""
    labels = corr.map(lambda r: f"{r:.2f}" if abs(r) >= label_above else "")
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(corr, cmap=DIVERGING, vmin=-1, vmax=1, annot=labels, fmt="", annot_kws={"size": 8},
                linewidths=2, linecolor="white", square=True,
                cbar_kws={"label": "Spearman r", "shrink": 0.7}, ax=ax)
    ax.set_title(title)
    save_chart(fig, name)
    return fig


def importance_bars(ranking: pd.DataFrame, title: str, name: str, top: int = 15):
    """Horizontal bars of permutation importance (columns 'mean', 'std'), most important on top."""
    data = ranking.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(data.index, data["mean"], xerr=data["std"], color=BLUE, height=0.6,
            error_kw={"ecolor": GREY, "linewidth": 1})
    ax.set(title=title, xlabel="Drop in test PR-AUC when the feature is shuffled")
    ax.grid(axis="y", visible=False)
    save_chart(fig, name)
    return fig
