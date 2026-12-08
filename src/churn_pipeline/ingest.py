"""Step 1.2 — Data ingestion: fetch the Cell2Cell churn dataset from Kaggle."""
import logging
import shutil
from pathlib import Path

import kagglehub

KAGGLE_DATASET = "jpacse/datasets-for-churn-telecom"
TRAIN_FILE = "cell2celltrain.csv"  # the holdout file has no Churn labels, so we skip it


def find_project_root() -> Path:
    """Folder that holds data/ and outputs/.

    Source checkout (laptop, editable install): the folder with pyproject.toml.
    Installed from git (Prefect cloud worker): the current working directory, which Prefect
    sets to the cloned repository.
    """
    source_root = Path(__file__).resolve().parents[2]
    return source_root if (source_root / "pyproject.toml").exists() else Path.cwd()


PROJECT_ROOT = find_project_root()
RAW_DIR = PROJECT_ROOT / "data" / "raw"

logger = logging.getLogger(__name__)  # standard logging: works in notebook, tests and Prefect


def download_dataset(force: bool = False) -> Path:
    """Return the path to cell2celltrain.csv in data/raw, downloading it only if needed."""
    target = RAW_DIR / TRAIN_FILE

    # Size check too, so a half-written file from a failed run is not treated as valid.
    if target.exists() and target.stat().st_size > 0 and not force:
        # Paths are logged relative to the project, so logs do not expose local user folders.
        logger.info(f"Already present, skipping download: {target.relative_to(PROJECT_ROOT).as_posix()}")
        return target

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    # kagglehub keeps its own cache, so a forced re-download is usually instant.
    download_dir = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    source = next(download_dir.rglob(TRAIN_FILE))  # file may sit in a subfolder
    shutil.copy2(source, target)

    size_mb = target.stat().st_size / 1_000_000
    logger.info(f"Downloaded {TRAIN_FILE} ({size_mb:.1f} MB) from Kaggle to {target.relative_to(PROJECT_ROOT).as_posix()}")
    return target


if __name__ == "__main__":
    download_dataset()
