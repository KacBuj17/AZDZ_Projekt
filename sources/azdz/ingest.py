"""Download of the raw Olist dataset into the project's data layout."""

import shutil
from pathlib import Path

from azdz import config


def download_olist(dest_dir: str = config.OLIST_RAW_DIR, force: bool = False) -> Path:
    """Download the Olist dataset from Kaggle and copy its CSVs into ``dest_dir``.

    kagglehub caches the download in ``~/.cache/kagglehub``; this function copies
    the files from that cache into the project structure (``resources/data/raw/olist``
    by default). Existing files are kept unless ``force=True``.
    """
    import kagglehub

    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)

    if not force and all((dest / f).exists() for f in config.OLIST_FILES.values()):
        print(f"All files already present in {dest}, skipping download.")
        return dest

    cache_path = Path(kagglehub.dataset_download(config.KAGGLE_DATASET))
    print(f"Downloaded to kagglehub cache: {cache_path}")

    for csv in sorted(cache_path.rglob("*.csv")):
        shutil.copy2(csv, dest / csv.name)
        print(f"  copied {csv.name}")

    validate_raw(dest)
    return dest


def validate_raw(dest_dir: str = config.OLIST_RAW_DIR) -> None:
    """Raise if any of the 9 expected Olist CSV files is missing."""
    dest = Path(dest_dir)
    missing = [f for f in config.OLIST_FILES.values() if not (dest / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing raw files in {dest}: {missing}")
    print(f"OK: all {len(config.OLIST_FILES)} raw files present in {dest}")


def read_raw(spark, table: str):
    """Read a raw Olist CSV into a Spark DataFrame (all columns as strings)."""
    return (
        spark.read.option("header", True)
        .option("multiLine", True)  # review comments contain line breaks
        .option("escape", '"')
        .csv(config.raw_path(table))
    )
