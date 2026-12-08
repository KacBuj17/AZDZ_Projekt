"""Central path configuration.

All notebooks resolve data locations through this module, so the same code runs
locally, in Colab and in Databricks. Override the data root with the
``AZDZ_DATA_ROOT`` environment variable, e.g.:

    local (default):  <repo>/resources/data
    Databricks:       /Volumes/<catalog>/<schema>/<volume>
    AWS:              s3://<bucket>/azdz
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RESOURCES_DIR = REPO_ROOT / "resources"
CONFIG_DIR = RESOURCES_DIR / "config"

DATA_ROOT = os.environ.get("AZDZ_DATA_ROOT", str(RESOURCES_DIR / "data"))

# Medallion layers
RAW_DIR = f"{DATA_ROOT}/raw"
BRONZE_DIR = f"{DATA_ROOT}/bronze"
SILVER_DIR = f"{DATA_ROOT}/silver"
GOLD_DIR = f"{DATA_ROOT}/gold"

KAGGLE_DATASET = "olistbr/brazilian-ecommerce"
OLIST_RAW_DIR = f"{RAW_DIR}/olist"

# table name -> CSV file name (9 tables in the Olist dataset)
OLIST_FILES = {
    "customers": "olist_customers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}


def raw_path(table: str) -> str:
    """Path to the raw CSV of a given Olist table, e.g. ``raw_path("orders")``."""
    return f"{OLIST_RAW_DIR}/{OLIST_FILES[table]}"

# MLflow: local SQLite store under <repo>/mlruns (git-ignored); on Databricks the
# workspace tracking server is used, so leave MLFLOW_TRACKING_URI unset there.
MLFLOW_DIR = REPO_ROOT / "mlruns"
MLFLOW_TRACKING_URI = os.environ.get(
    "MLFLOW_TRACKING_URI", f"sqlite:///{(MLFLOW_DIR / 'mlflow.db').as_posix()}"
)
MLFLOW_ARTIFACT_LOCATION = (MLFLOW_DIR / "artifacts").as_uri()
