"""Daily sales series used for forecasting.

Contract of ``gold/sales_daily`` (see docs/TASKS.md): one row per calendar day,
no gaps, days without sales = 0.

    date     date    purchase date
    revenue  double  sum of item ``price`` in counted orders
    orders   long    number of distinct counted orders
    items    long    number of order items
"""

import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from azdz import config
from azdz.ingest import read_raw

CONTRACT_COLUMNS = ["date", "revenue", "orders", "items"]

# Provisional sales definition (final one is decided in T2.5)
EXCLUDED_STATUSES = ("canceled", "unavailable")

# Usable range (final one is decided in T3.4):
# - 2016 is almost empty (a few test orders, then months without sales),
# - from 2018-08-20 sales collapse because the dataset snapshot ends there.
DEFAULT_START = "2017-01-05"  # first day with sales in 2017
DEFAULT_END = "2018-08-19"    # last full week (Sunday) before the cut-off

PROVISIONAL_PATH = f"{config.GOLD_DIR}/sales_daily_provisional"
CATEGORY_PANEL_PATH = f"{config.GOLD_DIR}/sales_daily_by_category_provisional"
STATE_PANEL_PATH = f"{config.GOLD_DIR}/sales_daily_by_state_provisional"
FINAL_PATH = f"{config.GOLD_DIR}/sales_daily"


def build_provisional_daily_sales(
    spark: SparkSession, start: str = DEFAULT_START, end: str = DEFAULT_END
) -> DataFrame:
    """Build the daily sales series straight from the raw CSVs (T5.0).

    Revenue is aggregated per order item, so joining orders with items does not
    inflate it (an order has many items, but each item row is counted once).
    """
    daily = (
        _counted_items(spark)
        .groupBy("date")
        .agg(
            F.sum("price").alias("revenue"),
            F.countDistinct("order_id").alias("orders"),
            F.count("*").alias("items"),
        )
    )
    calendar = spark.sql(
        f"SELECT explode(sequence(DATE'{start}', DATE'{end}', INTERVAL 1 DAY)) AS date"
    )
    return (
        calendar.join(daily, "date", "left")
        .select(
            "date",
            F.round(F.coalesce("revenue", F.lit(0.0)), 2).alias("revenue"),
            F.coalesce("orders", F.lit(0)).cast("long").alias("orders"),
            F.coalesce("items", F.lit(0)).cast("long").alias("items"),
        )
        .orderBy("date")
    )


def _counted_items(spark: SparkSession) -> DataFrame:
    """One row per order item of counted orders: date, order/product/customer ids, price."""
    orders = (
        read_raw(spark, "orders")
        .where(~F.col("order_status").isin(*EXCLUDED_STATUSES))
        .select("order_id", "customer_id", F.to_date("order_purchase_timestamp").alias("date"))
    )
    items = read_raw(spark, "order_items").select(
        "order_id", "product_id", F.col("price").cast("double").alias("price")
    )
    return orders.join(items, "order_id")


def build_daily_sales_by(
    spark: SparkSession, by: str = "category", start: str = DEFAULT_START, end: str = DEFAULT_END
) -> DataFrame:
    """Daily revenue per product category (``by="category"``) or customer state (``by="state"``).

    Long format ``date, series_id, revenue`` with every (date, series) pair present
    (0 when nothing was sold). Summed over series it equals the total daily series.
    """
    items = _counted_items(spark)
    if by == "category":
        products = read_raw(spark, "products").select("product_id", "product_category_name")
        translation = read_raw(spark, "category_translation")
        keyed = (
            items.join(products, "product_id", "left")
            .join(translation, "product_category_name", "left")
            .select("date", "price", F.coalesce(
                "product_category_name_english", "product_category_name", F.lit("unknown")).alias("series_id"))
        )
    elif by == "state":
        customers = read_raw(spark, "customers").select("customer_id", "customer_state")
        keyed = items.join(customers, "customer_id", "left").select(
            "date", "price", F.coalesce("customer_state", F.lit("unknown")).alias("series_id"))
    else:
        raise ValueError(f"Unknown grouping: {by}")

    daily = keyed.groupBy("date", "series_id").agg(F.sum("price").alias("revenue"))
    calendar = spark.sql(f"SELECT explode(sequence(DATE'{start}', DATE'{end}', INTERVAL 1 DAY)) AS date")
    grid = calendar.crossJoin(daily.select("series_id").distinct())
    return (
        grid.join(daily, ["date", "series_id"], "left")
        .select("date", "series_id", F.round(F.coalesce("revenue", F.lit(0.0)), 2).alias("revenue"))
        .orderBy("series_id", "date")
    )


def panel_to_wide(pdf: pd.DataFrame) -> pd.DataFrame:
    """Long ``date, series_id, revenue`` -> wide frame dates x series (freq 'D')."""
    wide = pdf.pivot(index="date", columns="series_id", values="revenue")
    wide.index = pd.to_datetime(wide.index)
    return wide.sort_index().asfreq("D")


def load_daily_sales(spark: SparkSession, path: str = PROVISIONAL_PATH) -> pd.DataFrame:
    """Load a series that follows the contract into pandas, indexed by date (freq 'D')."""
    pdf = spark.read.parquet(path).toPandas()
    validate_contract(pdf)
    pdf["date"] = pd.to_datetime(pdf["date"])
    return pdf.set_index("date").sort_index().asfreq("D")


def validate_contract(pdf: pd.DataFrame) -> None:
    """Raise if the series breaks the gold/sales_daily contract."""
    missing = set(CONTRACT_COLUMNS) - set(pdf.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    dates = pd.to_datetime(pdf["date"]).sort_values()
    if dates.duplicated().any():
        raise ValueError("Duplicate dates in the series")
    expected = pd.date_range(dates.iloc[0], dates.iloc[-1], freq="D")
    if len(expected) != len(dates):
        raise ValueError(f"Series has gaps: {len(expected) - len(dates)} missing days")
    if pdf[["revenue", "orders", "items"]].isna().any().any():
        raise ValueError("Null values in the series (days without sales must be 0)")
