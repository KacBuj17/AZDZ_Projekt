"""Features for tree-based forecasters (LightGBM, Spark MLlib GBT).

Every feature for day ``t`` uses only values up to ``t-1``, so features built
over the whole series never leak the target. The same features are implemented
twice and kept identical (checked in tests/test_features.py):

- ``make_features_spark``: Spark window functions, used to build the training set,
- ``make_features_pd``: pandas, used for recursive multi-step forecasting,
  where each forecast becomes the input for the next day.
"""

import datetime as dt

import holidays
import numpy as np
import pandas as pd
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

LAGS = (1, 7, 14, 28)
WINDOWS = (7, 28)
MAX_LAG = max(max(LAGS), max(WINDOWS))
TARGET = "y"
CALENDAR_COLS = ["dow", "month", "day_of_month", "is_holiday", "is_black_friday"]
FEATURE_COLS = (
    [f"lag_{k}" for k in LAGS]
    + [f"roll_{stat}_{w}" for w in WINDOWS for stat in ("mean", "std")]
    + CALENDAR_COLS
)


def black_fridays(years) -> list[dt.date]:
    """Black Friday = the day after the 4th Thursday of November."""
    out = []
    for y in years:
        nov1 = dt.date(y, 11, 1)
        first_thu = nov1 + dt.timedelta(days=(3 - nov1.weekday()) % 7)
        out.append(first_thu + dt.timedelta(days=22))
    return out


def brazil_holidays(years) -> list[dt.date]:
    return sorted(holidays.Brazil(years=list(years)).keys())


def calendar_features(dates: pd.DatetimeIndex) -> pd.DataFrame:
    dates = pd.DatetimeIndex(dates)
    years = range(dates.min().year, dates.max().year + 1)
    hol = pd.DatetimeIndex(brazil_holidays(years))
    bf = pd.DatetimeIndex(black_fridays(years))
    return pd.DataFrame(
        {
            "dow": dates.dayofweek,  # Monday = 0
            "month": dates.month,
            "day_of_month": dates.day,
            "is_holiday": dates.isin(hol).astype(int),
            "is_black_friday": dates.isin(bf).astype(int),
        },
        index=dates,
    )


def make_features_pd(y: pd.Series) -> pd.DataFrame:
    """Features for every date of ``y`` (target in column ``y``; NaN where history is too short)."""
    past = y.shift(1)
    feats = {f"lag_{k}": y.shift(k) for k in LAGS}
    for w in WINDOWS:
        feats[f"roll_mean_{w}"] = past.rolling(w).mean()
        feats[f"roll_std_{w}"] = past.rolling(w).std()  # sample std, like Spark stddev_samp
    out = pd.DataFrame(feats, index=y.index).join(calendar_features(y.index))
    out[TARGET] = y
    return out[FEATURE_COLS + [TARGET]]


def features_for_next_day(history: pd.Series) -> pd.DataFrame:
    """One-row feature frame for the day after the end of ``history``."""
    next_day = history.index[-1] + pd.Timedelta(days=1)
    tail = history.iloc[-MAX_LAG:]
    extended = pd.concat([tail, pd.Series([np.nan], index=[next_day])])
    return make_features_pd(extended).iloc[[-1]][FEATURE_COLS]


def make_features_spark(sdf: DataFrame, value_col: str = "revenue", date_col: str = "date") -> DataFrame:
    """Spark version of ``make_features_pd``; returns ``date``, features and target ``y``."""
    bounds = sdf.agg(F.min(date_col).alias("lo"), F.max(date_col).alias("hi")).first()
    years = range(bounds["lo"].year, bounds["hi"].year + 1)

    w = Window.orderBy(date_col)  # single small series, one partition is fine
    cols = [F.col(date_col).alias("date")]
    cols += [F.lag(value_col, k).over(w).alias(f"lag_{k}") for k in LAGS]
    for n in WINDOWS:
        frame = w.rowsBetween(-n, -1)
        full = F.count(value_col).over(frame) == n  # same as pandas: NaN until the window is full
        cols.append(F.when(full, F.avg(value_col).over(frame)).alias(f"roll_mean_{n}"))
        cols.append(F.when(full, F.stddev_samp(value_col).over(frame)).alias(f"roll_std_{n}"))
    cols += [
        ((F.dayofweek(date_col) + 5) % 7).alias("dow"),  # Spark: Sunday = 1 -> Monday = 0
        F.month(date_col).alias("month"),
        F.dayofmonth(date_col).alias("day_of_month"),
        F.col(date_col).isin(brazil_holidays(years)).cast("int").alias("is_holiday"),
        F.col(date_col).isin(black_fridays(years)).cast("int").alias("is_black_friday"),
        F.col(value_col).cast("double").alias(TARGET),
    ]
    return sdf.select(*cols)
