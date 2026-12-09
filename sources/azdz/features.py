"""Features for tree-based forecasters (LightGBM, Spark MLlib GBT).

Every feature for day ``t`` uses only values up to ``t-1``, so features built
over the whole series never leak the target. The same features are implemented
twice and kept identical (checked in tests/test_features.py):

- ``make_features_spark``: Spark window functions, used to build the training set,
- ``make_features_pd``: pandas, used for recursive multi-step forecasting,
  where each forecast becomes the input for the next day.

Calendar features only use information known in advance (dates of holidays and
retail events), so they are valid for any future day.
"""

import datetime as dt

import holidays
import numpy as np
import pandas as pd
from dateutil.easter import easter
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

LAGS = (1, 7, 14, 28)
WINDOWS = (7, 28)
MAX_LAG = max(max(LAGS), max(WINDOWS))
TARGET = "y"
LEVEL_COL = "roll_mean_28"  # reference level for relative (level-invariant) features
SERIES_COL = "series_id"

LAG_COLS = [f"lag_{k}" for k in LAGS]
ROLL_COLS = [f"roll_{stat}_{w}" for w in WINDOWS for stat in ("mean", "std")]


# ----------------------------------------------------------------------------- calendar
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


def _days(start: dt.date, end: dt.date) -> list[dt.date]:
    return [start + dt.timedelta(days=i) for i in range((end - start).days + 1)]


def _mothers_day(year: int) -> dt.date:
    """Brazilian Mother's Day: second Sunday of May."""
    may1 = dt.date(year, 5, 1)
    return may1 + dt.timedelta(days=(6 - may1.weekday()) % 7 + 7)


def event_dates(years) -> dict[str, list[dt.date]]:
    """Dates of every calendar flag; shared by the pandas and Spark implementations."""
    years = list(years)
    ev = {
        "is_holiday": brazil_holidays(years),
        "is_black_friday": black_fridays(years),
        "is_black_friday_week": [],    # Monday before Black Friday .. Cyber Monday
        "is_pre_christmas": [],        # gift shopping
        "is_christmas_new_year": [],   # shopping pause
        "is_mothers_day_window": [],   # one of the biggest retail dates in Brazil
        "is_consumer_day_window": [],  # Dia do Consumidor (15 March) promotions
        "is_carnival": [],             # Saturday .. Ash Wednesday
    }
    for y in years:
        bf = black_fridays([y])[0]
        ev["is_black_friday_week"] += _days(bf - dt.timedelta(days=4), bf + dt.timedelta(days=3))
        ev["is_pre_christmas"] += _days(dt.date(y, 12, 1), dt.date(y, 12, 23))
        ev["is_christmas_new_year"] += _days(dt.date(y, 12, 24), dt.date(y, 12, 31)) + [dt.date(y, 1, 1)]
        md = _mothers_day(y)
        ev["is_mothers_day_window"] += _days(md - dt.timedelta(days=7), md)
        ev["is_consumer_day_window"] += _days(dt.date(y, 3, 12), dt.date(y, 3, 18))
        e = easter(y)
        ev["is_carnival"] += _days(e - dt.timedelta(days=50), e - dt.timedelta(days=46))
    return ev


EVENT_COLS = list(event_dates([2017]).keys())
CALENDAR_COLS = ["dow", "month", "day_of_month"] + EVENT_COLS
FEATURE_COLS = LAG_COLS + ROLL_COLS + CALENDAR_COLS


def calendar_features(dates: pd.DatetimeIndex) -> pd.DataFrame:
    dates = pd.DatetimeIndex(dates)
    years = range(dates.min().year, dates.max().year + 1)
    out = {"dow": dates.dayofweek, "month": dates.month, "day_of_month": dates.day}  # Monday = 0
    for name, days in event_dates(years).items():
        out[name] = dates.isin(pd.DatetimeIndex(days)).astype(int)
    return pd.DataFrame(out, index=dates)


# ----------------------------------------------------------------------------- pandas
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


# ----------------------------------------------------------------------------- Spark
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
    ]
    cols += [F.col(date_col).isin(days).cast("int").alias(name) for name, days in event_dates(years).items()]
    cols.append(F.col(value_col).cast("double").alias(TARGET))
    return sdf.select(*cols)


# ----------------------------------------------------------------------------- relative transform
def relative_feature_cols(include_level: bool = True) -> list[str]:
    cols = [c for c in FEATURE_COLS if c != LEVEL_COL]
    return cols + ["log_level"] if include_level else cols


def to_relative(X: pd.DataFrame) -> pd.DataFrame:
    """Express lags and rolling stats relative to the 28-day mean level (log scale).

    Tree models cannot extrapolate beyond the values seen in training; relative
    features and target make them independent of the absolute sales level.
    """
    out = X.copy()
    level = np.log1p(X[LEVEL_COL].clip(lower=0))
    for c in LAG_COLS + ["roll_mean_7"]:
        out[c] = np.log1p(X[c].clip(lower=0)) - level
    for c in ("roll_std_7", "roll_std_28"):
        out[c] = X[c] / (X[LEVEL_COL] + 1)
    out["log_level"] = level
    return out.drop(columns=[LEVEL_COL])


def relative_target(y: pd.Series, X: pd.DataFrame) -> pd.Series:
    """log1p(y) - log1p(28-day level)."""
    return np.log1p(y.clip(lower=0)) - np.log1p(X[LEVEL_COL].clip(lower=0))


def from_relative(pred, X: pd.DataFrame) -> np.ndarray:
    return np.expm1(np.asarray(pred, float) + np.log1p(X[LEVEL_COL].clip(lower=0).to_numpy(float)))
