"""Chronological train/test split and rolling-origin (walk-forward) folds.

Time series are never split randomly: the model may only see the past.
"""

from dataclasses import dataclass

import pandas as pd

DEFAULT_HORIZON = 56  # 8 weeks of daily data (confirm after EDA, D4)


@dataclass(frozen=True)
class Fold:
    index: int
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def walk_forward_folds(
    dates: pd.DatetimeIndex, horizon: int = DEFAULT_HORIZON, n_folds: int = 3, step: int | None = None
) -> list[Fold]:
    """Rolling-origin folds, oldest first; the last fold tests on the final ``horizon`` days.

    Each fold trains on everything before ``test_start`` (expanding window) and
    tests on the next ``horizon`` days. Origins are ``step`` days apart (default: horizon,
    so test windows do not overlap).
    """
    step = step or horizon
    dates = pd.DatetimeIndex(dates).sort_values()
    folds = []
    for k in range(n_folds):
        end_pos = len(dates) - 1 - (n_folds - 1 - k) * step
        start_pos = end_pos - horizon + 1
        if start_pos < 1:
            raise ValueError("Not enough data for the requested folds")
        folds.append(Fold(k, dates[start_pos - 1], dates[start_pos], dates[end_pos]))
    return folds


def split(series: pd.Series | pd.DataFrame, fold: Fold):
    """Return (train, test) for a fold."""
    return series.loc[: fold.train_end], series.loc[fold.test_start : fold.test_end]


def chronological_split(series: pd.Series | pd.DataFrame, horizon: int = DEFAULT_HORIZON):
    """Hold-out split: train = everything but the last ``horizon`` days (T5.1)."""
    fold = walk_forward_folds(series.index, horizon=horizon, n_folds=1)[0]
    return split(series, fold)
