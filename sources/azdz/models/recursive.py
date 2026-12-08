"""Recursive multi-step forecasting for one-step-ahead models."""

from typing import Callable

import pandas as pd

from azdz.features import features_for_next_day


def recursive_forecast(
    history: pd.Series, horizon: int, predict_one: Callable[[pd.DataFrame], float]
) -> pd.Series:
    """Forecast ``horizon`` days ahead, feeding each prediction back as history.

    ``predict_one`` receives a one-row feature frame and returns the forecast for that day.
    Forecasts are clipped at 0 (sales cannot be negative).
    """
    hist = history.astype(float).copy()
    for _ in range(horizon):
        x = features_for_next_day(hist)
        hist.loc[x.index[0]] = max(float(predict_one(x)), 0.0)
    return hist.iloc[-horizon:].asfreq("D")
