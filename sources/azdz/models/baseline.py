"""Seasonal naive baseline: each day repeats the value from one season (week) earlier."""

import numpy as np
import pandas as pd


def seasonal_naive(history: pd.Series, horizon: int, season_length: int = 7) -> pd.Series:
    last_season = history.iloc[-season_length:].to_numpy(dtype=float)
    index = pd.date_range(history.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    return pd.Series(np.resize(last_season, horizon), index=index)
