import numpy as np
import pandas as pd
import pytest

from azdz.models.baseline import seasonal_naive
from azdz.models.ets import ETSForecaster


@pytest.fixture
def weekly_series():
    idx = pd.date_range("2018-01-01", periods=140, freq="D")
    pattern = np.array([10, 12, 14, 13, 11, 6, 5], float)
    return pd.Series(np.tile(pattern, 20) * 100, index=idx)


def test_seasonal_naive_repeats_last_week(weekly_series):
    fc = seasonal_naive(weekly_series, horizon=10)
    assert fc.index[0] == weekly_series.index[-1] + pd.Timedelta(days=1)
    expected = [weekly_series.loc[d - pd.Timedelta(days=7)] if d - pd.Timedelta(days=7) in weekly_series.index
                else fc.loc[d - pd.Timedelta(days=7)] for d in fc.index]
    np.testing.assert_allclose(fc.values, expected)


def test_ets_recovers_pure_seasonality(weekly_series):
    model = ETSForecaster()
    fc = model.forecast(weekly_series, 14)
    assert len(fc) == 14 and (fc >= 0).all()
    np.testing.assert_allclose(fc.values, np.tile(weekly_series.iloc[-7:].values, 2), rtol=0.05)
