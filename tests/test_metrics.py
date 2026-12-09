import numpy as np
import pytest

from azdz.metrics import evaluate, mae, rmse, smape, smape_weekly


def test_perfect_forecast():
    y = [1.0, 2.0, 3.0]
    assert evaluate(y, y) == {"mae": 0.0, "rmse": 0.0, "smape": 0.0}


def test_known_values():
    y, p = [10, 20], [12, 16]
    assert mae(y, p) == pytest.approx(3.0)
    assert rmse(y, p) == pytest.approx(np.sqrt((4 + 16) / 2))
    assert smape(y, p) == pytest.approx(100 * (2 * 2 / 22 + 2 * 4 / 36) / 2)


def test_smape_handles_zero_days():
    assert smape([0, 0], [0, 0]) == 0.0
    assert smape([0], [5]) == pytest.approx(200.0)


def test_smape_weekly_sums_weeks():
    import pandas as pd

    idx = pd.date_range("2018-01-01", periods=14, freq="D")  # two full weeks (Mon-Sun)
    actual = pd.Series(10.0, index=idx)
    forecast = pd.Series([20.0, 0.0, 20.0, 0.0, 20.0, 0.0, 10.0] * 2, index=idx)  # wrong daily, right weekly
    assert smape(actual, forecast) > 100
    assert smape_weekly(actual, forecast) == 0.0
