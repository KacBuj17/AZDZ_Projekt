import numpy as np
import pandas as pd
import pytest

from azdz.models.direct import DirectLightGBMForecaster, build_direct_frame


@pytest.fixture
def wide():
    rng = np.random.default_rng(1)
    idx = pd.date_range("2017-01-02", periods=500, freq="D")
    weekly = np.tile([1.2, 1.1, 1.0, 1.0, 0.9, 0.7, 0.8], 80)[:500]
    return pd.DataFrame({"a": 1000 * weekly * rng.uniform(0.9, 1.1, 500), "b": 50 * weekly * rng.uniform(0.5, 1.5, 500)}, index=idx)


def test_features_match_manual_computation(wide):
    origin, h = 450, 10
    frame = build_direct_frame(wide, horizon=14, origins=np.array([origin]))
    row = frame[(frame["h"] == h) & (frame["series_id"] == "a")].iloc[0]
    y = wide["a"].to_numpy()
    level = y[origin - 27 : origin + 1].mean()
    target_pos = origin + h
    same_dow = y[[target_pos - 14, target_pos - 21, target_pos - 28, target_pos - 35]]  # ceil(10/7)=2 weeks back
    assert row["origin"] == wide.index[origin] and row["target_date"] == wide.index[target_pos]
    assert row["level"] == pytest.approx(level)
    assert row["y"] == pytest.approx(y[target_pos])
    assert row["rel_same_dow_4"] == pytest.approx(np.log1p(same_dow.mean()) - np.log1p(level))
    assert row["rel_last"] == pytest.approx(np.log1p(y[origin]) - np.log1p(level))


def test_no_leakage_from_after_origin(wide):
    origin = 450
    base = build_direct_frame(wide, horizon=56, origins=np.array([origin]))
    changed = wide.copy()
    changed.iloc[origin + 1 :] *= 10  # future values must not affect features
    other = build_direct_frame(changed, horizon=56, origins=np.array([origin]))
    cols = [c for c in base.columns if c not in ("y", "origin", "target_date", "series_id")]
    pd.testing.assert_frame_equal(base[cols], other[cols])


def test_forecast_shape_and_total(wide):
    m = DirectLightGBMForecaster(horizon=14, n_estimators=50).fit(wide)
    panel = m.forecast_panel(wide)
    assert panel.shape == (14, 2) and (panel >= 0).all().all()
    assert panel.index[0] == wide.index[-1] + pd.Timedelta(days=1)
    pd.testing.assert_series_equal(m.forecast(wide), panel.sum(axis=1).rename(None), check_freq=False)
