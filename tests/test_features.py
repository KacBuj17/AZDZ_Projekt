import datetime as dt

import numpy as np
import pandas as pd

from azdz.features import FEATURE_COLS, MAX_LAG, black_fridays, features_for_next_day, make_features_pd, make_features_spark


def _series(n=120):
    rng = np.random.default_rng(0)
    idx = pd.date_range("2017-10-01", periods=n, freq="D")  # covers Black Friday and holidays
    return pd.Series(rng.uniform(100, 1000, n).round(2), index=idx)


def test_black_friday_dates():
    assert black_fridays([2017, 2018]) == [dt.date(2017, 11, 24), dt.date(2018, 11, 23)]


def test_no_target_leakage():
    y = _series()
    feats = make_features_pd(y)
    t = y.index[50]
    assert feats.loc[t, "lag_1"] == y.iloc[49]
    assert feats.loc[t, "roll_mean_7"] == y.iloc[43:50].mean()


def test_spark_and_pandas_features_match(spark):
    y = _series()
    sdf = spark.createDataFrame(pd.DataFrame({"date": y.index.date, "revenue": y.values}))
    from_spark = make_features_spark(sdf).toPandas()
    from_spark["date"] = pd.to_datetime(from_spark["date"])
    from_spark = from_spark.set_index("date").sort_index()
    from_pd = make_features_pd(y)
    pd.testing.assert_frame_equal(
        from_spark[FEATURE_COLS].astype(float), from_pd[FEATURE_COLS].astype(float),
        check_names=False, check_freq=False, check_index_type=False, rtol=1e-9,
    )


def test_next_day_features_equal_full_frame():
    y = _series()
    history = y.iloc[:-1]
    row = features_for_next_day(history)
    expected = make_features_pd(y).iloc[[-1]][FEATURE_COLS]
    assert row.index[0] == y.index[-1]
    pd.testing.assert_frame_equal(row.astype(float), expected.astype(float), check_freq=False)
    assert len(history.iloc[-MAX_LAG:]) == MAX_LAG
