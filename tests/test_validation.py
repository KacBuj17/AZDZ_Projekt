import pandas as pd
import pytest

from azdz.validation import chronological_split, split, walk_forward_folds


@pytest.fixture
def series():
    idx = pd.date_range("2020-01-01", periods=200, freq="D")
    return pd.Series(range(200), index=idx, dtype=float)


def test_last_fold_ends_at_series_end(series):
    folds = walk_forward_folds(series.index, horizon=14, n_folds=3)
    assert folds[-1].test_end == series.index[-1]
    assert [f.index for f in folds] == [0, 1, 2]


def test_folds_are_chronological_and_disjoint(series):
    folds = walk_forward_folds(series.index, horizon=14, n_folds=3)
    for f in folds:
        train, test = split(series, f)
        assert len(test) == 14
        assert train.index.max() < test.index.min()
        assert train.index.max() + pd.Timedelta(days=1) == test.index.min()
    for a, b in zip(folds, folds[1:]):
        assert a.test_end < b.test_start


def test_chronological_split(series):
    train, test = chronological_split(series, horizon=56)
    assert len(test) == 56 and len(train) == 144
    assert test.index.min() > train.index.max()


def test_not_enough_data(series):
    with pytest.raises(ValueError):
        walk_forward_folds(series.index, horizon=100, n_folds=3)
