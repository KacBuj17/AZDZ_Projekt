"""Direct multi-horizon LightGBM (single series or many series at once).

Instead of predicting one day ahead and feeding forecasts back (recursive), one
model predicts day ``origin + h`` for every ``h`` in 1..horizon directly, using only
what is known at the forecast origin. No feedback loop means no error
accumulation and no runaway forecasts for small, intermittent series, which makes
the global (multi-series) model stable.

Training rows: every (origin, h, series) with the target inside the training
data, i.e. ``horizon`` rows per origin and series.

Features (all relative to the 28-day level at the origin, so trees do not have to
extrapolate absolute values):
- ``h``, recent dynamics: last value, 7-day level, 28-day volatility,
- weekly profile: mean of the last 4 values on the target's weekday (and the last one alone),
- yearly profile: value 364 days before the target relative to the level back then,
- calendar of the target day (weekday, month, holidays, retail events),
- absolute log level and series id (global model).
Target: ``y[origin + h] / (level + 1)``; a squared-error model on this ratio estimates
the mean, so per-series forecasts sum to an unbiased total.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd

from azdz.features import CALENDAR_COLS, SERIES_COL, calendar_features

MIN_HISTORY = 27  # first origin with a full 28-day level (same-weekday lookups reach origin-27 at most)
YEAR = 364                 # 52 weeks: same weekday one year earlier

DIRECT_COLS = [
    "h", "rel_last", "rel_level_7", "cv_28", "rel_same_dow_4", "rel_same_dow_1", "rel_last_year", "log_level",
] + CALENDAR_COLS

DEFAULT_PARAMS = dict(
    n_estimators=700,
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=42,
    verbose=-1,
)


def _rolling_mean(Y: np.ndarray, w: int) -> np.ndarray:
    """Mean of rows p-w+1..p for every row p (NaN where the window is incomplete)."""
    c = np.vstack([np.zeros((1, Y.shape[1])), np.cumsum(Y, axis=0)])
    out = np.full_like(Y, np.nan)
    out[w - 1 :] = (c[w:] - c[:-w]) / w
    return out


def _rolling_std(Y: np.ndarray, w: int) -> np.ndarray:
    mean = _rolling_mean(Y, w)
    sq = _rolling_mean(Y**2, w)
    return np.sqrt(np.clip(sq - mean**2, 0, None) * w / (w - 1))


def build_direct_frame(
    wide: pd.DataFrame, horizon: int, origins: np.ndarray | None = None, origin_step: int = 1
) -> pd.DataFrame:
    """Long frame of (origin, h, series) rows with features and target ``y`` (NaN beyond the data).

    ``wide``: dates x series history. ``origins``: positions in ``wide`` to use as
    forecast origins; default every ``origin_step``-th position with enough history.
    """
    Y = wide.to_numpy(float)
    T, S = Y.shape
    dates = wide.index
    if origins is None:
        origins = np.arange(MIN_HISTORY, T, origin_step)
    origins = np.asarray(origins)

    level = _rolling_mean(Y, 28)
    level7 = _rolling_mean(Y, 7)
    std28 = _rolling_std(Y, 28)
    all_dates = dates.append(pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=horizon, freq="D"))
    cal = calendar_features(all_dates)

    def rel(x, lvl):
        return np.log1p(np.clip(x, 0, None)) - np.log1p(np.clip(lvl, 0, None))

    lv = level[origins]  # (n_origins, S)
    frames = []
    for h in range(1, horizon + 1):
        target_pos = origins + h
        k_min = -(-h // 7)  # ceil(h / 7): nearest same weekday not after the origin
        dow_pos = target_pos[:, None] - 7 * (k_min + np.arange(4))[None, :]  # (n, 4)
        same_dow = Y[np.clip(dow_pos, 0, None)]                              # (n, 4, S)
        same_dow[dow_pos < 0] = np.nan
        year_pos = target_pos - YEAR
        ok_year = year_pos - h >= 27
        last_year = np.full_like(lv, np.nan)
        last_year[ok_year] = rel(Y[year_pos[ok_year]], level[year_pos[ok_year] - h])

        target = np.full_like(lv, np.nan)
        inside = target_pos < T
        target[inside] = Y[target_pos[inside]]

        block = {
            "h": np.full_like(lv, h),
            "rel_last": rel(Y[origins], lv),
            "rel_level_7": rel(level7[origins], lv),
            "cv_28": std28[origins] / (lv + 1),
            "rel_same_dow_4": rel(np.nanmean(same_dow, axis=1), lv),
            "rel_same_dow_1": rel(same_dow[:, 0], lv),
            "rel_last_year": last_year,
            "log_level": np.log1p(np.clip(lv, 0, None)),
            "level": lv,
            "y": target,
        }
        df = pd.DataFrame({k: v.ravel() for k, v in block.items()})
        df[SERIES_COL] = np.tile(np.asarray(wide.columns), len(origins))
        df["origin"] = np.repeat(dates[origins], S)
        df["target_date"] = np.repeat(all_dates[target_pos], S)
        frames.append(df)

    out = pd.concat(frames, ignore_index=True)
    cal_rows = cal.loc[out["target_date"]].reset_index(drop=True)
    for c in CALENDAR_COLS:
        out[c] = cal_rows[c].to_numpy()
    return out


class DirectLightGBMForecaster:
    """Direct multi-horizon LightGBM. Works on a single series (``pd.Series``) or many (``pd.DataFrame``)."""

    def __init__(self, horizon: int = 56, origin_step: int = 1, weighted: bool = True, **params):
        self.horizon = horizon
        self.origin_step = origin_step
        self.weighted = weighted
        self.params = {**DEFAULT_PARAMS, **params}

    @staticmethod
    def _wide(history) -> pd.DataFrame:
        return history.to_frame("total") if isinstance(history, pd.Series) else history

    def _X(self, frame: pd.DataFrame) -> pd.DataFrame:
        X = frame[DIRECT_COLS].copy()
        if self.global_:
            X[SERIES_COL] = pd.Categorical(frame[SERIES_COL], categories=self.series_)
        return X

    def fit(self, history) -> "DirectLightGBMForecaster":
        wide = self._wide(history).astype(float)
        self.series_ = list(wide.columns)
        self.global_ = len(self.series_) > 1
        frame = build_direct_frame(wide, self.horizon, origin_step=self.origin_step).dropna(subset=["y", "level"])
        y = frame["y"] / (frame["level"] + 1)
        weight = (frame["level"] + 1).to_numpy() if self.weighted and self.global_ else None
        kwargs = {"categorical_feature": [SERIES_COL]} if self.global_ else {}
        self.model_ = lgb.LGBMRegressor(**self.params).fit(self._X(frame), y, sample_weight=weight, **kwargs)
        self.train_rows_ = len(frame)
        return self

    def forecast_panel(self, history) -> pd.DataFrame:
        wide = self._wide(history)[self.series_].astype(float)
        frame = build_direct_frame(wide, self.horizon, origins=np.array([len(wide) - 1]))
        pred = np.clip(self.model_.predict(self._X(frame)), 0, None) * (frame["level"].to_numpy() + 1)
        frame["forecast"] = pred
        return frame.pivot(index="target_date", columns=SERIES_COL, values="forecast")[self.series_].asfreq("D")

    def forecast(self, history, horizon: int | None = None) -> pd.Series:
        """Forecast of the total (sum over series for a panel)."""
        if horizon is not None and horizon != self.horizon:
            raise ValueError(f"model was trained for horizon {self.horizon}")
        return self.forecast_panel(history).sum(axis=1).rename(None)

    def feature_importance(self) -> pd.Series:
        cols = DIRECT_COLS + ([SERIES_COL] if self.global_ else [])
        return pd.Series(self.model_.feature_importances_, index=cols).sort_values(ascending=False)
