"""LightGBM one-step-ahead model with recursive multi-step forecasting (single series)."""

import lightgbm as lgb
import pandas as pd

from azdz.features import FEATURE_COLS, TARGET, from_relative, relative_feature_cols, relative_target, to_relative
from azdz.models.recursive import recursive_forecast

DEFAULT_PARAMS = dict(
    n_estimators=600,
    learning_rate=0.03,
    num_leaves=15,
    min_child_samples=10,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=42,
    verbose=-1,
)


class LightGBMForecaster:
    """
    relative=False: predict absolute sales from absolute lags and rolling stats.
    relative=True:  predict log(sales / 28-day mean level) from level-relative features
                    (trees cannot extrapolate to sales levels not seen in training).
    include_level:  with relative=True, also give the model the absolute log level.
    """

    def __init__(self, relative: bool = False, include_level: bool = True, **params):
        self.relative = relative
        self.include_level = include_level
        self.params = {**DEFAULT_PARAMS, **params}
        self.cols_ = relative_feature_cols(include_level) if relative else FEATURE_COLS

    def _X(self, feats: pd.DataFrame) -> pd.DataFrame:
        return to_relative(feats)[self.cols_] if self.relative else feats[self.cols_]

    def fit(self, features: pd.DataFrame) -> "LightGBMForecaster":
        """Train on a feature frame indexed by date (e.g. ``make_features_spark(...).toPandas()``)
        limited to training dates."""
        data = features.dropna(subset=FEATURE_COLS + [TARGET])
        y = relative_target(data[TARGET], data) if self.relative else data[TARGET]
        self.model_ = lgb.LGBMRegressor(**self.params).fit(self._X(data), y)
        return self

    def _predict_one(self, x: pd.DataFrame) -> float:
        pred = self.model_.predict(self._X(x))
        return float(from_relative(pred, x)[0] if self.relative else pred[0])

    def forecast(self, history: pd.Series, horizon: int) -> pd.Series:
        return recursive_forecast(history, horizon, self._predict_one)

    def feature_importance(self) -> pd.Series:
        return pd.Series(self.model_.feature_importances_, index=self.cols_).sort_values(ascending=False)
