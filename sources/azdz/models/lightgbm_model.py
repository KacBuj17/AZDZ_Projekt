"""LightGBM one-step-ahead model with recursive multi-step forecasting."""

import lightgbm as lgb
import pandas as pd

from azdz.features import FEATURE_COLS, TARGET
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
    def __init__(self, **params):
        self.params = {**DEFAULT_PARAMS, **params}

    def fit(self, features: pd.DataFrame) -> "LightGBMForecaster":
        """Train on a feature frame (e.g. ``make_features_spark(...).toPandas()``) limited to training dates."""
        data = features.dropna(subset=FEATURE_COLS + [TARGET])
        self.model_ = lgb.LGBMRegressor(**self.params).fit(data[FEATURE_COLS], data[TARGET])
        return self

    def forecast(self, history: pd.Series, horizon: int) -> pd.Series:
        return recursive_forecast(history, horizon, lambda x: self.model_.predict(x[FEATURE_COLS])[0])

    def feature_importance(self) -> pd.Series:
        return pd.Series(self.model_.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
