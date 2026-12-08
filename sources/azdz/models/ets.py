"""Holt–Winters exponential smoothing (ETS) from statsmodels."""

import warnings

import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

ETS_VARIANTS = {
    "add_add": dict(trend="add", damped_trend=False, seasonal="add"),
    "add_damped_add": dict(trend="add", damped_trend=True, seasonal="add"),
    "add_damped_mul": dict(trend="add", damped_trend=True, seasonal="mul"),
}


def fit_ets(history: pd.Series, variant: str, season_length: int = 7):
    model = ExponentialSmoothing(
        history.astype(float),
        seasonal_periods=season_length,
        initialization_method="estimated",
        **ETS_VARIANTS[variant],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # convergence warnings on short series
        return model.fit(optimized=True)


def compare_variants(history: pd.Series, season_length: int = 7) -> pd.DataFrame:
    """AIC of every variant on the training data (multiplicative needs strictly positive data)."""
    rows = []
    for name in ETS_VARIANTS:
        try:
            rows.append({"variant": name, "aic": fit_ets(history, name, season_length).aic})
        except (ValueError, ZeroDivisionError) as e:
            rows.append({"variant": name, "aic": float("nan"), "error": str(e)})
    return pd.DataFrame(rows).sort_values("aic")


class ETSForecaster:
    """ETS with the variant chosen by AIC on the training data only (no peeking at the test set)."""

    def __init__(self, variant: str | None = None, season_length: int = 7):
        self.variant = variant
        self.season_length = season_length

    def forecast(self, history: pd.Series, horizon: int) -> pd.Series:
        if self.variant is None:
            self.selected_ = compare_variants(history, self.season_length).iloc[0]["variant"]
        else:
            self.selected_ = self.variant
        self.fitted_ = fit_ets(history, self.selected_, self.season_length)
        return self.fitted_.forecast(horizon).clip(lower=0)
