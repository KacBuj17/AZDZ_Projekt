"""Forecast accuracy metrics: MAE, RMSE and sMAPE."""

import numpy as np


def mae(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def smape(y_true, y_pred) -> float:
    """Symmetric MAPE in percent, range [0, 200].

    Used instead of MAPE, which is undefined on zero-sales days.
    A day where both actual and forecast are 0 counts as a perfect forecast.
    """
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    denom = np.abs(y_true) + np.abs(y_pred)
    ratio = np.divide(2 * np.abs(y_true - y_pred), denom, out=np.zeros_like(denom), where=denom != 0)
    return float(100 * np.mean(ratio))


def evaluate(y_true, y_pred) -> dict:
    return {"mae": mae(y_true, y_pred), "rmse": rmse(y_true, y_pred), "smape": smape(y_true, y_pred)}


def smape_weekly(y_true, y_pred) -> float:
    """sMAPE of weekly totals (both inputs: pd.Series indexed by date)."""
    return smape(y_true.resample("W").sum(), y_pred.reindex(y_true.index).resample("W").sum())
