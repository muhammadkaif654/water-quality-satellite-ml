"""Evaluation metrics used in Chen et al. (2026), Section 2.4: MAE, RMSE, R2, MAPE.

All metrics are computed on the dataset's (normalised) pH scale, as in the paper.
"""
from __future__ import annotations

import numpy as np


def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def r2(y, p) -> float:
    y, p = np.asarray(y), np.asarray(p)
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def mape(y, p) -> float:
    """Mean absolute percentage error, in %."""
    y, p = np.asarray(y), np.asarray(p)
    return float(np.mean(np.abs((y - p) / y)) * 100)


def all_metrics(y, p) -> dict[str, float]:
    return {"MAE": mae(y, p), "RMSE": rmse(y, p), "R2": r2(y, p), "MAPE": mape(y, p)}
