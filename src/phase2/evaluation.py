"""Phase 2 metrics and tests. No project imports (also embedded in the Kaggle notebooks)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def metrics(y, p) -> dict[str, float]:
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = y - p
    return {"MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e ** 2))),
            "R2": float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2))}


def skill(model_mae: float, reference_mae: float) -> float:
    """Skill score in %: 100 * (1 - MAE_model / MAE_reference). Positive = better than the reference."""
    return 100.0 * (1.0 - model_mae / reference_mae)


def daily_abs_error(df: pd.DataFrame, pred_col: str, y_col: str = "y", day_col: str = "target_day"):
    """Mean absolute error per target day (averaged over stations), sorted by day."""
    return (df[y_col] - df[pred_col]).abs().groupby(df[day_col]).mean().sort_index()


def diebold_mariano(d: np.ndarray):
    """DM statistic for a loss differential series d (Newey-West variance, lag T^(1/3)).

    d = loss(model A) - loss(model B) per day; negative mean -> A is better. Returns (dm, p, lag).
    """
    d = np.asarray(d, float)
    T = len(d)
    L = int(np.floor(T ** (1 / 3)))
    dc = d - d.mean()
    lrv = np.sum(dc ** 2) / T
    for k in range(1, L + 1):
        lrv += 2 * (1 - k / (L + 1)) * np.sum(dc[k:] * dc[:-k]) / T
    dm = d.mean() / np.sqrt(lrv / T)
    return float(dm), float(2 * stats.norm.sf(abs(dm))), L


def block_bootstrap_mae(daily_err: np.ndarray, iterations: int = 1000, block: int = 5,
                        seed: int = 42) -> tuple[float, float]:
    """95 % CI of the mean daily MAE with a circular block bootstrap over days."""
    rng = np.random.default_rng(seed)
    e = np.asarray(daily_err, float)
    T = len(e)
    n_blocks = int(np.ceil(T / block))
    means = np.empty(iterations)
    for i in range(iterations):
        starts = rng.integers(0, T, n_blocks)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:T] % T
        means[i] = e[idx].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)
