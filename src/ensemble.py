"""Weighted model fusion from Chen et al. (2026), Section 2.3.

    y_ensemble = sum_i w_i * y_i,   w_i = (1 / MAE_i) / sum_k (1 / MAE_k)      (Eqs. 5-6)

MAE_i is model i's mean validation MAE over 5-fold cross-validation on the
training set. Standardisation is refitted inside every fold (Section 2.4), so
no validation data leak into training.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np
from sklearn.base import clone

from src.data import Standardizer
from src.metrics import mae


def cv_folds(days: np.ndarray, k: int, mode: str = "contiguous_days",
             seed: int = 0) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (train_idx, val_idx) for k folds.

    contiguous_days: split the sorted unique days into k consecutive blocks.
    shuffled:        random row-level folds (ignores time order).
    """
    n = len(days)
    if mode == "contiguous_days":
        blocks = np.array_split(np.unique(days), k)
        for block in blocks:
            val = np.isin(days, block)
            yield np.flatnonzero(~val), np.flatnonzero(val)
    elif mode == "shuffled":
        idx = np.random.default_rng(seed).permutation(n)
        for val in np.array_split(idx, k):
            yield np.setdiff1d(np.arange(n), val), np.sort(val)
    else:
        raise ValueError(f"unknown cv_split: {mode}")


def cross_validate(models: dict, X: np.ndarray, y: np.ndarray, days: np.ndarray, k: int,
                   mode: str, seed: int, log: Callable[[str], None] = print):
    """k-fold CV for each model on the pH scale.

    Returns
        fold_mae: {model: [MAE per fold]}
        oof:      {model: out-of-fold predictions (pH scale), aligned with y}
    """
    fold_mae = {name: [] for name in models}
    oof = {name: np.full(len(y), np.nan) for name in models}
    for f, (tr, va) in enumerate(cv_folds(days, k, mode, seed), start=1):
        scaler = Standardizer().fit(X[tr], y[tr])
        Xtr, ytr = scaler.transform(X[tr], y[tr])
        Xva = scaler.transform(X[va])
        for name, model in models.items():
            m = clone(model).fit(Xtr, ytr)
            p = scaler.inverse_target(m.predict(Xva))
            oof[name][va] = p
            fold_mae[name].append(mae(y[va], p))
        log(f"  fold {f}: " + ", ".join(f"{n} {fold_mae[n][-1]:.4f}" for n in models))
    return fold_mae, oof


def inverse_mae_weights(mean_mae: dict[str, float]) -> dict[str, float]:
    inv = {name: 1.0 / v for name, v in mean_mae.items()}
    total = sum(inv.values())
    return {name: v / total for name, v in inv.items()}


def combine(preds: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    return sum(weights[name] * np.asarray(preds[name]) for name in weights)
