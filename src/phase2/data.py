"""Phase 2 data: corrected feature labels, honest tasks and time-ordered splits.

This module has no project imports so that it can be copied unchanged into the
Kaggle notebooks (notebooks/phase2/*.ipynb embed it with %%writefile).

Shapes
    X: (705 days, 37 stations, 11 features), file column order, already 0-1 scaled
    y: (705 days, 37 stations), the target: daily MAXIMUM pH of the same day (0-1 scaled; the file's
       README calls it the daily median, but the USGS records show it is the maximum)
Station k = the k-th USGS site number in text order (the file's location_ids list is misaligned; see load_cube).

Tasks
    forecast (h >= 1): predict y[t + h] from everything observed up to day t,
                       including past pH. Same-day pH of the target day is never used.
    soft sensor (h = 0): predict y[t] from non-pH sensors only (conductance,
                       dissolved oxygen, temperature), optionally their past days.

Split (identical for every model and every horizon)
    a sample belongs to the split of its TARGET day:
    train  = target days 0 .. 422 (the dataset's 423 training days)
    test   = target days 423 .. 704 (the dataset's 282 test days)
    val    = the last `val_days` training target days (a subset of train), used only
             for early stopping, tuning and conformal calibration.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd
import scipy.io as sio

FIRST_DAY = date(2016, 1, 28)
N_TRAIN_DAYS = 423

FILE_NAMES = ["cond_max", "pH_max", "pH_min", "cond_min", "cond_mean",
              "DO_max", "DO_mean", "DO_min", "temp_mean", "temp_min", "temp_max"]
# True meaning of each file column, verified against the original USGS daily records
# (r = 0.995-1.000 on the same day; python -m src.phase2.verify_labels).
CORRECTED_NAMES = ["cond_max", "pH_min", "cond_min", "cond_mean", "DO_max",
                   "pH_median", "DO_mean", "DO_min", "temp_mean", "temp_min", "temp_max"]
# The target (README: "pH median") is the daily MAXIMUM pH of the same day (r = 0.996).
TARGET_NAME = "pH_max"
PH_COLS = [1, 5]                                    # true pH minimum and true pH median
NON_PH_COLS = [c for c in range(11) if c not in PH_COLS]
# Columns a reader trusting the FILE labels would treat as "no pH" (used by Kenawy et al. 2026):
FILE_LABEL_NON_PH_COLS = [c for c, n in enumerate(FILE_NAMES) if not n.startswith("pH")]


@dataclass
class Cube:
    X: np.ndarray                 # (T, N, F)
    y: np.ndarray                 # (T, N)
    station_ids: np.ndarray       # (N,) USGS site numbers (without the leading zero)
    groups: np.ndarray            # (N,) 1..3 connected water system
    dates: pd.DatetimeIndex       # (T,)
    n_train: int = N_TRAIN_DAYS
    names: list[str] = field(default_factory=lambda: list(CORRECTED_NAMES))

    @property
    def T(self) -> int:
        return self.X.shape[0]

    @property
    def N(self) -> int:
        return self.X.shape[1]


def usgs_site_number(station_id: int) -> str:
    """USGS site number with its leading zero (e.g. 2336120 -> 02336120, 219897945 -> 0219897945)."""
    return "0" + str(int(station_id))


def load_cube(path: str, station_order: str = "verified") -> Cube:
    """Load UCI 733 as (days, stations, features).

    station_order="verified" (default): station k of the data arrays is the k-th USGS site number in TEXT
    order (e.g. "021989715" < "02203603"). The file's location_ids (and location_group) are listed in NUMERIC
    order, which attaches the wrong station to 34 of the 37 data rows. Verified against the USGS records:
    with the text order every station's temperature, dissolved oxygen and conductance match with
    r = 0.99-1.00 (python -m src.phase2.verify_labels).
    station_order="file": keep the file's (misaligned) location_ids and location_group, e.g. to reproduce
    published setups.
    """
    mat = sio.loadmat(path)
    X = np.concatenate([np.stack([np.asarray(c, float) for c in mat[k].ravel()]) for k in ("X_tr", "X_te")])
    y = np.concatenate([np.asarray(mat["Y_tr"], float), np.asarray(mat["Y_te"], float)], axis=1).T
    ids = mat["location_ids"].ravel().astype(np.int64)
    groups = np.zeros(len(ids), dtype=int)
    for g, members in enumerate(mat["location_group"].ravel(), start=1):
        groups[np.asarray(members).ravel().astype(int) - 1] = g        # indices refer to location_ids order
    if station_order == "verified":
        order = sorted(range(len(ids)), key=lambda i: usgs_site_number(ids[i]))
        ids, groups = ids[order], groups[order]
    elif station_order != "file":
        raise ValueError(station_order)
    dates = pd.DatetimeIndex([FIRST_DAY + timedelta(days=d) for d in range(X.shape[0])])
    assert X.shape == (705, 37, 11) and y.shape == (705, 37), (X.shape, y.shape)
    return Cube(X, y, ids, groups, dates)


# ------------------------------------------------------------------ tabular samples

def split_of_target_day(target_day: np.ndarray, n_train: int = N_TRAIN_DAYS, val_days: int = 60):
    split = np.where(target_day < n_train, "train", "test").astype(object)
    is_val = (target_day >= n_train - val_days) & (target_day < n_train)
    return split, is_val


def make_tabular(cube: Cube, horizon: int, feature_cols: list[int], lags: list[int] = (0,),
                 ph_history: bool = False, rolling: list[int] = (), spatial: bool = False,
                 calendar: bool = True, val_days: int = 60) -> pd.DataFrame:
    """One row per (origin day t, station s) with target y[t + horizon, s].

    feature_cols  sensor columns used at each lag (indices into the file columns)
    lags          k values; feature x[t - k] enters as <name>_l<k>
    ph_history    add past daily-median pH y[t - k] for the same lags, plus changes
    rolling       rolling means of past pH over these windows (needs ph_history)
    spatial       add the mean past pH of the other stations in the same water system
    calendar      day-of-year sine/cosine of the target day
    Only origins with full history are kept, so every model sees the same rows.
    """
    if horizon == 0 and (ph_history or spatial):
        raise ValueError("the soft sensor (horizon 0) may not use any pH input")
    X, y, T, N = cube.X, cube.y, cube.T, cube.N
    need = max(list(lags) + [w - 1 for w in rolling] + [1 if ph_history else 0])
    origins = np.arange(need, T - horizon)
    t = np.repeat(origins, N)
    s = np.tile(np.arange(N), len(origins))
    cols: dict[str, np.ndarray] = {"origin": t, "target_day": t + horizon, "station": s,
                                   "group": cube.groups[s]}
    for k in lags:
        for c in feature_cols:
            cols[f"{cube.names[c]}_l{k}"] = X[t - k, s, c]
    if ph_history:
        for k in lags:
            cols[f"pH_l{k}"] = y[t - k, s]
        cols["pH_d1"] = y[t, s] - y[t - 1, s]
        # gap-aware rolling means: average of the observed days in the window (a missing day only affects the
        # windows that contain it; identical to a plain mean when nothing is missing, as in UCI 733)
        csum = np.cumsum(np.vstack([np.zeros((1, N)), np.nan_to_num(y)]), axis=0)      # csum[i] = sum y[:i]
        ccnt = np.cumsum(np.vstack([np.zeros((1, N)), ~np.isnan(y)]), axis=0)
        for w in rolling:
            tot, cnt = csum[t + 1, s] - csum[t + 1 - w, s], ccnt[t + 1, s] - ccnt[t + 1 - w, s]
            cols[f"pH_roll{w}"] = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
            cols[f"pH_dev{w}"] = y[t, s] - cols[f"pH_roll{w}"]
    if spatial:
        for k in (0, 1):
            other = np.zeros(len(t))
            for g in np.unique(cube.groups):
                members = np.flatnonzero(cube.groups == g)
                gsum = y[:, members].sum(axis=1)
                sel = cube.groups[s] == g
                n_other = len(members) - 1
                if n_other == 0:          # a group with one station: use the network mean instead
                    other[sel] = (y[t[sel] - k].sum(axis=1) - y[t[sel] - k, s[sel]]) / (N - 1)
                else:
                    other[sel] = (gsum[t[sel] - k] - y[t[sel] - k, s[sel]]) / n_other
            cols[f"pH_group_l{k}"] = other
            cols[f"pH_net_l{k}"] = (y[t - k].sum(axis=1) - y[t - k, s]) / (N - 1)
    if calendar:
        doy = cube.dates[t + horizon].dayofyear.to_numpy()
        cols["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
        cols["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    cols["y"] = y[t + horizon, s]
    if horizon >= 1:
        cols["persistence"] = y[t, s]                   # pH(t+h) := pH(t)
    df = pd.DataFrame(cols)
    df["split"], df["is_val"] = split_of_target_day(df["target_day"].to_numpy(), cube.n_train, val_days)
    return df


META_COLS = ["origin", "target_day", "station", "group", "y", "persistence", "split", "is_val"]


def feature_columns(df: pd.DataFrame, station_feature: bool = True) -> list[str]:
    cols = [c for c in df.columns if c not in META_COLS]
    return (["station"] if station_feature else []) + cols


# ------------------------------------------------------------------ sequence windows (deep models)

def make_windows(cube: Cube, horizon: int, lookback: int, feature_cols: list[int],
                 ph_history: bool = True, val_days: int = 60):
    """Windows for LSTM / TCN / graph models.

    Returns dict with
        x: (S, lookback, N, F_in)  inputs for origins t (days t-lookback+1 .. t)
        y: (S, N)                  target y[t + horizon]
        target_day: (S,)           to split by target day exactly like make_tabular
        split, is_val
    F_in = len(feature_cols) (+1 if ph_history, the daily-median pH channel) + 2 calendar channels.
    """
    if horizon == 0 and ph_history:
        raise ValueError("the soft sensor (horizon 0) may not use any pH input")
    X, y, T, N = cube.X, cube.y, cube.T, cube.N
    chans = [X[:, :, feature_cols]]
    if ph_history:
        chans.append(y[:, :, None])
    doy = cube.dates.dayofyear.to_numpy()
    cal = np.stack([np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)], axis=1)
    chans.append(np.repeat(cal[:, None, :], N, axis=1))
    full = np.concatenate(chans, axis=2).astype(np.float32)           # (T, N, F_in)
    origins = np.arange(lookback - 1, T - horizon)
    idx = origins[:, None] - np.arange(lookback - 1, -1, -1)[None, :]  # (S, lookback)
    x = full[idx]                                                      # (S, lookback, N, F_in)
    target_day = origins + horizon
    split, is_val = split_of_target_day(target_day, cube.n_train, val_days)
    return {"x": x, "y": y[target_day].astype(np.float32), "target_day": target_day,
            "origin": origins, "split": split, "is_val": is_val}
