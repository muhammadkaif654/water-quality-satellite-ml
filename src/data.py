"""Load and prepare the Water Quality Prediction dataset (UCI 733).

Follows Chen et al. (2026), Section 2.1:
- keep the dataset's own time-based split (423 training days, 282 test days);
- flatten the (day, station, feature) cubes into one row per station-day;
- z-score features and target with statistics from the training set only (Eq. 1).

Usage:
    from src.data import load_dataset, Standardizer
    ds = load_dataset()
    scaler = Standardizer().fit(ds.X_train, ds.y_train)
    X_tr, y_tr = scaler.transform(ds.X_train, ds.y_train)
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd
import scipy.io as sio

from src.utils import ROOT, load_config

# The dataset README states: training data start on 2016-01-28 and the
# test data end on 2018-01-01; the 705 days are contiguous.
FIRST_DAY = date(2016, 1, 28)

# Short names for the 11 features, in the file's order.
# Paper numbering (F1..F11) follows the same order, e.g. F6 = DO max, F5 = conductance mean.
SHORT_NAMES = [
    "cond_max", "pH_max", "pH_min", "cond_min", "cond_mean",
    "DO_max", "DO_mean", "DO_min", "temp_mean", "temp_min", "temp_max",
]


@dataclass
class Dataset:
    """Station-day rows for the training and test periods."""

    train: pd.DataFrame          # columns: day, date, station, station_id, group, <11 features>, pH
    test: pd.DataFrame
    feature_names: list[str]     # short names (SHORT_NAMES)
    feature_labels: list[str]    # full USGS names from the file
    station_ids: np.ndarray      # 37 USGS station IDs; station k (1-based) = station_ids[k-1]
    target: str = "pH"

    @property
    def X_train(self) -> np.ndarray:
        return self.train[self.feature_names].to_numpy()

    @property
    def y_train(self) -> np.ndarray:
        return self.train[self.target].to_numpy()

    @property
    def X_test(self) -> np.ndarray:
        return self.test[self.feature_names].to_numpy()

    @property
    def y_test(self) -> np.ndarray:
        return self.test[self.target].to_numpy()


def _cube(cells: np.ndarray) -> np.ndarray:
    """MATLAB cell array of (stations x features) matrices -> (days, stations, features)."""
    return np.stack([np.asarray(c, dtype=float) for c in cells.ravel()])


def _to_frame(X: np.ndarray, Y: np.ndarray, day_offset: int, station_ids: np.ndarray,
              groups: np.ndarray) -> pd.DataFrame:
    """Flatten to one row per (day, station). Y is (stations, days) as stored in the file."""
    n_days, n_st, _ = X.shape
    days = np.repeat(np.arange(n_days), n_st) + day_offset
    stations = np.tile(np.arange(1, n_st + 1), n_days)
    df = pd.DataFrame(X.reshape(n_days * n_st, -1), columns=SHORT_NAMES)
    df.insert(0, "day", days)
    df.insert(1, "date", pd.to_datetime([FIRST_DAY + timedelta(days=int(d)) for d in days]))
    df.insert(2, "station", stations)
    df.insert(3, "station_id", station_ids[stations - 1])
    df.insert(4, "group", groups[stations - 1])
    df["pH"] = Y.T.reshape(-1)  # (days, stations) -> same order as X rows
    return df


def load_dataset(path: str | None = None) -> Dataset:
    """Read water_dataset.mat and return training/test rows with the paper's split."""
    cfg = load_config()
    mat = sio.loadmat(ROOT / (path or cfg["paths"]["dataset"]))

    X_tr, X_te = _cube(mat["X_tr"]), _cube(mat["X_te"])
    Y_tr, Y_te = np.asarray(mat["Y_tr"], float), np.asarray(mat["Y_te"], float)
    station_ids = mat["location_ids"].ravel().astype(np.int64)
    labels = [str(f.ravel()[0]) for f in mat["features"].ravel()]

    # location_group: 3 cells of 1-based station indices (connected water systems)
    groups = np.zeros(len(station_ids), dtype=int)
    for g, members in enumerate(mat["location_group"].ravel(), start=1):
        groups[np.asarray(members).ravel().astype(int) - 1] = g

    d = cfg["data"]
    assert X_tr.shape == (d["train_days"], d["n_stations"], d["n_features"]), X_tr.shape
    assert X_te.shape == (d["test_days"], d["n_stations"], d["n_features"]), X_te.shape
    assert Y_tr.shape == (d["n_stations"], d["train_days"]), Y_tr.shape

    train = _to_frame(X_tr, Y_tr, 0, station_ids, groups)
    test = _to_frame(X_te, Y_te, d["train_days"], station_ids, groups)
    return Dataset(train, test, list(SHORT_NAMES), labels, station_ids)


class Standardizer:
    """Z-score scaling fitted on training data only (paper Eq. 1).

    Features and (optionally) the target are scaled with the training mean and SD.
    `inverse_target` maps predictions back to the dataset's pH scale, where all
    metrics are reported, as in the paper.
    """

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "Standardizer":
        self.x_mean_, self.x_std_ = X.mean(axis=0), X.std(axis=0)
        if y is not None:
            self.y_mean_, self.y_std_ = float(y.mean()), float(y.std())
        return self

    def transform(self, X: np.ndarray, y: np.ndarray | None = None):
        Xs = (X - self.x_mean_) / self.x_std_
        if y is None:
            return Xs
        return Xs, (y - self.y_mean_) / self.y_std_

    def inverse_target(self, y_scaled: np.ndarray) -> np.ndarray:
        return np.asarray(y_scaled) * self.y_std_ + self.y_mean_
