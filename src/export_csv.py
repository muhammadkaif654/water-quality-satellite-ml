"""Export data/raw/water_dataset.mat to a single CSV that opens in Excel.

One row per (station, day). Columns:
    split, day, date, station_index, station_id, station_group,
    the 11 input features (short names), ph_median (the target).

Uses only numpy/scipy and the standard library (no pandas).

Run from the project root:
    .venv\\Scripts\\python.exe -m src.export_csv
"""
from __future__ import annotations

import csv
import re
from datetime import date, timedelta

import numpy as np
from scipy.io import loadmat

from src.utils import ROOT, load_config, project_path

START_DATE = date(2016, 1, 28)  # first training day (data/README.md)

QUANTITIES = {
    "Specific conductance": "conductance",
    "Dissolved oxygen": "dissolved_oxygen",
    "Temperature": "temperature",
    "pH": "ph",
}
STATS = {"maximum": "max", "minimum": "min", "mean": "mean"}


def short_name(full: str) -> str:
    """'pH, water, ... (Maximum)' -> 'ph_max'."""
    base = next(v for k, v in QUANTITIES.items() if full.startswith(k))
    stat = re.search(r"\((\w+)\)\s*$", full).group(1).lower()
    return f"{base}_{STATS[stat]}"


def main() -> None:
    cfg = load_config()
    d = loadmat(ROOT / cfg["paths"]["dataset"])

    features = [short_name(str(f[0])) for f in d["features"].ravel()]
    station_ids = d["location_ids"].ravel()
    n_stations = len(station_ids)

    # location_group holds 1-based station indices for each of the 3 groups
    group_of = np.zeros(n_stations, dtype=int)
    for g, members in enumerate(d["location_group"].ravel(), start=1):
        group_of[members.ravel() - 1] = g

    header = ["split", "day", "date", "station_index", "station_id", "station_group",
              *features, "ph_median"]

    path = project_path("data/processed") / "water_quality.csv"
    n_rows = 0
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        day = 0
        for split, X, Y in [("train", d["X_tr"], d["Y_tr"]), ("test", d["X_te"], d["Y_te"])]:
            for t in range(X.shape[1]):
                day_date = (START_DATE + timedelta(days=day)).isoformat()
                x = X[0, t]
                for s in range(n_stations):
                    w.writerow([split, day + 1, day_date, s + 1, int(station_ids[s]),
                                int(group_of[s]), *(repr(float(v)) for v in x[s]),
                                repr(float(Y[s, t]))])
                    n_rows += 1
                day += 1

    print(f"Wrote {n_rows:,} rows x {len(header)} columns to {path}")


if __name__ == "__main__":
    main()
