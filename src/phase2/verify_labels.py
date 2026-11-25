"""Verify UCI 733 against the original USGS daily records: column meanings, target and station order.

For every file column and the target, and for every station, the dataset series is correlated with every
USGS daily series (pH, specific conductance, dissolved oxygen, temperature x max/min/mean/median) on the same
day and one day earlier/later. Two station orders are compared: the file's location_ids (numeric order) and
the USGS site numbers in text order.

Needs data/external/usgs/daily_long.csv.gz (python -m src.phase2.usgs).
Run:  python -m src.phase2.verify_labels
Out:  results/phase2/tables/verify_columns.csv          best-matching USGS series per column (median r over stations)
      results/phase2/tables/verify_station_order.csv    per station: r of temperature/DO/conductance/pH, both orders
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.phase2.data import FILE_NAMES, load_cube, usgs_site_number
from src.utils import ROOT

OUT = ROOT / "results" / "phase2" / "tables"


def corr(a: np.ndarray, b: np.ndarray) -> float:
    ok = ~np.isnan(b)
    if ok.sum() < 100 or b[ok].std() == 0 or a[ok].std() == 0:
        return np.nan
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def main():
    d = pd.read_csv(ROOT / "data" / "external" / "usgs" / "daily_long.csv.gz",
                    dtype={"site": str, "qualifier": str}, parse_dates=["date"])
    cube = load_cube(str(ROOT / "data" / "raw" / "water_dataset.mat"))                        # verified order
    file_cube = load_cube(str(ROOT / "data" / "raw" / "water_dataset.mat"), station_order="file")
    sites = {"verified (text order)": [usgs_site_number(i) for i in cube.station_ids],
             "file location_ids": [usgs_site_number(i) for i in file_cube.station_ids]}
    series = {(p, s): g.pivot_table(index="date", columns="site", values="value")
              for (p, s), g in d.groupby(["parameter", "statistic"])}

    # 1) what is each column? (verified station order)
    cols = [(f"col{j}", FILE_NAMES[j], cube.X[:, :, j]) for j in range(11)] + [("target", "pH (median)", cube.y)]
    rows = []
    for cid, label, v in cols:
        res = []
        for key, P in series.items():
            for off in (-1, 0, 1):
                U = P.reindex(index=cube.dates + pd.Timedelta(days=off), columns=sites["verified (text order)"]).to_numpy()
                rs = [corr(v[:, k], U[:, k]) for k in range(cube.N)]
                res.append((np.nanmedian(rs), np.nanmin(rs), key, off))
        res.sort(key=lambda r: -r[0])
        (r1, rmin, k1, o1), (r2, _, k2, o2) = res[0], res[1]
        rows.append({"column": cid, "file_label": label, "usgs_match": f"{k1[0]} {k1[1]}", "day_offset": o1,
                     "median_r": r1, "min_r": rmin, "second_best": f"{k2[0]} {k2[1]} ({o2:+d})", "second_r": r2})
    colt = pd.DataFrame(rows)
    colt.to_csv(OUT / "verify_columns.csv", index=False, float_format="%.4f")
    print(colt[["column", "file_label", "usgs_match", "day_offset", "median_r", "min_r"]].round(3).to_string(index=False))

    # 2) which station is each data row? compare the two orders on four variables
    checks = [("temperature mean", ("temperature", "mean"), cube.X[:, :, 8]),
              ("dissolved oxygen mean", ("dissolved_oxygen", "mean"), cube.X[:, :, 6]),
              ("conductance max", ("specific_conductance", "max"), cube.X[:, :, 0]),
              ("pH max (target)", ("pH", "max"), cube.y)]
    rows = []
    for k in range(cube.N):
        r = {"row": k + 1, "site_verified": sites["verified (text order)"][k], "site_file": sites["file location_ids"][k]}
        for name, key, v in checks:
            for order, sl in sites.items():
                U = series[key].reindex(index=cube.dates, columns=sl).to_numpy()
                r[f"{name} | {order}"] = corr(v[:, k], U[:, k])
        rows.append(r)
    st = pd.DataFrame(rows)
    st.to_csv(OUT / "verify_station_order.csv", index=False, float_format="%.4f")
    print(f"\nrows whose station differs between the two orders: {(st['site_verified'] != st['site_file']).sum()} of {cube.N}")
    for name, _, _ in checks:
        a, b = st[f"{name} | file location_ids"], st[f"{name} | verified (text order)"]
        print(f"{name:22s} median r  file order {a.median():.3f} (min {a.min():.3f})   "
              f"text order {b.median():.3f} (min {b.min():.3f})")


if __name__ == "__main__":
    main()
