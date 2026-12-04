"""Download daily mean discharge (USGS parameter 00060, statistic 00003) for the 37 stations, 2010-2026.

Discharge is the main physical driver of short-term pH changes (rain dilutes the water and lowers pH), and the
UCI benchmark does not include it. 32 of the 37 stations report it; the tidal Savannah sites mostly do not.

Run:  python -m src.phase2.discharge        (resumable)
Out:  data/external/usgs/discharge/<site>.csv   date, discharge_cfs, approval
      data/external/usgs/discharge_daily.csv.gz (wide: date x site, cubic feet per second)
"""
from __future__ import annotations

import time

import pandas as pd

from src.phase2.usgs import API, OUT, all_features

DIR = OUT / "discharge"
START, END = "2010-01-01", "2026-11-24"


def download(site: str) -> pd.DataFrame:
    feats = all_features(f"{API}/daily/items", {"monitoring_location_id": f"USGS-{site}", "parameter_code": "00060",
                                                "statistic_id": "00003", "time": f"{START}/{END}",
                                                "f": "json", "limit": 10000})
    df = pd.DataFrame([{"date": f["properties"]["time"], "discharge_cfs": f["properties"]["value"],
                        "approval": f["properties"].get("approval_status")} for f in feats],
                      columns=["date", "discharge_cfs", "approval"])
    df["discharge_cfs"] = pd.to_numeric(df["discharge_cfs"], errors="coerce")
    return df.sort_values("date")


def main():
    DIR.mkdir(parents=True, exist_ok=True)
    sites = pd.read_csv(OUT / "sites.csv", dtype={"site": str}).site.tolist()
    for i, s in enumerate(sites, 1):
        f = DIR / f"{s}.csv"
        if f.exists():
            continue
        t0 = time.time()
        df = download(s)
        df.to_csv(f, index=False)
        span = f"{df.date.min()} .. {df.date.max()}" if len(df) else "no data"
        print(f"[{i:2d}/37] {s:>10s} {len(df):5d} days  {span}  ({time.time() - t0:.0f}s)", flush=True)
        time.sleep(0.3)
    wide = pd.DataFrame(index=pd.date_range(START, END, freq="D"))
    for s in sites:
        d = pd.read_csv(DIR / f"{s}.csv")
        if len(d):
            wide[s] = pd.Series(d.discharge_cfs.values, index=pd.to_datetime(d.date))
        else:
            wide[s] = float("nan")
    wide.index.name = "date"
    wide.to_csv(OUT / "discharge_daily.csv.gz")
    print("stations with any discharge:", int(wide.notna().any().sum()), "of", len(sites))


if __name__ == "__main__":
    main()
