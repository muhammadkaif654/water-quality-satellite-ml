"""Download the 37 UCI 733 stations from the USGS Water Data API (public, no key needed).

1. Station metadata (coordinates, name, drainage area, hydrologic unit) from
   https://api.waterdata.usgs.gov/ogcapi/v0/collections/monitoring-locations
2. Daily values for pH (00400), specific conductance (00095), dissolved oxygen (00300)
   and water temperature (00010), every daily statistic (max 00001, min 00002,
   mean 00003, median 00008), for the whole record, from
   https://api.waterdata.usgs.gov/ogcapi/v0/collections/daily

Run:  python -m src.phase2.usgs            (resumable: finished station/parameter pairs are skipped)
Out:  data/external/usgs/sites.csv
      data/external/usgs/daily/<site>_<parameter>.csv   (one file per station and parameter)
      data/external/usgs/daily_long.csv.gz               (all of them combined)
      data/external/usgs/README.md                       (source, date, licence)
USGS data are in the U.S. public domain.
"""
from __future__ import annotations

import time
from datetime import date

import pandas as pd
import requests

from src.phase2.data import load_cube, usgs_site_number
from src.utils import ROOT

API = "https://api.waterdata.usgs.gov/ogcapi/v0/collections"
HEADERS = {"User-Agent": "water-quality-research-script (python-requests)"}
PARAMETERS = {"00400": "pH", "00095": "specific_conductance", "00300": "dissolved_oxygen",
              "00010": "temperature"}
STATISTICS = {"00001": "max", "00002": "min", "00003": "mean", "00008": "median"}
OUT = ROOT / "data" / "external" / "usgs"


def get(url: str, params: dict | None = None, tries: int = 6) -> dict:
    for k in range(tries):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=120)
        except requests.exceptions.RequestException as e:      # timeouts, dropped connections
            print(f"    {type(e).__name__}, retrying in {30 * (k + 1)}s")
            time.sleep(30 * (k + 1))
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503, 504):
            wait = int(r.headers.get("Retry-After", 0)) or 10 * 2 ** k
            print(f"    HTTP {r.status_code}, waiting {wait}s")
            time.sleep(wait)
            continue
        r.raise_for_status()
    raise RuntimeError(f"giving up on {url}")


def all_features(url: str, params: dict) -> list[dict]:
    """Follow the 'next' links of an OGC API items response."""
    feats, data = [], get(url, params)
    while True:
        feats += data.get("features", [])
        nxt = [l["href"] for l in data.get("links", []) if l.get("rel") == "next"]
        if not nxt:
            return feats
        time.sleep(0.3)
        data = get(nxt[0])


def download_sites(sites: list[str]) -> pd.DataFrame:
    rows = []
    for s in sites:
        f = get(f"{API}/monitoring-locations/items", {"id": f"USGS-{s}", "f": "json"})["features"][0]
        p = f["properties"]
        lon, lat = f["geometry"]["coordinates"][:2]
        rows.append({"site": s, "name": p["monitoring_location_name"], "lat": lat, "lon": lon,
                     "huc": p.get("hydrologic_unit_code"), "drainage_area_sqmi": p.get("drainage_area"),
                     "altitude_ft": p.get("altitude"), "county": p.get("county_name"),
                     "site_type": p.get("site_type")})
        time.sleep(0.3)
    return pd.DataFrame(rows)


def download_daily(site: str, pcode: str) -> pd.DataFrame:
    feats = all_features(f"{API}/daily/items", {"monitoring_location_id": f"USGS-{site}",
                                                "parameter_code": pcode, "f": "json", "limit": 10000})
    rows = [{"site": site, "parameter": PARAMETERS[pcode],
             "statistic": STATISTICS.get(f["properties"]["statistic_id"], f["properties"]["statistic_id"]),
             "date": f["properties"]["time"], "value": f["properties"]["value"],
             "unit": f["properties"].get("unit_of_measure"),
             "approval": f["properties"].get("approval_status"),
             "qualifier": f["properties"].get("qualifier")} for f in feats]
    df = pd.DataFrame(rows, columns=["site", "parameter", "statistic", "date", "value", "unit", "approval",
                                     "qualifier"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.sort_values(["statistic", "date"])


def main():
    cube = load_cube(str(ROOT / "data" / "raw" / "water_dataset.mat"))
    sites = [usgs_site_number(i) for i in cube.station_ids]
    (OUT / "daily").mkdir(parents=True, exist_ok=True)

    if not (OUT / "sites.csv").exists():
        meta = download_sites(sites)
        meta.insert(0, "station_index", range(1, len(sites) + 1))
        meta.insert(1, "station_id", cube.station_ids)
        meta.insert(2, "group", cube.groups)
        meta.to_csv(OUT / "sites.csv", index=False)
        print(f"sites.csv: {len(meta)} stations")

    for i, s in enumerate(sites, 1):
        for pcode, pname in PARAMETERS.items():
            f = OUT / "daily" / f"{s}_{pname}.csv"
            if f.exists():
                continue
            t0 = time.time()
            df = download_daily(s, pcode)
            df.to_csv(f, index=False)
            span = f"{df['date'].min()} .. {df['date'].max()}" if len(df) else "no data"
            print(f"[{i:2d}/37] {s} {pname:21s} {len(df):6d} rows  {span}  ({time.time() - t0:.0f}s)")
            time.sleep(0.3)

    long = pd.concat([pd.read_csv(f, dtype={"site": str}) for f in sorted((OUT / "daily").glob("*.csv"))])
    long.to_csv(OUT / "daily_long.csv.gz", index=False)
    (OUT / "README.md").write_text(
        "# USGS daily data for the 37 UCI 733 stations\n\n"
        f"Downloaded on {date.today().isoformat()} with `python -m src.phase2.usgs` from the USGS Water Data API "
        "(https://api.waterdata.usgs.gov/ogcapi/v0/), collections `monitoring-locations` and `daily`.\n"
        "Parameters: pH 00400, specific conductance 00095, dissolved oxygen 00300, water temperature 00010; "
        "daily statistics max, min, mean, median. Values are in original units (pH units, uS/cm at 25 C, mg/L, deg C). "
        "Recent values may be provisional (`approval` column).\n\n"
        "USGS data are in the U.S. public domain. Cite: U.S. Geological Survey, National Water Information System "
        "(USGS Water Data for the Nation).\n", encoding="utf-8")
    print(f"daily_long.csv.gz: {len(long)} rows")


if __name__ == "__main__":
    main()
