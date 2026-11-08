"""Download in-situ water quality data from the US Water Quality Portal (WQP).

Each parameter (pH, DO, TSS, TDS) is downloaded separately and streamed to disk,
which is more robust than one large request (the WQP server drops very long
connections). The parts are then combined into:

  data/raw/wqp/stations.csv  - monitoring locations (id, name, latitude, longitude, ...)
  data/raw/wqp/results.csv   - measured values for all four parameters

Already-downloaded parts are reused, so the script can simply be re-run after a failure.

Usage:
    python -m src.data.wqp_download
"""
from __future__ import annotations

import re
import time
from datetime import datetime

import pandas as pd
import requests

from src.utils import load_config, project_path

HEADERS = {"User-Agent": "water-quality-satellite-ml (student research project)"}


def _wqp_date(iso: str) -> str:
    """WQP expects dates as MM-DD-YYYY."""
    return datetime.strptime(iso, "%Y-%m-%d").strftime("%m-%d-%Y")


def _download(endpoint: str, params: dict, out_file, retries: int = 4) -> None:
    if out_file.exists() and out_file.stat().st_size > 0:
        print(f"  reusing {out_file.name}")
        return
    tmp = out_file.with_suffix(".part")
    for attempt in range(1, retries + 1):
        try:
            print(f"  {out_file.name}: attempt {attempt} ...", flush=True)
            with requests.get(endpoint, params=params, headers=HEADERS, stream=True,
                              timeout=(30, 600)) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
            tmp.replace(out_file)
            print(f"  saved {out_file.name} ({out_file.stat().st_size / 1e6:.1f} MB)", flush=True)
            return
        except requests.RequestException as e:
            print(f"  failed: {e}", flush=True)
            time.sleep(15 * attempt)
    raise RuntimeError(f"Could not download {out_file.name}")


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def main() -> None:
    full_cfg = load_config()
    cfg = full_cfg["wqp"]
    out_dir = project_path(full_cfg["paths"]["raw"]) / "wqp"
    parts_dir = out_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    base = {
        "statecode": cfg["statecode"],
        "siteType": cfg["site_type"],
        "startDateLo": _wqp_date(cfg["start_date"]),
        "startDateHi": _wqp_date(cfg["end_date"]),
        "mimeType": "csv",
    }

    station_parts, result_parts = [], []
    for characteristic in cfg["characteristics"]:
        print(f"{characteristic}:")
        params = {**base, "characteristicName": characteristic}
        st = parts_dir / f"stations_{_slug(characteristic)}.csv"
        rs = parts_dir / f"results_{_slug(characteristic)}.csv"
        _download(f"{cfg['base_url']}/Station/search", params, st)
        _download(f"{cfg['base_url']}/Result/search", params, rs)
        station_parts.append(st)
        result_parts.append(rs)

    stations = pd.concat([pd.read_csv(p, low_memory=False) for p in station_parts])
    stations = stations.drop_duplicates("MonitoringLocationIdentifier")
    results = pd.concat([pd.read_csv(p, low_memory=False) for p in result_parts])
    stations.to_csv(out_dir / "stations.csv", index=False)
    results.to_csv(out_dir / "results.csv", index=False)
    print(f"\n{len(stations)} stations, {len(results)} results -> {out_dir}")


if __name__ == "__main__":
    main()
