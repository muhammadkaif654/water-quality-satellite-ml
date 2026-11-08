"""Match in-situ samples to Sentinel-2 L2A surface reflectance.

For every sample (site, date) in data/interim/insitu_samples.csv this script:
  1. finds Sentinel-2 L2A scenes over the site within +-max_days_offset days
     (Earth Search STAC catalogue, AWS open data, no login needed);
  2. tries scenes from closest in time to furthest, and accepts the first one where
     at least `min_water_pixels` of the 3x3 Scene Classification (SCL) pixels
     around the point are classed as water (SCL = 6), so clouds, shadows,
     land and mixed shoreline pixels are rejected;
  3. reads a 3x3 window of every band, converts digital numbers to reflectance
     with the scale/offset given in the asset metadata, and stores the median.

Output: data/processed/matchups.csv (one row per matched sample).
Re-running resumes: samples already attempted are skipped (see the cache file).

Usage:
    python -m src.data.s2_match
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import timedelta

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from pystac_client import Client
from rasterio.windows import Window

from src.utils import load_config, project_path

# Faster, anonymous reads of cloud-optimised GeoTIFFs over HTTP.
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif")
os.environ.setdefault("AWS_NO_SIGN_REQUEST", "YES")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "4")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "2")
os.environ.setdefault("GDAL_HTTP_MULTIPLEX", "YES")
os.environ.setdefault("GDAL_HTTP_VERSION", "2")
os.environ.setdefault("VSI_CACHE", "TRUE")

SCL_WATER = 6


def _epsg(item) -> int:
    code = item.properties.get("proj:epsg") or item.properties.get("proj:code")
    return int(str(code).split(":")[-1])


def _read_window(href: str, lon: float, lat: float, epsg: int, size: int) -> np.ndarray | None:
    """Return a size x size pixel window centred on (lon, lat), or None if off-image."""
    x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)
    with rasterio.open(href) as src:
        row, col = src.index(x, y)
        half = size // 2
        if row - half < 0 or col - half < 0 or row + half >= src.height or col + half >= src.width:
            return None
        return src.read(1, window=Window(col - half, row - half, size, size))


def _dedupe_items(items: list) -> list:
    """Earth Search can hold several processings of the same scene; keep the newest."""
    best = {}
    for it in items:
        key = (it.properties.get("platform"), it.properties.get("s2:mgrs_tile")
               or it.id.split("_")[1], it.datetime.date())
        if key not in best or it.properties.get("updated", "") > best[key].properties.get("updated", ""):
            best[key] = it
    return list(best.values())


def _site_items(client, cfg, lon, lat, start, end) -> list:
    search = client.search(
        collections=[cfg["collection"]],
        intersects={"type": "Point", "coordinates": [lon, lat]},
        datetime=f"{start:%Y-%m-%d}/{end:%Y-%m-%d}",
        query={"eo:cloud_cover": {"lt": cfg["max_scene_cloud"]}},
    )
    return _dedupe_items(list(search.items()))


def _match_sample(sample: pd.Series, items: list, cfg: dict) -> dict:
    lon, lat, date = sample["lon"], sample["lat"], sample["date"]
    max_off = cfg["max_days_offset"]
    candidates = [it for it in items if abs((it.datetime.date() - date).days) <= max_off]
    candidates.sort(key=lambda it: (abs((it.datetime.date() - date).days),
                                    it.properties.get("eo:cloud_cover", 100)))
    out = {"sample_id": sample["sample_id"], "matched": False, "n_candidates": len(candidates)}
    for it in candidates:
        try:
            epsg = _epsg(it)
            scl = _read_window(it.assets["scl"].href, lon, lat, epsg, cfg["window"])
            if scl is None:
                continue
            n_water = int((scl == SCL_WATER).sum())
            if n_water < cfg["min_water_pixels"]:
                continue
            row = {"sample_id": sample["sample_id"], "matched": True,
                   "n_candidates": len(candidates), "scene_id": it.id,
                   "scene_datetime": it.datetime.isoformat(),
                   "days_offset": (it.datetime.date() - date).days,
                   "scene_cloud": it.properties.get("eo:cloud_cover"),
                   "n_water_pixels": n_water}
            # Earth Search has already removed the +1000 BOA offset from the pixel values
            # when `earthsearch:boa_offset_applied` is true (checked against Planetary
            # Computer: values differ by exactly 1000), so the metadata offset must not
            # be applied a second time.
            offset_done = bool(it.properties.get("earthsearch:boa_offset_applied", False))

            def read_band(asset):
                a = it.assets[asset]
                meta = (a.extra_fields.get("raster:bands") or [{}])[0]
                win = _read_window(a.href, lon, lat, epsg, cfg["window"]).astype(float)
                win[win == meta.get("nodata", 0)] = np.nan
                offset = 0.0 if offset_done else meta.get("offset", 0.0)
                return float(np.nanmedian(win * meta.get("scale", 1e-4) + offset))

            with ThreadPoolExecutor(max_workers=len(cfg["bands"])) as pool:
                values = pool.map(read_band, cfg["bands"].keys())
            row.update(dict(zip(cfg["bands"].values(), values)))
            return row
        except Exception as e:  # network hiccup or broken asset: try the next scene
            out["last_error"] = repr(e)[:200]
    return out


def main() -> None:
    full_cfg = load_config()
    cfg = full_cfg["sentinel2"]
    interim = project_path(full_cfg["paths"]["interim"])
    processed = project_path(full_cfg["paths"]["processed"])

    samples = pd.read_csv(interim / "insitu_samples.csv", parse_dates=["date"])
    samples["date"] = samples["date"].dt.date

    cache_file = interim / "s2_match_cache.jsonl"
    done = set()
    if cache_file.exists():
        with open(cache_file, encoding="utf-8") as f:
            done = {json.loads(line)["sample_id"] for line in f if line.strip()}
    todo = samples[~samples["sample_id"].isin(done)]
    print(f"{len(samples)} samples, {len(done)} already attempted, {len(todo)} to go")

    client = Client.open(cfg["stac_url"])
    pad = timedelta(days=cfg["max_days_offset"])
    sites = todo.groupby("site_id")

    def work_site(site_id, group):
        lon, lat = group["lon"].iloc[0], group["lat"].iloc[0]
        items = _site_items(client, cfg, lon, lat, min(group["date"]) - pad, max(group["date"]) + pad)
        return [_match_sample(s, items, cfg) for _, s in group.iterrows()]

    n_sites, n_matched = 0, 0
    with ThreadPoolExecutor(max_workers=12) as pool, open(cache_file, "a", encoding="utf-8") as cache:
        futures = {pool.submit(work_site, sid, g): sid for sid, g in sites}
        for fut in as_completed(futures):
            n_sites += 1
            try:
                rows = fut.result()
            except Exception as e:
                print(f"  site {futures[fut]} failed: {e!r}"[:200])
                continue
            for r in rows:
                cache.write(json.dumps(r) + "\n")
                n_matched += r["matched"]
            cache.flush()
            if n_sites % 10 == 0 or n_sites == len(futures):
                print(f"  sites {n_sites}/{len(futures)} done, {n_matched} new matchups", flush=True)

    with open(cache_file, encoding="utf-8") as f:
        results = pd.DataFrame([json.loads(line) for line in f if line.strip()])
    matched = results[results["matched"]].drop(columns=["matched", "last_error"], errors="ignore")
    out = samples.merge(matched, on="sample_id", how="inner")
    out.to_csv(processed / "matchups.csv", index=False)
    print(f"Saved {len(out)} matchups to {processed / 'matchups.csv'}")


if __name__ == "__main__":
    main()
