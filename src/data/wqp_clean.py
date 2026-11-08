"""Clean raw WQP downloads into one table of near-surface samples.

Input : data/raw/wqp/stations.csv, data/raw/wqp/results.csv
Output: data/interim/insitu_samples.csv with one row per (site, date):
        sample_id, site_id, site_name, lat, lon, date, pH, DO, TSS, TDS
        (a target is empty when it was not measured on that visit)
        data/interim/cleaning_log.csv: how many records each step removed

Cleaning steps (each logged):
  1. water samples only, no quality-control activities (blanks, replicates, ...)
  2. numeric values only (drops "not detected" and text results)
  3. expected units only (pH: standard units; DO, TSS, TDS: mg/L), so DO % saturation is dropped
  4. near-surface only: depth <= max_depth_m (missing depth kept only if marked as surface)
  5. physically plausible values only (config `plausible_ranges`)
  6. excluded water bodies removed (Great Salt Lake: hypersaline)
  7. several values for the same site, date and target are combined by their median

Usage:
    python -m src.data.wqp_clean
"""
from __future__ import annotations

import pandas as pd

from src.utils import load_config, project_path

FT_TO_M = 0.3048
EXPECTED_UNITS = {
    "pH": {"std units", "none", "", "su", "ph units", "ph"},
    "DO": {"mg/l"},
    "TSS": {"mg/l"},
    "TDS": {"mg/l"},
}


DEPTH_COLUMNS = [  # checked in this order; first non-missing value wins
    "ResultDepthHeightMeasure",        # depth of each reading in a profile (data loggers)
    "ActivityDepthHeightMeasure",      # depth of a discrete sample
    "ActivityTopDepthHeightMeasure",   # top of an integrated (e.g. 0-2 m) sample
]


def _depth_m(df: pd.DataFrame) -> pd.Series:
    """Sample depth in metres, from the first depth column that has a value."""
    depth = pd.Series(float("nan"), index=df.index)
    for col in DEPTH_COLUMNS:
        if f"{col}/MeasureValue" not in df:
            continue
        val = pd.to_numeric(df[f"{col}/MeasureValue"], errors="coerce")
        unit = df[f"{col}/MeasureUnitCode"].astype(str).str.lower()
        val = val.where(~unit.isin(["ft", "feet"]), val * FT_TO_M)
        depth = depth.fillna(val)
    return depth


def main() -> None:
    full_cfg = load_config()
    cfg = full_cfg["wqp"]
    raw = project_path(full_cfg["paths"]["raw"]) / "wqp"
    interim = project_path(full_cfg["paths"]["interim"])
    log = []

    res = pd.read_csv(raw / "results.csv", low_memory=False)
    sta = pd.read_csv(raw / "stations.csv", low_memory=False)
    log.append(("raw results", len(res)))

    res["target"] = res["CharacteristicName"].map(cfg["characteristics"])
    res = res[res["target"].notna()]
    log.append(("target characteristics", len(res)))

    # 1. water samples, no QC
    res = res[res["ActivityMediaName"].astype(str).str.lower() == "water"]
    qc = res["ActivityTypeCode"].astype(str).str.contains("Quality Control|Blank|Spike", case=False)
    res = res[~qc]
    log.append(("water, non-QC activities", len(res)))

    # 2. numeric values; non-detects are set to a fraction of the detection limit
    #    (dropping them would remove the clearest lakes and bias TSS upwards)
    res["value"] = pd.to_numeric(res["ResultMeasureValue"], errors="coerce")
    limit = pd.to_numeric(res.get("DetectionQuantitationLimitMeasure/MeasureValue"), errors="coerce")
    limit_unit = res.get("DetectionQuantitationLimitMeasure/MeasureUnitCode", pd.Series("", index=res.index))
    nondetect = (res["value"].isna()
                 & res["ResultDetectionConditionText"].astype(str).str.contains("Not Detected|Below", case=False)
                 & limit.notna()
                 & (limit_unit.fillna("").astype(str).str.lower()
                    == res["ResultMeasure/MeasureUnitCode"].fillna("").astype(str).str.lower()))
    res.loc[nondetect, "value"] = limit[nondetect] * cfg["nondetect_fraction"]
    res["censored"] = nondetect
    res = res[res["value"].notna()]
    log.append((f"numeric values ({int(nondetect.sum())} non-detects set to "
                f"{cfg['nondetect_fraction']} x detection limit)", len(res)))

    # 3. expected units
    unit = res["ResultMeasure/MeasureUnitCode"].fillna("").astype(str).str.strip().str.lower()
    ok = pd.Series(False, index=res.index)
    for target, units in EXPECTED_UNITS.items():
        ok |= (res["target"] == target) & unit.isin(units)
    res = res[ok]
    log.append(("expected units", len(res)))

    # 4. near-surface
    res["depth_m"] = _depth_m(res)
    rel = res.get("ActivityRelativeDepthName", pd.Series("", index=res.index)).astype(str).str.lower()
    surface = (res["depth_m"] <= cfg["max_depth_m"]) | (res["depth_m"].isna() & rel.str.contains("surface"))
    res = res[surface]
    log.append((f"near-surface (<= {cfg['max_depth_m']} m)", len(res)))

    # 5. plausible ranges
    ok = pd.Series(True, index=res.index)
    for target, (lo, hi) in cfg["plausible_ranges"].items():
        m = res["target"] == target
        ok &= ~m | res["value"].between(lo, hi)
    res = res[ok]
    log.append(("plausible values", len(res)))

    # 6. join stations, drop excluded water bodies
    sta = sta.rename(columns={"MonitoringLocationIdentifier": "site_id",
                              "MonitoringLocationName": "site_name",
                              "LatitudeMeasure": "lat", "LongitudeMeasure": "lon"})
    sta = sta[["site_id", "site_name", "lat", "lon"]].drop_duplicates("site_id")
    res = res.rename(columns={"MonitoringLocationIdentifier": "site_id"}).merge(sta, on="site_id", how="inner")
    name = res["site_name"].astype(str).str.upper()
    excluded = pd.Series(False, index=res.index)
    for pat in cfg["exclude_name_patterns"]:
        excluded |= name.str.contains(pat, regex=False)
    res = res[~excluded & res["lat"].notna() & res["lon"].notna()]
    log.append(("after excluded water bodies / missing coordinates", len(res)))

    # 7. one value per site, date and target
    res["date"] = pd.to_datetime(res["ActivityStartDate"]).dt.date
    keys = ["site_id", "site_name", "lat", "lon", "date", "target"]
    wide = res.groupby(keys)["value"].median().unstack("target")
    # flag: True when every value behind the sample was a non-detect
    cens = res.groupby(keys)["censored"].all().unstack("target")
    cens.columns = [f"{c}_censored" for c in cens.columns]
    wide = wide.join(cens).reset_index()
    for t in cfg["characteristics"].values():
        if t not in wide:
            wide[t] = pd.NA
    wide = wide.sort_values(["site_id", "date"]).reset_index(drop=True)
    wide.insert(0, "sample_id", range(len(wide)))
    log.append(("site-date samples (final rows)", len(wide)))

    wide.to_csv(interim / "insitu_samples.csv", index=False)
    pd.DataFrame(log, columns=["step", "records_remaining"]).to_csv(interim / "cleaning_log.csv", index=False)
    for step, n in log:
        print(f"{n:>8}  {step}")
    targets = list(cfg["characteristics"].values())
    print("\nSamples with each target:\n" + wide[targets].notna().sum().to_string())
    print(f"Sites: {wide['site_id'].nunique()}")


if __name__ == "__main__":
    main()
