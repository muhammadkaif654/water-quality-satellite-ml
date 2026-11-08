# Data

The base paper's in-situ data (Loktak Lake, India) is proprietary and not publicly available. The authors' Zenodo record ([10.5281/zenodo.13972855](https://doi.org/10.5281/zenodo.13972855)) contains only a 15-row table of target values with no coordinates, dates or band values. We therefore use a **documented public alternative** that keeps the paper's four targets and its Sentinel-2 sensor.

## Sources

| Data | Source | Access | Licence |
|---|---|---|---|
| In-situ pH, DO, TSS, TDS | [US Water Quality Portal (WQP)](https://www.waterqualitydata.us/): Utah (`statecode US:49`), site type *Lake, Reservoir, Impoundment*, 2017–2025 | Public web service, no login | US public data |
| Sentinel-2 L2A surface reflectance | [Earth Search STAC](https://earth-search.aws.element84.com/v1) (`sentinel-2-l2a`, Sentinel-2 on AWS open data) | Public, no login | Copernicus open licence |

Contains modified Copernicus Sentinel data (2017–2025).

## Differences from the base paper

| | Base paper | This project |
|---|---|---|
| Location | Loktak Lake, India (one lake) | Lakes and reservoirs across Utah, USA (many water bodies) |
| In-situ samples | 38 sites, 4 survey dates (2022–2023) | Public monitoring records 2017–2025 (count after cleaning: see `data/interim/cleaning_log.csv`) |
| Sentinel-2 processing | ATCOR atmospheric correction (ERDAS) | ESA Sen2Cor L2A surface reflectance |
| Open-water mask | NDWI | Sentinel-2 Scene Classification (SCL = water) on a 3×3 window |
| ResourceSat-2 LISS-IV | Purchased from ISRO | Not available; approximated by the LISS-IV band set (green, red, NIR = Sentinel-2 B3, B4, B8) |

## Preparation pipeline

Run from the repository root with the project's virtual environment active:

```bash
python -m src.data.wqp_download   # 1. download stations + results from WQP   -> data/raw/wqp/
python -m src.data.wqp_clean      # 2. clean into one table of samples          -> data/interim/insitu_samples.csv
python -m src.data.s2_match       # 3. match samples to Sentinel-2 reflectance  -> data/processed/matchups.csv
```

All settings (state, dates, depth limit, matching window, cloud limit, plausible value ranges) are in [`configs/config.yaml`](../configs/config.yaml).

### Step 2: cleaning rules
1. Water samples only; quality-control activities (blanks, spikes, QC replicates) removed.
2. Numeric results only. **Non-detects** ("Not Detected", below the reporting limit) are set to **0.5 × the detection limit** and flagged in a `<target>_censored` column. About half of the TSS results are non-detects (limit 4 mg/L), so dropping them would remove the clearest lakes and bias TSS upwards.
3. Expected units only: pH in standard units; DO, TSS and TDS in mg/L (so DO % saturation is dropped).
4. Near-surface only: depth ≤ 1 m, taken from the reading depth (profile loggers), else the sample depth, else the top of an integrated sample (e.g. 0–2 m). Records with no depth at all are dropped (almost all of them are QC blanks).
5. Physically plausible values only (ranges in the config).
6. Great Salt Lake excluded: it is hypersaline, with TDS far outside normal lakes.
7. Several values for the same site, date and parameter are combined by their median.

### Step 3: satellite matching rules
- Scenes within **±3 days** of the sample date with scene cloud cover < 60 %.
- The closest scene in time is tried first. It is accepted only if **≥ 6 of the 9** Scene Classification pixels (3×3 window at 20 m) around the point are water, which rejects cloud, shadow, land and mixed shoreline pixels.
- Band values are the **median of a 3×3 pixel window**, converted to surface reflectance as value × 0.0001. Earth Search has already removed the +1000 offset that ESA adds from processing baseline 04.00 onwards (`earthsearch:boa_offset_applied = true`; verified against Planetary Computer, where values are exactly 1000 higher), so the −0.1 offset in the asset metadata is not applied again.
- Bands extracted: B1, B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12 (the paper uses B2, B3, B4, B8; the rest are kept for Phase 2).

## Folder layout

```
data/
├── raw/wqp/          stations.csv, results.csv            (not committed, ~60 MB)
├── interim/          insitu_samples.csv, cleaning_log.csv (committed)
└── processed/        matchups.csv                          (committed: the final dataset)
```

`matchups.csv` has 1,867 samples from 265 sites (2017-01-30 to 2025-12-10); 1,527 have all four targets. The raw download is not committed. Re-create it, and everything else, with the three commands above. Step 3 takes about 2 hours.
