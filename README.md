# Water Quality Prediction from Multispectral Satellite Imagery

Machine Learning semester project, BS Artificial Intelligence, FAST-NUCES Islamabad.

We predict four water quality parameters, **pH, Dissolved Oxygen (DO), Total Suspended Solids (TSS) and Total Dissolved Solids (TDS)**, from multispectral satellite band reflectance using **Support Vector Regression (SVR), Random Forest (RF) and Multiple Linear Regression (MLR)**. The project reproduces a published study (Phase 1) and then extends it with a research contribution written up as an IEEE-style conference paper (Phase 2).

## Team

| Name | Roll No. | Email |
|---|---|---|
| Humna Wasim Janjua | 24I-0048 | i240048@isb.nu.edu.pk |
| Muhammad Kaif | 24I-0071 | i240071@isb.nu.edu.pk |

## Base paper

V. Anand, B. Oinam and S. Wieprecht, "Machine learning approach for water quality predictions based on multispectral satellite imageries," *Ecological Informatics*, vol. 84, art. 102868, 2024. DOI: [10.1016/j.ecoinf.2024.102868](https://doi.org/10.1016/j.ecoinf.2024.102868)

In short, the paper:
- uses Sentinel-2 (bands B2, B3, B4, B8) and ResourceSat-2 LISS-IV (bands B2, B3, B4) imagery over Loktak Lake, India, with 38 in-situ sampling sites from 2022–2023;
- applies ATCOR atmospheric correction, an NDWI open-water mask and MinMax scaling, with a 60:40 train/test split and grid search plus k-fold CV;
- trains MLR, SVR and RF for each parameter and sensor, and evaluates them with R², MAE, MAPE and RMSE;
- reports that SVR performs best, then RF, then MLR.

## Project phases

| Phase | Goal | Deliverable | Status |
|---|---|---|---|
| **Phase 1** | Implement the base paper's methodology and report our own results honestly against the paper's | Report + code | In progress |
| **Phase 2** | Identify a limitation of the paper, implement and evaluate an extension | IEEE conference paper (≥ 6 pages) + code | Planned |

## Data

The paper's full in-situ field data is not public (the authors share it on request). Their Zenodo record ([10.5281/zenodo.13972855](https://doi.org/10.5281/zenodo.13972855)) has only a 15-row table of target values, with no coordinates, dates or band values, plus code templates.

We therefore use a **documented public alternative** that keeps the paper's four targets and its Sentinel-2 sensor:

- **In-situ data:** [US Water Quality Portal](https://www.waterqualitydata.us/), lakes and reservoirs in Utah, 2017–2025. After cleaning there are 2,582 near-surface site-date samples from 329 sites (Great Salt Lake excluded as hypersaline).
- **Satellite data:** Sentinel-2 L2A surface reflectance from [Earth Search](https://earth-search.aws.element84.com/v1) (AWS open data, no account needed), matched to each sample within ±3 days, using only clear-water pixels.
- **LISS-IV:** not obtainable, so it is approximated by the LISS-IV band set (green, red, NIR = Sentinel-2 B3, B4, B8).

Sources, cleaning rules, matching rules and differences from the paper are documented in [`data/README.md`](data/README.md). The final dataset is included: [`data/processed/matchups.csv`](data/processed/matchups.csv) (1,867 samples from 265 sites, with in-situ values and Sentinel-2 band reflectance) and the cleaned in-situ table [`data/interim/insitu_samples.csv`](data/interim/insitu_samples.csv). The large raw download (~60 MB) is **not committed**; the pipeline below recreates everything.

## Repository structure (planned)

```
water-quality-satellite-ml/
├── README.md
├── requirements.txt          # Python dependencies
├── configs/                  # seeds, paths, hyperparameters, split ratios
├── data/
│   ├── raw/                  # original data (not committed)
│   ├── processed/            # cleaned/merged data (not committed)
│   └── README.md             # data sources and preparation steps
├── notebooks/                # exploration and experiment notebooks
├── src/                      # preprocessing, features, models, training, evaluation, plots
├── phase1/                   # base-paper reproduction entry point
├── phase2/                   # research contribution entry point
├── results/                  # figures, metric tables, small saved models
└── docs/                     # Phase 1 report, workflow diagram, paper source
```

## Setup

Requires Python 3.10+ and an internet connection (no accounts or API keys needed).

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

### Build the dataset

```bash
python -m src.data.wqp_download   # 1. download in-situ data from the Water Quality Portal
python -m src.data.wqp_clean      # 2. clean into near-surface samples
python -m src.data.s2_match       # 3. match samples to Sentinel-2 reflectance (slow; resumable)
```

> Model training and evaluation commands will be added as the Phase 1 pipeline is completed.

## Reproducibility

All experiments will use fixed random seeds and configuration files stored in `configs/`, so every table and figure in the report and paper can be regenerated from this repository.

## References

- Anand, V., Oinam, B., Wieprecht, S. (2024). Machine learning approach for water quality predictions based on multispectral satellite imageries. *Ecological Informatics*, 84, 102868.
- Copernicus Sentinel-2 data, European Space Agency.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
