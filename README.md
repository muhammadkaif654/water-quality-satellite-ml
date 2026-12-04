# Ensemble Machine Learning for Water Quality (pH) Prediction

Machine Learning semester project, BS Artificial Intelligence, FAST-NUCES Islamabad.

We predict the **daily pH of river water** at 37 monitoring stations in Georgia, USA, from 11 other water quality measurements (dissolved oxygen, specific conductance, temperature and pH range). Following our base paper, we train **Support Vector Regression (SVR), Gaussian Process Regression (GPR) and Random Forest (RF)** and combine them in a **weighted ensemble**. Phase 1 reproduces the paper; Phase 2 extends it with our own contribution, written up as an IEEE-style conference paper.

## Team

| Name | Roll No. | Email |
|---|---|---|
| Humna Wasim Janjua | 24I-0048 | i240048@isb.nu.edu.pk |
| Muhammad Kaif | 24I-0071 | i240071@isb.nu.edu.pk |

## Base paper

W. Chen, Y. Shao, Z. Xu, B. Zhou, S. Cui, Z. Dai, S. Yin, Y. Gao and L. Liu, "Ensemble Machine Learning for Operational Water Quality Monitoring Using Weighted Model Fusion for pH Forecasting," *Sustainability*, vol. 18, no. 3, art. 1200, 2026. DOI: [10.3390/su18031200](https://doi.org/10.3390/su18031200) (open access, CC BY). A copy is in [`docs/references/`](docs/references/).

In short, the paper:
- uses a public USGS dataset of **37 stations × 705 days** (2016–2018) with **11 input features** and pH as the target;
- keeps a time-based split of **423 training days and 282 test days** (15,651 / 10,434 samples) and z-score standardises with training statistics only;
- trains **SVR** (RBF, C = 1, ε = 0.1), **GPR** (squared exponential kernel) and **RF** (100 trees, min leaf 5);
- combines them with **inverse-MAE weights from 5-fold cross-validation** (RF 34.27 %, SVR 33.26 %, GPR 32.47 %);
- evaluates with **MAE, RMSE, R² and MAPE**, plus 5-fold CV, block-bootstrap confidence intervals, Wilcoxon tests, feature importance, per-station errors and an ablation study;
- compares against LightGBM, XGBoost and TabNet.

### Results reported in the paper (test set, Table 1)

| Model | MAE | RMSE | R² | MAPE (%) |
|---|---|---|---|---|
| SVR | 0.0068 | 0.0124 | 0.8238 | 1.01 |
| GPR | 0.0066 | 0.0117 | 0.8419 | 0.97 |
| RF | 0.0066 | 0.0115 | 0.8473 | 0.98 |
| **Ensemble** | **0.0062** | 0.0113 | 0.8533 | **0.93** |
| LightGBM | 0.0063 | 0.0111 | 0.8581 | 0.94 |
| XGBoost | 0.0064 | 0.0113 | 0.8547 | 0.95 |
| TabNet | 0.0109 | 0.0166 | 0.6829 | 1.63 |

These are the numbers our Phase 1 results will be compared against. Errors are on the dataset's normalised 0–1 pH scale.

## Dataset

[Water Quality Prediction](https://archive.ics.uci.edu/dataset/733/water+quality+prediction-1) (UCI Machine Learning Repository, CC BY 4.0), derived from USGS monitoring data by Zhao et al. (2019). It is the **same dataset the paper uses**, so our results can be compared directly with theirs.

The file is small (~1 MB) and committed at [`data/raw/water_dataset.mat`](data/raw/water_dataset.mat). Its structure, the 11 features and points to watch are described in [`data/README.md`](data/README.md).

## Project phases

| Phase | Goal | Deliverable | Status |
|---|---|---|---|
| **Phase 1** | Implement the paper's method on the same dataset and compare our results with Table 1 | Report + code | Done |
| **Phase 2** | Identify a limitation of the paper, implement and evaluate an extension | IEEE conference paper (11 pages) + code | Done ([how to run it](#running-phase-2)) |

## Repository structure

```
water-quality-satellite-ml/
├── README.md
├── requirements.txt              # Python dependencies (both phases)
├── configs/
│   ├── config.yaml               # Phase 1: seed, split, model hyperparameters (from the paper)
│   └── phase2.yaml               # Phase 2: seeds 42/43/44, splits, tuning grids, conformal and warning settings
├── data/
│   ├── raw/water_dataset.mat     # the UCI dataset (committed)
│   ├── station_coords.csv        # 37 stations: USGS coordinates, river basin, drainage area (committed)
│   ├── external/usgs/            # USGS downloads (not committed; recreate with src.phase2.usgs / .discharge)
│   └── README.md                 # dataset description
├── src/                          # Phase 1 code (data loading, models, ensemble, evaluation, report)
│   └── phase2/                   # Phase 2 code (one script per experiment, see "Running Phase 2")
├── notebooks/phase2/             # 7 Kaggle GPU notebooks + KAGGLE_GUIDE.md
├── results/
│   ├── tables/, figures/         # Phase 1 outputs
│   └── phase2/                   # Phase 2 outputs: tables/, figures/, predictions/, kaggle/ (GPU results)
├── report/
│   ├── phase1/                   # Phase 1 report source (LaTeX)
│   └── phase2/paper/             # Phase 2 conference paper source (LaTeX)
└── docs/references/              # base paper PDF
```

## Setup

Requires Python 3.10+ (tested with Python 3.14 on Windows).

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

## Running Phase 1

```bash
python -m src.explore      # 1. data loading, preprocessing checks and exploration (paper Figs 2-3, VIF)
python -m src.train_base   # 2. train SVR, GPR and RF; test metrics next to the paper's Table 1
python -m src.train_ensemble  # 3. 5-fold CV weights, weighted ensemble, LightGBM, XGBoost, TabNet (full Table 1)
python -m src.evaluate     # 4. bootstrap confidence intervals, Wilcoxon tests (Table 2), Figs 4d-f and 10
python -m src.analyze      # 5. spatiotemporal errors, residual diagnostics, feature importance, ablation (Figs 6-9)
python -m src.verify       # robustness checks for our findings that differ from the paper (~10 min)
python -m src.make_report  # 6. LaTeX tables + figures for the Phase 1 report -> report/phase1/, report/phase1_overleaf.zip
```

### Phase 1 report

The report source is in [`report/phase1/`](report/phase1/), in IEEE conference format with a cover page:
- `main.tex`: the report text;
- `references.bib`: the bibliography;
- `tables/`: generated from `results/tables` by `src/make_report.py`, so no numbers are typed by hand;
- `figures/`: copied from `results/figures`.

To compile it, upload `report/phase1_overleaf.zip` to Overleaf (New Project → Upload Project), fill in the cover-page placeholders at the top of `main.tex`, and compile with pdfLaTeX + BibTeX.

Step 4 (`src/evaluate.py`) uses the saved predictions only, so it runs in seconds. The bootstrap resamples blocks of 5 consecutive test days (all 37 stations together), keeping the time dependence the paper's block bootstrap is meant to preserve. Wilcoxon tests compare paired absolute errors with a Bonferroni correction. Because errors within a day are correlated, a day-level version of the test is also saved as a check.

Step 5 (`src/analyze.py`) loads the models saved in step 2 (`results/models/`, not committed; run step 2 first). It computes:
- RF out-of-bag permutation importance, implemented as in MATLAB's `oobPermutedPredictorImportance`;
- ensemble permutation importance on the test set, partial dependence and conditional-correlation interactions;
- per-station and daily errors with autocorrelation tests (lag-1 ACF, Durbin-Watson, Ljung-Box);
- the ablation study, with weights recomputed from CV MAE, and a weight-sensitivity grid.

`src/verify.py` stress-tests two results that differ from the paper: removing SVR (not RF) hurts the ensemble most, and SVR beats RF as a single model. The checks are:
- block-bootstrap CIs and day-level tests for the ablation;
- both CV weighting schemes, and six random seeds;
- SVR weakened to the paper's accuracy level, which reproduces the paper's ablation pattern;
- per-station and per-month wins, and a Diebold-Mariano test;
- RF tuned over 18 settings;
- reverse-time training, walk-forward windows over all 705 days, and 80 % training subsets.

Results go to `results/tables/verify_*.csv` and `verify_summary.txt`.

Step 3 (`src/ensemble.py`, `src/train_ensemble.py`) needs step 2's saved predictions. The paper does not say how its 5 CV folds are formed; we split the training days into 5 contiguous blocks, so neighbouring days never leak between folds (`ensemble.cv_split` in the config). The script also reruns CV with shuffled folds and saves both (`results/tables/cv_split_comparison.csv`). LightGBM, XGBoost and TabNet use library defaults because the paper gives no settings. TabNet runs on the CPU (PyTorch) and uses the last 20 % of training days for early stopping.

Step 2 (`src/models.py`, `src/train_base.py`) uses the paper's settings from `configs/config.yaml`. The paper's GPR uses MATLAB's Subset of Regressors approximation with 500 active points; scikit-learn has no such option, so `SRGaussianProcess` implements it. Predictions for every sample are saved in `results/predictions/` for the ensemble and evaluation steps.

`src/data.py` loads the dataset with the paper's time-based split and provides the training-set z-score scaler used by every model. Step 1 writes `results/figures/fig2_data_overview.png`, `results/figures/fig3_preprocessing.png` and several tables in `results/tables/`. The most useful are `explore_vs_paper.csv` (our numbers next to the paper's) and `feature_label_check.csv`.

## Phase 2: honest pH forecasting with basin graphs and calibrated warnings

Paper: *Honest Forecasting of River pH: A Leakage Audit, Basin-Graph Networks and Calibrated Early Warnings* ([`report/phase2/paper/`](report/phase2/paper/)).

Phase 1 showed that the base paper predicts pH from inputs measured on the same day. Phase 2:
1. **verifies the dataset** against the original USGS records and corrects five feature labels, the target label and the station order;
2. **audits leakage** with six controlled protocols. Used as a real next-day forecaster, the published ensemble is 17 % worse than persistence;
3. **benchmarks 20 models** on honest tasks: pH 1, 3 and 7 days ahead, and a soft sensor with no pH input. The models range from persistence to Graph WaveNet (GWN) with a physical river-basin graph, Chronos, DLinear, PatchTST, iTransformer and AGCRN;
4. **adds USGS river discharge**, a physical driver the dataset lacks;
5. **builds calibrated intervals and early warnings**: nine interval methods, including our per-station ACI-LW, and warnings of abnormal pH and of pH outside the EPA range;
6. **tests everything on later data**: nine unseen years (2018–2026), training data from 2010–2015, and a second variable (dissolved oxygen).

Result notes for each experiment are in [`results/phase2/README.md`](results/phase2/README.md).

### Running Phase 2

Every script reads [`configs/phase2.yaml`](configs/phase2.yaml) and writes to `results/phase2/`. Run the commands from the repository root, in this order:

```bash
# 1. Data: download the USGS records (public API, no key; resumable), verify the dataset, build the station graph
python -m src.phase2.usgs             # pH, DO, conductance, temperature for the 37 stations, 2010-2026
python -m src.phase2.discharge        # daily mean river discharge (USGS 00060)
python -m src.phase2.verify_labels    # paper Sec. IV-A: column labels, target, station order
python -m src.phase2.graph            # basin graph, Fig. 1

# 2. CPU experiments on the 2017 test period
python -m src.phase2.audit            # Table II (leakage audit, ~10-20 min)
python -m src.phase2.baselines        # persistence, Chen ensemble, Ridge, LightGBM (~15-25 min)
python -m src.phase2.uncertainty      # conformal intervals for LightGBM (Table VI, Fig. 2)

# 3. 2018-2026 data in the dataset's scale, and the files the Kaggle notebooks need
python -m src.phase2.external                   # LightGBM on 2018-2026
python -m src.phase2.external --export          # data/processed/uci733_usgs_2016_2026.npz  (notebooks 4, 5, 7)
python -m src.phase2.external --export-history  # data/processed/usgs_2010_2026.npz         (notebook 6)

# 4. GPU models on Kaggle (optional; their outputs are already committed in results/phase2/kaggle/)
#    see notebooks/phase2/KAGGLE_GUIDE.md

# 5. Merge the GPU results and run the remaining analyses
python -m src.phase2.collect          # Tables III-IV (all models on identical test rows, DM tests)
python -m src.phase2.uncertainty_gwn  # intervals on Graph WaveNet
python -m src.phase2.warning          # abnormal-pH warnings, Table VII and Fig. 3
python -m src.phase2.external --merge # GWN on 2018-2026, Table IX and Fig. 4
python -m src.phase2.analysis         # leave-one-station-out, missing readings, basins, sensors (Tables X-XI)
python -m src.phase2.oxygen           # dissolved oxygen as the target (Table XII)
python -m src.phase2.hydro            # river discharge (Table V)
python -m src.phase2.conformal_plus   # NexCP-LW and QT-LW rows of Table VI, EPA warnings (Table VIII)
python -m src.phase2.new_models       # DM tests for the newer deep models

# 6. Paper tables and figures
python -m src.phase2.make_paper       # report/phase2/paper/tables + figures, report/phase2/phase2_overleaf.zip
```

Steps 2-6 only need the committed files and the USGS downloads from step 1, so you can rerun any of them without the GPU. To compile the paper, upload `report/phase2/phase2_overleaf.zip` to Overleaf and compile with pdfLaTeX + BibTeX. Every number in the paper's tables is read from `results/phase2/tables/*.csv` by `make_paper.py`.

**GPU notebooks.** `notebooks/phase2/P2_01` … `P2_07` train the deep models: LSTM, TCN, the seven Graph WaveNet variants, Chronos-Bolt, DLinear, PatchTST, iTransformer, AGCRN, and GWN with discharge. They ran on Kaggle (NVIDIA T4 or P100), with 3 seeds per model. [`KAGGLE_GUIDE.md`](notebooks/phase2/KAGGLE_GUIDE.md) gives the setup, each notebook's runtime (10 min to about 4 h) and where to unzip the outputs. The notebooks are generated by `python -m src.phase2.make_notebooks` and embed `src/phase2/data.py`, `evaluation.py` and `deep.py` unchanged, so the GPU code is the code in this repository. We save predictions, not model weights: every prediction used in the paper is in `results/phase2/kaggle/*/`, and rerunning a notebook recreates the models.

**Seeds and settings.** Seeds 42, 43 and 44 are used for every model with randomness, and the predictions of the three seeds are averaged. All choices (hyperparameters, window length, graph, conformal settings) use the 60 validation days before the test period, never the test data. The tuning grids are in `configs/phase2.yaml`, `src/phase2/baselines.py` and the notebooks' settings cells.

### Code provenance

All code in `src/` and `notebooks/` was developed for this project, and no code was copied from other repositories. Graph WaveNet, DLinear, PatchTST, iTransformer and AGCRN are our own PyTorch implementations from their papers (cited in the paper and in `src/phase2/deep.py`); no code was copied from the authors' repositories. Other parts rely on libraries:

| Part | Library or source |
|---|---|
| Chronos-Bolt | Amazon's pretrained weights through the `chronos-forecasting` package, used zero-shot (installed inside notebook 2) |
| LightGBM, Ridge, SVR, GPR, RF, metrics | `lightgbm`, `scikit-learn` |
| Statistics | Diebold–Mariano with Newey–West variance and the circular block bootstrap: our own code in `src/phase2/evaluation.py`; Holm correction in `src/phase2/collect.py` and `new_models.py` |
| Conformal methods | Split, Mondrian, LW, CQR, ACI, NexCP and conformal PID quantile tracking: our own code, following the cited papers |

Data: UCI Water Quality Prediction (CC BY 4.0) and USGS Water Data (public domain).

## Reproducibility

Every experiment uses fixed random seeds and the settings in [`configs/config.yaml`](configs/config.yaml) (Phase 1) and [`configs/phase2.yaml`](configs/phase2.yaml) (Phase 2). Every table and figure in both reports can be regenerated from this repository with the commands above.

## References

- Chen, W. et al. (2026). Ensemble Machine Learning for Operational Water Quality Monitoring Using Weighted Model Fusion for pH Forecasting. *Sustainability*, 18(3), 1200.
- Zhao, L., Gkountouna, O., Pfoser, D. (2019). Spatial Auto-regressive Dependency Interpretable Learning Based on Spatial Topological Constraints. *ACM Trans. Spatial Algorithms Syst.*, 5(3), 19.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
