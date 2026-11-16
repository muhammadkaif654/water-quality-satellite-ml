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
| **Phase 1** | Implement the paper's method on the same dataset and compare our results with Table 1 | Report + code | In progress |
| **Phase 2** | Identify a limitation of the paper, implement and evaluate an extension | IEEE conference paper (≥ 6 pages) + code | Planned |

## Repository structure

```
water-quality-satellite-ml/
├── README.md
├── requirements.txt          # Python dependencies
├── configs/config.yaml       # seed, split, model hyperparameters, evaluation settings (from the paper)
├── data/
│   ├── raw/water_dataset.mat # the dataset (committed)
│   └── README.md             # dataset description
├── src/                      # data loading, models, ensemble, evaluation, plots
├── notebooks/                # exploration
├── results/                  # figures, metric tables, saved models
└── docs/references/          # base paper PDF
```

## Setup

Requires Python 3.10+.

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

> Model training and evaluation commands will be added as the next steps are built.

## Reproducibility

All experiments use a fixed random seed and the settings in [`configs/config.yaml`](configs/config.yaml), so every table and figure can be regenerated from this repository.

## References

- Chen, W. et al. (2026). Ensemble Machine Learning for Operational Water Quality Monitoring Using Weighted Model Fusion for pH Forecasting. *Sustainability*, 18(3), 1200.
- Zhao, L., Gkountouna, O., Pfoser, D. (2019). Spatial Auto-regressive Dependency Interpretable Learning Based on Spatial Topological Constraints. *ACM Trans. Spatial Algorithms Syst.*, 5(3), 19.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
