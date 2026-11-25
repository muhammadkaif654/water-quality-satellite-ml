# Phase 2 results so far

All errors are test-period MAE on the dataset's normalised 0-1 pH scale (282 test days x 37 stations).
"Skill" = how much lower the error is than the reference model, in %.

## Dataset verification against the original USGS records (`python -m src.phase2.verify_labels`)

We downloaded the original daily USGS records of all 37 stations (`python -m src.phase2.usgs`) and matched
every column of UCI 733 against them. Tables: `tables/verify_columns.csv`, `tables/verify_station_order.csv`.

| UCI 733 column (file label) | What it really is (same day, median r over stations) |
|---|---|
| col 1 "pH max" | **pH minimum** (0.996) |
| col 2 "pH min" | specific conductance minimum (1.000) |
| col 3 "conductance min" | specific conductance mean (1.000) |
| col 4 "conductance mean" | dissolved oxygen maximum (1.000) |
| col 5 "DO max" | **pH median** (0.995) |
| target "pH median" | **pH maximum** (0.996) |
| the other 6 columns | as labelled (1.000) |

- The published task therefore predicts today's maximum pH from today's pH minimum and median. All values are
  from the same day (the dataset README calls the task "next-day" forecasting).
- **Station order:** the data rows follow the USGS site numbers in *text* order, but the file's `location_ids`
  (and `location_group`) are in *numeric* order, so 34 of the 37 rows carry the wrong station ID. With the text
  order, every station's temperature matches the USGS record with r = 1.000 (file order: median 0.984,
  conductance only 0.18). All Phase 2 code now uses the verified order (`src/phase2/data.load_cube`).
- **Water-system groups:** even with the right stations, 196 of the 406 links implied by `location_group` (48 %)
  join stations in different river basins (Altamaha vs Apalachicola). `src/phase2/graph.py` builds a basin-aware
  distance graph from the USGS coordinates and hydrologic units instead (`figures/graph_stations.png`).
- The honest results below are unaffected: the two columns we treat as pH (1 and 5) are exactly the true pH
  columns. Only the group-based features ("network" LightGBM, the group graph of Graph WaveNet) depend on the
  station order; they are rerun or relabelled below.

## Task A: leakage audit (`python -m src.phase2.audit`)

Same models (the base paper's SVR + GPR + RF ensemble, and LightGBM), different evaluation choices.
Table: `tables/A_leakage_audit.csv`; figure: `figures/A_leakage_audit.png`.

| Setup | Ensemble MAE | vs published |
|---|---|---|
| A1 Published setup (same-day pH inputs, time split) | 0.00597 | reference (reproduces Phase 1 exactly) |
| A2 Same, random split | 0.00563 | 5.8 % lower (looks better) |
| A3 "No pH" by the file's labels, random split (Kenawy et al. 2026 setup) | 0.00581 | 2.8 % lower |
| A4 "No pH" by the file's labels, time split | 0.00608 | only 1.9 % higher: the hidden pH-median column still carries the answer |
| A5 Truly no pH input (honest soft sensor) | 0.01341 | **125 % higher** |
| A6 Honest next-day forecast from day-t inputs | 0.00809 | 36 % higher |
| Persistence (pH tomorrow = pH today) | 0.00689 | **beats the published model on the honest next-day task** |

Main messages:
1. The accuracy reported on this benchmark comes from same-day pH inputs; without them the error more than doubles.
2. Removing the columns *labelled* pH changes almost nothing (A4), because the column labelled "DO_max" is really the same-day pH median.
3. Used as a real next-day forecaster, the published ensemble is 17-18 % worse than simply repeating today's pH.
4. A random split makes results look about 3-6 % better; this effect is real but much smaller than (1).

## Task B: honest forecasting baselines (`python -m src.phase2.baselines`)

Inputs: everything observed up to day t (all sensors, past pH, rolling means), predicting pH at t+h.
Table: `tables/B_forecast_baselines.csv`; merged table: `tables/main_results.csv`.

| Model | 1 day | 3 days | 7 days |
|---|---|---|---|
| Persistence | 0.00689 | 0.01144 | 0.01461 |
| Base-paper ensemble (day-t inputs) | 0.00814 (-18.2 %) | 0.01155 (-1.0 %) | 0.01381 (+5.5 %) |
| Ridge with lags | 0.00698 (-1.3 %) | 0.01073 (+6.2 %) | 0.01282 (+12.3 %) |
| **LightGBM with lags** | **0.00637 (+7.5 %)** | **0.01037 (+9.3 %)** | 0.01268 (+13.2 %) |
| LightGBM with lags + network pH (verified station order) | 0.00638 (+7.4 %) | 0.01036 (+9.4 %) | **0.01261 (+13.7 %)** |

(skill vs persistence in brackets; LightGBM beats persistence at every horizon, Diebold-Mariano p < 0.001)

The bar for the Kaggle deep and graph models: beat LightGBM with lags.

### With the Kaggle deep / graph models and Chronos (`python -m src.phase2.collect`)

Deep models: mean of 3 seeds (seed ensemble), tuned on validation days only. Merged table: `tables/main_results.csv`;
pairwise Diebold-Mariano tests (Holm-corrected within each task): `tables/B_pairwise_tests.csv`.

| Model | 1 day | 3 days | 7 days | Soft sensor |
|---|---|---|---|---|
| Persistence | 0.00689 | 0.01144 | 0.01461 | n/a |
| Base-paper ensemble | 0.00814 | 0.01155 | 0.01381 | 0.01338 |
| LightGBM with lags | 0.00637 | 0.01037 | 0.01268 | **0.01308** |
| Chronos-Bolt small, zero-shot | 0.00712 | 0.01058 | 0.01265 | n/a |
| LSTM | 0.00684 | 0.01121 | 0.01351 | 0.01522 |
| TCN | 0.00618 | 0.01035 | 0.01301 | 0.01421 |
| Graph WaveNet, no graph (ablation) | 0.00606 | 0.01026 | 0.01287 | 0.01371 |
| Graph WaveNet, learned graph only | **0.00597** | 0.01021 | 0.01229 | 0.01410 |
| Graph WaveNet, water-system graph + learned graph | 0.00602 | **0.01017** | **0.01227** | 0.01350 |

Findings:
- Graph WaveNet is the best forecaster at every horizon: 13.3 % / 11.1 % / 16.0 % better than persistence.
  Against LightGBM it is significantly better 1 day ahead (-6.3 %, p < 0.001) and 7 days ahead (-3.1 %, p = 0.02),
  and not significantly different 3 days ahead (-2.0 %, p = 0.21 after correction).
- Its honest 1-day forecast (MAE 0.00597) equals the published model's same-day result (0.00597), which needed
  same-day pH as input.
- The station graph matters more the further ahead we forecast: Graph WaveNet with a graph vs without is 1.5 %
  better at 1 day (p = 0.003), not significant at 3 days, and 4.6 % better at 7 days (p < 0.001).
- Chronos, with no training at all, matches LightGBM 7 days ahead (p = 0.86) but is worse than persistence 1 day ahead.
- For the soft sensor, LightGBM stays best; deep models gain from the graph but do not catch up (-3.2 %, p = 0.01).
- LSTM is the weakest deep model at every task.

## Task C: pH soft sensor, no pH input at all

| Model | MAE | R² | skill vs station mean |
|---|---|---|---|
| Station mean | 0.01676 | 0.39 | 0 % |
| Ridge with lags | 0.01605 | 0.45 | +4.3 % |
| Base-paper ensemble | 0.01338 | 0.60 | +20.2 % |
| LightGBM (day t) | 0.01318 | 0.61 | +21.4 % |
| **LightGBM with lags** | **0.01308** | **0.62** | **+22.0 %** |

## Task D: confidence ranges (`python -m src.phase2.uncertainty`)

Point model: LightGBM with lags refit on training days 0-362; days 363-422 calibrate; target 90 % coverage.
Tables: `tables/D_conformal.csv`, `D_conformal_by_station.csv`, `D_conformal_gamma.csv`;
figures: `figures/D_conformal_coverage_width.png`, `D_rolling_coverage.png`, `D_example_station.png`.

| Method | Coverage (1 / 3 / 7 days, soft sensor) | Coverage on abnormal-pH days | Worst station |
|---|---|---|---|
| LightGBM quantiles (no conformal) | 0.81 / 0.79 / 0.83 / 0.59 | 0.51 / 0.22 / 0.17 / 0.04 | 0.30-0.63 |
| Split conformal | 0.91 / 0.90 / 0.92 / 0.93 | 0.64 / 0.49 / 0.51 / 0.53 | 0.45-0.65 |
| CQR | 0.92 / 0.90 / 0.91 / 0.93 | 0.65 / 0.40 / 0.37 / 0.40 | 0.67-0.77 |
| **ACI-LW (adaptive, locally weighted, online)** | **0.91 / 0.91 / 0.91 / 0.92** | **0.81 / 0.60 / 0.52 / 0.66** | **0.85-0.87** |

Message: every conformal method is right about 90 % of the time on average, but standard methods fail at some
stations (as low as 45 %) and on abnormal days. ACI-LW keeps every station at 85 % or more and covers abnormal
days best at 3 and 7 days and for the soft sensor, with similar widths. Without conformal calibration, model
quantiles undercover badly.

## Task D: abnormal-pH warnings (`python -m src.phase2.warning`)

Abnormal day = pH outside the station's normal range (2.5-97.5 % of its training pH): 2.9 % of training days but
7.4 % of test days (770 station-days). Table: `tables/D_warning.csv`; figure: `figures/D_warning_pr.png`.

| Rule (1 day ahead) | PR-AUC | Recall | Precision | Recall on new events | False alarms / station / 30 days |
|---|---|---|---|---|---|
| Today already abnormal | 0.53 | 0.60 | 0.61 | 0.00 | 0.9 |
| Point forecast outside range | 0.62 | 0.57 | 0.59 | 0.20 | 0.9 |
| ACI-LW interval reaches outside range | 0.43 | **0.97** | 0.21 | **0.92** | 8.2 |
| **Conformal probability >= 25 %** | **0.62** | 0.79 | 0.42 | 0.55 | 2.5 |
| LightGBM classifier | 0.52 | 0.90 | 0.30 | 0.75 | 4.7 |

- The conformal probability (from the online conformal predictive distribution) is the best-calibrated
  probability at every horizon (lowest Brier and calibration error) and has the best PR-AUC at 3 and 7 days
  (0.34, 0.23; event rate 0.074).
- The interval rule catches 87-97 % of abnormal days, as conformal theory predicts, at the cost of many false
  alarms; the probability rule cuts false alarms by about 3 to 7 times. Operators can pick the trade-off.
- 3-7 days ahead, abnormal pH stays hard to predict (honest limitation).

## Still to come

- Deep and graph models (LSTM, TCN, Graph WaveNet + ablations) and Chronos: run the notebooks in `notebooks/phase2/` on Kaggle (see `notebooks/phase2/KAGGLE_GUIDE.md`), put the outputs in `kaggle/deep/` and `kaggle/chronos/`, then `python -m src.phase2.collect`.
- External validation on new USGS data (download in progress: `python -m src.phase2.usgs`).
