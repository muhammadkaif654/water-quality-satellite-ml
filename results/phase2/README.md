# Phase 2 results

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

### Basin-aware station graph (Kaggle notebook 3)

Graph WaveNet with the river-basin graph built from USGS coordinates and hydrologic units (`src/phase2/graph.py`),
same settings as notebook 1, 3 seeds. Tests: Diebold-Mariano on daily MAE, Holm-corrected (`tables/B_pairwise_tests.csv`).

| Graph WaveNet variant | 1 day | 3 days | 7 days | Soft sensor |
|---|---|---|---|---|
| no graph (ablation) | 0.00606 | 0.01026 | 0.01287 | 0.01371 |
| dataset's groups (misaligned) + learned | 0.00602 | **0.01017** | 0.01227 | **0.01350** |
| learned graph only | 0.00597 | 0.01021 | 0.01229 | 0.01410 |
| **basin graph only (physical, nothing learned)** | **0.00594** | 0.01022 | 0.01257 | 0.01390 |
| **basin graph + learned** | 0.00596 | **0.01017** | **0.01218** | 0.01368 |

- 1 day: basin graph + learned beats LightGBM by 6.5 % (p < 0.001), the misaligned-group graph by 1.0 % (p = 0.04) and
  no graph by 1.7 % (p = 0.002); the physical basin graph alone beats no graph by 2.0 % (p < 0.001).
- 7 days: basin graph + learned is the best model overall (16.7 % better than persistence), 4.0 % better than LightGBM
  (p = 0.02) and 5.4 % better than no graph (p < 0.001). The physical graph alone helps less here (2.3 %, not
  significant after correction): the learned graph adds the longer-range links.
- 3 days: no significant differences. Soft sensor: LightGBM stays best; the graph does not help.

### Directed river-flow graph (Kaggle notebook 5, part 1)

Same basin graph, but each link points downstream only (from the smaller to the larger drainage area; tidal
stations keep both directions). 3 seeds, notebook 1 settings.

| Graph WaveNet variant | 1 day | 3 days | 7 days | Soft sensor |
|---|---|---|---|---|
| basin graph only (two-way) | 0.00594 | 0.01022 | 0.01257 | 0.01390 |
| flow graph only (downstream) | **0.00594** | 0.01031 | 0.01259 | 0.01388 |
| basin graph + learned | 0.00596 | 0.01017 | **0.01218** | 0.01368 |
| flow graph + learned | 0.00600 | 0.01019 | 0.01244 | 0.01372 |

- Making the links follow the flow does not help: flow vs basin differs by -0.03 % to +2.2 % error, never
  significantly better (Holm-corrected p from 0.03 to 1.0; the one significant case, 1 day with the learned graph,
  is 0.8 % *worse*).
- Reading: at these daily time steps and station distances (tens to hundreds of km), pH at neighbouring stations
  moves together mostly because of shared weather and season, not because water carries a signal downstream in
  under a day. Knowing *which* stations share a river matters (basin graph beats no graph); the direction does not.

### Confidence ranges on Graph WaveNet (`python -m src.phase2.uncertainty_gwn`)

ACI-LW on Graph WaveNet (learned graph) vs on LightGBM, `tables/D_conformal_gwn.csv`: same coverage (0.90-0.93)
and similar width, but much better coverage on abnormal-pH days: 0.88 vs 0.81 (1 day), 0.72 vs 0.60 (3 days),
0.68 vs 0.52 (7 days), 0.72 vs 0.66 (soft sensor). Every station stays at 0.84 or more.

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

**On Graph WaveNet** (rules from its forecasts and ACI-LW intervals, `uncertainty_gwn.py`), 1 day ahead:

| Rule (1 day ahead) | PR-AUC | Recall | Recall on new events | Precision | False alarms / station / 30 days |
|---|---|---|---|---|---|
| LightGBM probability >= 25 % | 0.62 | 0.79 | 0.55 | 0.42 | 2.5 |
| **Graph WaveNet probability >= 25 %** | **0.67** | **0.84** | **0.62** | 0.42 | 2.5 |
| **Graph WaveNet forecast outside range** | 0.66 | 0.70 | 0.35 | **0.61** | **1.0** |

Graph WaveNet gives the best 1-day warnings: more abnormal days and more new events caught at the same false-alarm
rate, or, with the simple "forecast outside range" rule, 70 % caught with only one false alarm per station a month.
3 days ahead its probability rule catches 60 % (LightGBM 51 %) with slightly more false alarms (3.4 vs 3.0); 7 days
ahead there is no gain (PR-AUC 0.21 vs 0.23).

## External validation 2018-2026 (`python -m src.phase2.external`)

UCI 733 ends on 2018-01-01; the USGS records of the same stations continue the next day. Each UCI column is the
USGS series divided by a constant (pH min 7.8, pH median 8.2, pH max 10.8, temperature about 32, ...;
`tables/E_scaling.csv`), so 2018-01-02 .. 2026-11-24 was converted into the exact UCI scale. Models are trained only
on the 705 UCI days and tested unchanged on about 116,000 later station-days (11 times the original test set).

**Sanity check** (`tables/E_sanity.csv`): on the original 2017 test days, the UCI-trained LightGBM scores +7.5 %
over persistence with the dataset's inputs and +7.0 % with the converted USGS inputs, so the conversion reproduces
the dataset. (While building this we fixed the rolling-mean features to handle missing days; UCI results are unchanged.)

| Task | LightGBM skill over 2018-2026 | Range by year |
|---|---|---|
| 1 day ahead (vs persistence) | **+7.5 %** | +1.5 % (2026) to +10.9 % (2020) |
| 3 days ahead | **+8.5 %** | +3.6 % to +12.4 % |
| 7 days ahead | **+10.8 %** | +6.4 % to +14.6 % |
| Soft sensor (vs station mean) | **+20.3 %** | +11.3 % to +28.2 % |

| 90 % intervals over 2018-2026 | Split conformal | ACI-LW |
|---|---|---|
| Coverage (1 / 3 / 7 days / soft) | 0.86 / 0.86 / 0.86 / 0.87 | **0.90 / 0.90 / 0.90 / 0.90** |
| Worst station | 0.42-0.66 | **0.89-0.90** |
| Every single year | 0.84-0.90 | **0.895-0.914** |

Message: a model trained on 1.4 years of 2016-17 data still beats persistence in every one of the next nine years;
its edge shrinks after 2023 (data drift: periodic retraining would help). Static conformal intervals undercover
(86 %), while ACI-LW holds 90 % in every year and at every station for nine years. Figure: `figures/E_external_by_year.png`.
### Graph WaveNet on 2018-2026 (Kaggle notebook 4, `python -m src.phase2.external --merge`)

Graph WaveNet trained only on the 705 UCI days (3 seeds, notebook 1 settings), scored on exactly the same
2018-2026 rows as LightGBM. Tables: `tables/E_gwn_vs_lgbm.csv`, `tables/E_gwn_vs_lgbm_by_year.csv`.

| 2018-2026, skill over reference | 1 day | 3 days | 7 days | Soft sensor |
|---|---|---|---|---|
| LightGBM | +7.5 % | +8.5 % | +10.8 % | +20.3 % |
| Graph WaveNet, no graph | +13.8 % | +11.0 % | **+13.7 %** | +22.0 % |
| **Graph WaveNet, basin graph only** | **+15.7 %** | **+11.8 %** | +13.2 % | **+22.5 %** |
| Graph WaveNet, basin + learned graph | +15.5 % | +6.4 % | +11.8 % | +21.1 % |
| best Graph WaveNet vs LightGBM | -8.9 % error (p < 0.001) | -3.6 % (p < 0.001) | -3.2 % (p < 0.001) | -2.8 % (p < 0.001) |

- Graph WaveNet beats LightGBM on nine years of unseen data at every task, including the soft sensor (where it lost
  on 2017 when trained on fewer days).
- It is much more robust to drift: 1 day ahead in 2026 it is still +11.5 % over persistence, while LightGBM has
  fallen to +1.5 %; every year it stays between +11.5 % and +18.7 %.
- The physical river-basin graph generalizes best. The learned (adaptive) graph helped on 2017 but generalizes worse
  over the years (3 days: +6.4 % with it, +11.8 % without it). The graph's advantage holds clearly 1 day ahead
  (basin graph vs no graph: -2.3 % error) and fades by 7 days.
- Directed flow graph (notebook 5, part 2) on the same rows: flow only +14.9 / +11.9 / +12.5 / +21.9 %,
  flow + learned +15.3 / +7.4 / +11.7 / +20.6 % (1 / 3 / 7 days / soft sensor). Practically the same as the
  basin graph, confirming the 2017 result: direction adds nothing, and fixed physical graphs generalize better
  than learned ones.

## Extra analyses (`python -m src.phase2.analysis`)

All settings fixed in advance; tables `tables/F1_*.csv` to `F6_*.csv`.

**F1. Graph WaveNet intervals over 2018-2026:** ACI-LW coverage 0.90 at every horizon and for the soft sensor,
worst station 0.895-0.896; split conformal 0.84-0.87 (worst station 0.42-0.61).

**F2. pH at a station never seen in training** (leave-one-station-out, 2017 test days, pH units):

| Approach | MAE (pH) | R² |
|---|---|---|
| copy the nearest station's pH | 0.233 | -0.18 |
| copy the basin's mean pH | 0.214 | 0.09 |
| unseen station: own temperature, DO, conductance | **0.162** | **0.44** |
| unseen station: own sensors + neighbours' pH | 0.185 | 0.27 |
| known station: its historical mean pH | 0.181 | 0.39 |
| known station: soft sensor | 0.141 | 0.62 |

An unmonitored station's pH can be estimated from its own cheap sensors better than a monitored station's own
long-term average. Neighbours' pH does not transfer (it made things worse): stations differ in their pH level.

**F3. Where and when the gains come from** (skill over persistence, 1 day ahead, 2018-2026): Graph WaveNet
+19.5 % in the Altamaha basin and +18.5 % in the Apalachicola basin (LightGBM +9.4 / +13.0 %); at the tidal
Savannah stations and the single Ogeechee station no model beats persistence 1 day ahead (Graph WaveNet -0.8 / -0.1 %,
LightGBM -14 / -18 %). Gains are largest in summer (+19.5 %) and smallest in autumn/winter; 7 days ahead, winter
skill is low (+5.8 %).

**F4. Which sensors matter.** Soft sensor: removing dissolved oxygen raises the error 14 %, conductance 12 %,
temperature only 2 % (its information is largely contained in DO). 1-day forecast (shuffling a group): past pH
+285 %, the pH min/median columns +25 %, conductance +15 %, station identity +12 %, temperature, DO and season
about 1 % or less.

**F5. Robustness when sensors fail** (`figures/F5_robustness.png`), 1-day forecast MAE:

| Station-days with no readings | 0 % | 10 % | 30 % | 50 % |
|---|---|---|---|---|
| plain model | 0.00637 | 0.00948 | 0.01529 | 0.02129 |
| model trained with simulated gaps | 0.00649 | **0.00684** | **0.00758** | **0.00858** |
| persistence (last observed pH) | 0.00689 | 0.00720 | 0.00788 | 0.00890 |

The plain model breaks down with only 10 % missing days (worse than persistence); training with simulated gaps
costs 1.9 % on clean data but keeps it better than persistence even at 50 % missing. Soft sensor: 0.0131 to 0.0359
(plain) versus 0.0132 to 0.0145 (gap-trained).

**F6. More history** (LightGBM trained on USGS 2010-2017, about 79,000 rows instead of 15,600; tested on 2018-2026):
skill over persistence 1 / 3 / 7 days +11.0 / +10.9 / +13.6 % (2016-17 training: +7.5 / +8.5 / +10.8 %), soft sensor
+28.4 % (was +20.3 %), all p < 0.001; in 2026, 1 day ahead, +6.1 % instead of +1.5 %. Graph WaveNet trained on
2016-17 only (+15.7 % at 1 day) still beats LightGBM trained on five times more data.

**Graph WaveNet with more history** (Kaggle notebook 6: basin graph only, 3 seeds, trained on 2010-2017, masked
loss on unmeasured days; same 2018-2026 rows; tables `F6_more_history.csv`, `E_gwn_vs_lgbm_by_year.csv`):

| 2018-2026, skill over reference | 1 day | 3 days | 7 days | Soft sensor |
|---|---|---|---|---|
| LightGBM, trained 2016-17 | +7.5 % | +8.5 % | +10.8 % | +20.3 % |
| LightGBM, trained 2010-17 | +11.0 % | +10.9 % | +13.6 % | **+28.4 %** |
| Graph WaveNet, trained 2016-17 | +15.7 % | +11.8 % | +13.2 % | +22.5 % |
| **Graph WaveNet, trained 2010-17** | **+18.6 %** | **+13.3 %** | **+15.8 %** | +25.9 % |
| GWN 2010-17 vs LightGBM 2010-17 | -8.5 % error (p < 0.001) | -2.7 % (p < 0.001) | -2.4 % (p < 0.001) | +3.4 % (p < 0.001) |

- More history helps both models; with the **same training years** Graph WaveNet still wins every forecast
  horizon, and it is the best model of the whole study (1 day: 18.6 % less error than persistence).
- It ages well: 1 day ahead it stays between +14.8 % (2026) and +22.1 % (2018) in every year.
- Soft sensor: with enough history LightGBM is better (+28.4 % vs +25.9 %). A likely reason: the soft sensor rests
  on same-day relations between sensors, which trees learn well once there are many examples, while the graph's
  strength is forecasting from neighbours' recent past.

## G. Second variable: dissolved oxygen (`python -m src.phase2.oxygen`)

Same stations, days, split, lags, LightGBM grid and conformal settings as the pH study; only the target changes to
the daily **mean dissolved oxygen** (file column 6; 1 unit = 13.2 mg/L). Forecast inputs: all sensors incl. pH, past
DO. Soft sensor: no oxygen input at all (only conductance, temperature, pH). Tables: `tables/G_oxygen*.csv`.

| DO, skill over reference | 1 day | 3 days | 7 days | Soft sensor (no DO input) |
|---|---|---|---|---|
| 2017 test, LightGBM | +0.8 % (p = 0.70) | +0.8 % (p = 0.80) | **+16.8 %** (p < 0.001) | **+68.0 %** |
| 2017 test, Ridge | +4.6 % (p = 0.02) | +1.5 % (p = 0.58) | +14.3 % | +61.0 % |
| 2018-2026, LightGBM (trained on 2016-17) | +7.5 % | +7.3 % | +11.3 % | **+70.3 %** |
| error in mg/L (LightGBM, 2018-2026) | 0.22 | 0.44 | 0.57 | 0.40 (station mean: 1.36) |

| 90 % intervals, coverage (worst station) | 1 day | 3 days | 7 days | Soft sensor |
|---|---|---|---|---|
| Split, 2018-2026 | 0.93 (0.78) | 0.94 (0.84) | 0.94 (0.86) | 0.84 (0.57) |
| **ACI-LW, 2018-2026** | **0.90 (0.89)** | **0.90 (0.89)** | **0.90 (0.89)** | **0.90 (0.90)** |

- The protocol and the conformal layer carry over unchanged: ACI-LW again holds 90 % overall and at every station for
  nine years, while split conformal over-covers forecasts and under-covers the soft sensor (worst station 0.57).
- DO is much smoother than pH (persistence R² = 0.97 at 1 day), so 1-3 days ahead there is little left to gain;
  the model's value grows with the horizon (+11 to +17 % at 7 days).
- The DO soft sensor works very well (R² 0.91, 70 % less error than the station mean): oxygen solubility is set
  mainly by temperature, so cheap sensors carry most of the DO signal, much more than they do for pH.
- Graph WaveNet was not run on DO (it needs a Kaggle GPU run); LightGBM is the reference model here.

## H. River discharge, newer conformal methods, EPA warnings and newer deep models

### River discharge (`python -m src.phase2.hydro`)

LightGBM (lags) with five USGS discharge features, tuned by the same validation-only grid. Change in MAE vs LightGBM (lags), DM test:

| Setting | 1 day | 3 days | 7 days | Soft sensor |
|---|---|---|---|---|
| 2017 test | -2.5 % (p < 0.001) | -0.8 % (p = 0.008) | -0.1 % (p = 0.544) | -1.8 % (p < 0.001) |
| 2018-2026 | -3.2 % (p < 0.001) | -0.6 % (p < 0.001) | -0.3 % (p < 0.001) | -1.5 % (p < 0.001) |

Tables: `tables/H_discharge.csv`, `tables/H_discharge_tuning.csv`. Graph WaveNet with discharge channels (Kaggle notebook 7) is compared in `tables/H_new_models.csv`.

### Newer online conformal methods (`python -m src.phase2.conformal_plus`)

90 % intervals on LightGBM, settings fixed in advance (NexCP rho = 0.99, QT step 0.05). Overall coverage (worst station):

| Method | Setting | 1 day | 3 days | 7 days | Soft sensor |
|---|---|---|---|---|---|
| Split | 2017 test | 0.91 (0.57) | 0.90 (0.45) | 0.92 (0.45) | 0.93 (0.65) |
| Split | 2018-2026 | 0.86 (0.52) | 0.86 (0.44) | 0.86 (0.42) | 0.87 (0.66) |
| ACI-LW | 2017 test | 0.91 (0.87) | 0.91 (0.85) | 0.91 (0.85) | 0.92 (0.86) |
| ACI-LW | 2018-2026 | 0.90 (0.90) | 0.90 (0.89) | 0.90 (0.90) | 0.90 (0.90) |
| NexCP-LW | 2017 test | 0.91 (0.84) | 0.89 (0.73) | 0.90 (0.65) | 0.90 (0.65) |
| NexCP-LW | 2018-2026 | 0.90 (0.84) | 0.90 (0.85) | 0.90 (0.82) | 0.90 (0.66) |
| QT-LW | 2017 test | 0.90 (0.89) | 0.90 (0.88) | 0.91 (0.88) | 0.91 (0.88) |
| QT-LW | 2018-2026 | 0.90 (0.90) | 0.90 (0.90) | 0.90 (0.90) | 0.90 (0.90) |

Sensitivity to rho and the step: `tables/H_conformal_plus_sensitivity.csv`.

### Warnings of pH outside the EPA range 6.5-9.0 (`python -m src.phase2.conformal_plus`)

One day ahead, LightGBM rules. Recall on all exceedance days / on first days, false alarms per station per 30 days:

| Rule | 2017 test | 2018-2026 |
|---|---|---|
| Today exceeds | 0.71 / 0.00, 0.08 FA | 0.52 / 0.00, 0.05 FA |
| LightGBM point forecast | 0.34 / 0.00, 0.03 FA | 0.39 / 0.02, 0.02 FA |
| LightGBM interval (ACI-LW) | 0.96 / 0.86, 1.34 FA | 0.82 / 0.64, 0.95 FA |
| LightGBM probability | 0.76 / 0.25, 0.21 FA | 0.58 / 0.19, 0.11 FA |

All horizons: `tables/H_epa_warning.csv`.

### Newer deep models (Kaggle notebook 7, `python -m src.phase2.new_models`)

MAE change vs Graph WaveNet with the fixed basin graph (positive = worse), DM test Holm-corrected:

| Model | Setting | 1 day | 3 days | 7 days | Soft sensor |
|---|---|---|---|---|---|
| DLinear | 2017 test | +15.5 % (p < 0.001) | +5.8 % (p < 0.001) | +3.7 % (p = 0.058) | +5.0 % (p = 0.003) |
| DLinear | 2018-2026 | +18.2 % (p < 0.001) | +5.3 % (p < 0.001) | +0.7 % (p = 0.655) | +8.7 % (p < 0.001) |
| PatchTST | 2017 test | +3.8 % (p < 0.001) | +2.9 % (p = 0.002) | +2.4 % (p = 0.263) | -3.9 % (p < 0.001) |
| PatchTST | 2018-2026 | +4.6 % (p < 0.001) | +2.3 % (p < 0.001) | +0.6 % (p = 1.000) | +0.5 % (p = 0.278) |
| iTransformer | 2017 test | +4.4 % (p < 0.001) | +2.7 % (p = 0.006) | +2.7 % (p = 0.212) | +5.1 % (p < 0.001) |
| iTransformer | 2018-2026 | +3.9 % (p < 0.001) | +1.7 % (p < 0.001) | +0.2 % (p = 1.000) | +4.7 % (p < 0.001) |
| AGCRN | 2017 test | +6.1 % (p < 0.001) | +4.5 % (p < 0.001) | +14.7 % (p < 0.001) | +0.7 % (p = 0.330) |
| AGCRN | 2018-2026 | +8.2 % (p < 0.001) | +12.4 % (p < 0.001) | +10.8 % (p < 0.001) | +4.6 % (p < 0.001) |
| GraphWaveNet-basin-fixed+Q | 2017 test | -0.7 % (p = 0.051) | +2.3 % (p = 0.044) | -0.7 % (p = 0.559) | -6.6 % (p < 0.001) |
| GraphWaveNet-basin-fixed+Q | 2018-2026 | -1.4 % (p < 0.001) | +1.7 % (p < 0.001) | -0.2 % (p = 1.000) | +2.1 % (p < 0.001) |

The best newer model is also compared with LightGBM (lags) in the same table.

