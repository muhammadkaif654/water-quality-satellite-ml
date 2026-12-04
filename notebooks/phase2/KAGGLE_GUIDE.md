# Running the Phase 2 GPU notebooks on Kaggle

Two notebooks need a GPU. Everything else in Phase 2 (leakage audit, LightGBM/Ridge/ensemble baselines, conformal intervals, statistics, figures) runs on a normal laptop with `python -m src.phase2.<script>`.

| Notebook | What it trains | GPU time (approx.) | Internet |
|---|---|---|---|
| `P2_01_deep_graph_models.ipynb` | LSTM, TCN, Graph WaveNet and two Graph WaveNet ablations, for pH 1/3/7 days ahead and the no-pH soft sensor, 3 seeds each, with a small tuning step | 1 to 2 hours | not needed |
| `P2_02_chronos_zero_shot.ipynb` | Chronos-Bolt small and base, zero-shot (no training), with forecast quantiles | 10 to 20 minutes | **On** (installs the package and downloads the model) |
| `P2_04_external_gwn.ipynb` | Graph WaveNet (basin + learned, basin only, no graph; 3 seeds) trained on 2016-17 and tested on 2018-2026 USGS data. Needs its own Kaggle dataset: upload `data/processed/uci733_usgs_2016_2026.npz` (2.7 MB; create it with `python -m src.phase2.external --export`) | 25 to 35 minutes | not needed |
| `P2_06_history_gwn.ipynb` | Graph WaveNet (basin graph) trained on 2010-2017 USGS data (three times more measured days) and tested on 2018-2026. Needs its own dataset: upload `data/processed/usgs_2010_2026.npz` (3.8 MB; `python -m src.phase2.external --export-history`) | 40 to 60 minutes | not needed |
| `P2_05_flow_graph.ipynb` | Graph WaveNet with a directed river-flow graph (links point downstream): Part 1 on the 2017 test, Part 2 on 2018-2026. Needs **both** datasets (`water-quality-uci733` and `water-quality-2016-2026`) | 30 to 40 minutes | not needed |
| `P2_03_basin_graph.ipynb` | Graph WaveNet with the real river-basin graph from USGS station locations (two variants, 3 seeds, Graph WaveNet's settings from notebook 1) | 20 to 30 minutes | not needed |
| `P2_07_new_models_discharge.ipynb` | Newer deep baselines (DLinear, PatchTST, iTransformer, AGCRN; small validation-only tuning, 3 seeds) and Graph WaveNet (basin graph) with USGS river-discharge input channels. Part 1 on the 2017 test, Part 2 on 2018-2026. Needs **both** datasets (`water-quality-uci733` and `water-quality-2016-2026`); the discharge data is embedded in the notebook | 3 to 4 hours (AGCRN is the slowest) | not needed |

Both notebooks use exactly the same data split and test days as our local scripts, so their results go straight into the main comparison table.

Suggested split: **Kaif** runs notebook 1, **Humna** runs notebook 2, each on your **own** Kaggle account (Kaggle allows one account per person; using several accounts per person breaks their rules and can get all of them banned).

---

## 1. One-time setup (each of you, about 5 minutes)

1. Sign in at <https://www.kaggle.com> with your own account.
2. **Verify your phone number**: profile picture > *Settings* > *Phone verification*. Without it, Kaggle does not allow GPU or Internet in notebooks.
3. Create the dataset that holds our data file:
   - Click **Create** (left menu) > **New Dataset**.
   - Drag in `data/raw/water_dataset.mat` from our repository (about 1 MB).
   - Title: `water-quality-uci733` (any title works). Keep it **Private**. Click **Create**.

   If you skip this step, notebooks can download the original UCI zip themselves when Internet is On.

## 2. Run a notebook

1. **Create** > **New Notebook**. In the notebook: **File** > **Import Notebook** > upload the `.ipynb` file from `notebooks/phase2/`.
2. In the right panel (**Session options** / **Settings**):
   - **Accelerator**: `GPU T4 x2` or `GPU P100` (either is fine; P100 is often a bit faster for this size).
   - **Internet**: `On` for the Chronos notebook. Notebook 1 works with it Off.
3. Click **Add Input** (right panel) > **Your Work** > **Datasets** > select `water-quality-uci733`.
4. Optional quick test (2 to 3 minutes): in the *Settings* cell set `QUICK = True` and click **Run All**. If all cells finish without errors, set `QUICK = False` again.
5. Click **Save Version** (top right) > **Save & Run All (Commit)** > **Save**. This runs the whole notebook in the background; you can close the browser. A commit run can last up to 12 hours.
6. When the version finishes, open it (**View Active Events** or the notebook's *Versions* list) > **Output** tab > download the zip:
   - notebook 1: `phase2_deep_results.zip`
   - notebook 2: `phase2_chronos_results.zip`

## 3. Bring the results back to the repository

Unzip into these folders (create them if needed) and tell Claude, who will merge them into the Phase 2 tables and figures:

```
results/phase2/kaggle/deep/        <- contents of phase2_deep_results.zip
results/phase2/kaggle/chronos/     <- contents of phase2_chronos_results.zip
results/phase2/kaggle/deep_basin/  <- contents of phase2_basin_graph_results.zip
results/phase2/kaggle/external/    <- contents of phase2_external_gwn_results.zip
results/phase2/kaggle/flow/        <- contents of phase2_flow_graph_results.zip
results/phase2/kaggle/history/     <- contents of phase2_history_gwn_results.zip
results/phase2/kaggle/new_models/  <- contents of phase2_new_models_results.zip
```

Files you will get:

| File | Contents |
|---|---|
| `deep_runs.csv` | one row per task x model x seed: test MAE, RMSE, R², epochs, best validation MAE, run time |
| `deep_summary.csv` | mean over seeds and skill compared with persistence |
| `deep_predictions.csv.gz` | every validation and test prediction (used later for conformal intervals and spike warnings) |
| `deep_tuning.csv`, `deep_best_configs.json` | the tuning grid results and the chosen settings per model |
| `chronos_summary.csv`, `chronos_predictions.csv.gz` | Chronos metrics, 90 % interval coverage and all quantile forecasts |

## 4. Using your 30 GPU hours a week well

- Always do the `QUICK = True` test first; a failed 2-hour run wastes 2 hours.
- Stop interactive sessions you are not using (the power button at the top); an idle GPU session still counts against your hours.
- Commit runs (step 5) are the cheapest way to run: no idle time.
- Notebook 1 with `TUNE = False` takes about half the time if you are short on hours; the defaults are reasonable.

## 5. If something goes wrong

| Problem | Fix |
|---|---|
| `device: cpu` / "WARNING: no GPU" | Accelerator is set to None. Set a GPU in the right panel and restart the session. |
| `pip install` fails or the model will not download (notebook 2) | Internet is Off, or your phone is not verified. |
| `FileNotFoundError` / `IndexError` when looking for `water_dataset.mat` | The dataset was not added (step 2.3), and Internet is Off so the UCI fallback could not run. |
| CUDA out of memory | Very unlikely at this size. Set `SIZES[...]` to `"small"` or reduce `batch` in `train(...)`. |
| A run is much slower than expected | Check that the GPU is actually in use (the first cell prints its name). |

Do not edit the `%%writefile` cells. They are copies of `src/phase2/data.py`, `evaluation.py` and `deep.py`. If the code changes, Claude regenerates the notebooks with `python -m src.phase2.make_notebooks`, so the Kaggle code always matches the repository.
