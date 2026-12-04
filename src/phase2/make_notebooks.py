"""Build the Kaggle notebooks in notebooks/phase2/ from the Phase 2 source files.

The notebooks embed src/phase2/data.py, evaluation.py and deep.py with %%writefile, so the
code that runs on Kaggle is exactly the code in this repository. Re-run after editing them:

    python -m src.phase2.make_notebooks
"""
from __future__ import annotations

import json

import nbformat as nbf
import pandas as pd

from src.utils import ROOT

SRC = ROOT / "src" / "phase2"
OUT = ROOT / "notebooks" / "phase2"

FIND_DATA = r'''import glob, os, sys, time, json, zipfile, urllib.request
import numpy as np, pandas as pd, torch

# 1) the dataset you attached with "Add Input" (any folder under /kaggle/input)
hits = glob.glob("/kaggle/input/**/water_dataset.mat", recursive=True) + glob.glob("**/water_dataset.mat", recursive=True)
if hits:
    DATA = hits[0]
else:
    # 2) fallback: download the original UCI zip (needs Internet = On in the notebook settings)
    url = "https://archive.ics.uci.edu/static/public/733/water+quality+prediction-1.zip"
    urllib.request.urlretrieve(url, "uci733.zip")
    zipfile.ZipFile("uci733.zip").extractall("uci733")
    DATA = glob.glob("uci733/**/water_dataset.mat", recursive=True)[0]
print("dataset:", DATA)

OUT_DIR = "/kaggle/working/results" if os.path.isdir("/kaggle/working") else "results_kaggle"
os.makedirs(OUT_DIR, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "")
if DEVICE == "cpu":
    print("WARNING: no GPU. In the right panel set Settings > Accelerator > GPU T4 x2 (or P100).")'''

ZIP_RESULTS = r'''import shutil
archive = shutil.make_archive("/kaggle/working/{name}" if os.path.isdir("/kaggle/working") else "{name}",
                              "zip", OUT_DIR)
print("Download this file from the Output panel:", archive)'''


def _station_csv() -> str:
    """The 37 stations (dataset order) with coordinates and river basin, from data/station_coords.csv."""
    st = pd.read_csv(ROOT / "data" / "station_coords.csv", dtype={"basin": str})
    st = st.rename(columns={"drainage_area_sqmi": "area"})
    return st[["station_index", "station_id", "lat", "lon", "basin", "area"]].to_csv(index=False, float_format="%.6f")


def _gwn_config() -> dict:
    """Graph WaveNet's settings chosen by the tuner in Kaggle run 1 (reused unchanged for the basin graph)."""
    f = ROOT / "results" / "phase2" / "kaggle" / "deep" / "deep_best_configs.json"
    return json.load(open(f))["GraphWaveNet"] if f.exists() else {"lr": 1e-3, "lookback": 30, "size": "base"}


def model_code(variant: str) -> str:
    if variant in ("basin", "flow"):
        return ('TUNE = False                   # no tuning: reuse Graph WaveNet\'s settings from notebook 1\n'
                f'MODELS = ["GraphWaveNet-{variant}", "GraphWaveNet-{variant}-fixed"]\n'
                f'DEFAULT = {_gwn_config()!r}')
    return ('TUNE = True                    # small validation-only search per model on the 1-day task\n'
            'MODELS = ["LSTM", "TCN", "GraphWaveNet", "GraphWaveNet-adaptive-only", "GraphWaveNet-no-graph"]\n'
            'DEFAULT = {"lr": 1e-3, "lookback": 30, "size": "base"}')


def graph_code(variant: str) -> str:
    if variant == "basin":
        return ('# Basin-aware distance graph: each station\'s 5 nearest stations IN THE SAME RIVER BASIN\n'
                '# (USGS coordinates and hydrologic units; see src/phase2/graph.py and data/station_coords.csv).\n'
                'import io\n'
                'STATIONS = pd.read_csv(io.StringIO("""' + _station_csv() + '"""), dtype={"basin": str})\n'
                'assert (STATIONS["station_id"].to_numpy() == cube.station_ids).all(), "station order differs"\n'
                'A = distance_adjacency(STATIONS["lat"].to_numpy(), STATIONS["lon"].to_numpy(),\n'
                '                       STATIONS["basin"].to_numpy(), k=5)\n'
                'GRAPH = "basin-aware distance graph"')
    if variant == "flow":
        return ('# Directed river-flow graph: the basin-aware distance graph with every link pointing downstream\n'
                '# (smaller to larger drainage area); tidal stations without a drainage area keep two-way links.\n'
                'import io\n'
                'STATIONS = pd.read_csv(io.StringIO("""' + _station_csv() + '"""), dtype={"basin": str})\n'
                'assert (STATIONS["station_id"].to_numpy() == cube.station_ids).all(), "station order differs"\n'
                'A = flow_adjacency(STATIONS["lat"].to_numpy(), STATIONS["lon"].to_numpy(),\n'
                '                   STATIONS["basin"].to_numpy(), STATIONS["area"].to_numpy(), k=5)\n'
                'GRAPH = "directed river-flow graph"')
    return ('# Physical graph: stations in the same water system (the dataset\'s location_group).\n'
            'A = group_adjacency(cube.groups)\n'
            'GRAPH = "water-system groups"')


ZIP_NAME = {"main": "phase2_deep_results", "basin": "phase2_basin_graph_results", "flow": "phase2_flow_graph_results",
            "history": "phase2_history_gwn_results"}

BASIN_INTRO = r"""# Phase 2, notebook 3: Graph WaveNet with a real river-basin graph (Group 31)

Notebook 1 gave Graph WaveNet a graph linking every station in the same "water system" of the dataset.
Almost half of those links join stations in **different river basins**, where water cannot flow between them.
This notebook builds the graph from the **real USGS station locations and river basins**: each station is linked
to its 5 nearest stations in the same basin, weighted by distance.

It trains two models with exactly the settings Graph WaveNet used in notebook 1 (no new tuning):
* **GraphWaveNet-basin**: basin graph + learned (adaptive) graph;
* **GraphWaveNet-basin-fixed**: basin graph only (is physical knowledge alone enough?).

**Before you run:** Accelerator **GPU T4 x2**; Add Input > the dataset with `water_dataset.mat`; Internet not needed.
Test with `QUICK = True` first. Expected GPU time: about 20 to 30 minutes. Then download
`phase2_basin_graph_results.zip` from Output > `/kaggle/working` **before** stopping the session."""


def writefile(name: str, path) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(f"%%writefile {name}\n" + path.read_text(encoding="utf-8"))


def deep_notebook(variant: str = "main") -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    c = nb.cells
    c.append(nbf.v4.new_markdown_cell(BASIN_INTRO if variant == "basin" else r"""# Phase 2, notebook 1: deep and graph models for pH (Group 31)

Trains **LSTM, TCN and Graph WaveNet** (plus two Graph WaveNet ablations) for

* **Task B, forecasting**: pH 1, 3 and 7 days ahead from the past 14 or 30 days (all sensors and past pH);
* **Task C, soft sensor**: today's pH from conductance, dissolved oxygen and temperature only (no pH at all).

Same data, same split and same test days as the CPU baselines in `src/phase2/baselines.py`, so all results go into one table.

**Before you run** (full steps in `notebooks/phase2/KAGGLE_GUIDE.md`):
1. Settings (right panel) > Accelerator > **GPU T4 x2** or **P100**.
2. Add Input > your dataset that contains `water_dataset.mat`.
3. Use **Save Version > Save & Run All (Commit)** so it runs in the background, then download `phase2_deep_results.zip` from the Output tab.

Expected GPU time: about 1 to 2 hours with tuning on (`TUNE = True`), about 30 to 45 minutes without it."""))
    c.append(nbf.v4.new_code_cell(FIND_DATA))
    c.append(nbf.v4.new_markdown_cell("### Project code (copied from `src/phase2/`; do not edit here)"))
    c.append(writefile("p2_data.py", SRC / "data.py"))
    c.append(writefile("p2_eval.py", SRC / "evaluation.py"))
    c.append(writefile("p2_deep.py", SRC / "deep.py"))
    c.append(nbf.v4.new_markdown_cell("### Settings"))
    c.append(nbf.v4.new_code_cell(r'''import importlib, p2_data, p2_eval, p2_deep
for m in (p2_data, p2_eval, p2_deep):
    importlib.reload(m)
from p2_data import load_cube, make_windows, NON_PH_COLS
from p2_eval import metrics, skill
from p2_deep import (build_model, group_adjacency, distance_adjacency, flow_adjacency, transition_supports,
                     prepare, train, predict, set_seed)

QUICK = False                  # True = 3 epochs per run, only to test that everything works
''' + model_code(variant) + r'''
SEEDS = [42, 43, 44]
TASKS = {"B_h1": 1, "B_h3": 3, "B_h7": 7, "C_soft": 0}      # name -> horizon (0 = soft sensor)
SIZES = {   # "small" / "base" network widths tried by the tuner
    "LSTM": {"small": dict(hidden=32), "base": dict(hidden=64)},
    "TCN": {"small": dict(channels=32), "base": dict(channels=64)},
    "GraphWaveNet": {"small": dict(residual_ch=16, dilation_ch=16, skip_ch=64, end_ch=128),
                     "base": dict(residual_ch=32, dilation_ch=32, skip_ch=128, end_ch=256)},
}
for name in ("GraphWaveNet-adaptive-only", "GraphWaveNet-no-graph", "GraphWaveNet-basin",
             "GraphWaveNet-basin-fixed", "GraphWaveNet-flow", "GraphWaveNet-flow-fixed"):
    SIZES[name] = SIZES["GraphWaveNet"]
GRID = [{"lr": lr, "lookback": lb, "size": sz} for lr in (1e-3, 3e-4) for lb in (14, 30) for sz in ("small", "base")]
EPOCHS, PATIENCE = (3, 2) if QUICK else (300, 30)

cube = load_cube(DATA)
''' + graph_code(variant) + r'''
SUPPORTS = transition_supports(A)
print("graph:", GRAPH, "| edges:", int((A > 0).sum()))'''))
    c.append(nbf.v4.new_markdown_cell("### One training run"))
    c.append(nbf.v4.new_code_cell(r'''_cache = {}

def data_for(horizon, lookback):
    key = (horizon, lookback)
    if key not in _cache:
        if horizon == 0:   # soft sensor: no pH channel, predict pH directly
            w = make_windows(cube, 0, lookback, NON_PH_COLS, ph_history=False)
            _cache[key] = prepare(w, residual=False, ph_channel=None)
        else:              # forecast: all 11 sensors + past daily pH, predict the change from today
            w = make_windows(cube, horizon, lookback, list(range(11)), ph_history=True)
            _cache[key] = prepare(w, residual=True, ph_channel=11)
    return _cache[key]

def run(model_name, horizon, cfg, seed, verbose=False):
    d = data_for(horizon, cfg["lookback"])
    set_seed(seed)
    model = build_model(model_name, d["x"].shape[-1], cube.N, supports=SUPPORTS, **SIZES[model_name][cfg["size"]])
    model, info = train(model, d, DEVICE, lr=cfg["lr"], max_epochs=EPOCHS, patience=PATIENCE, verbose=verbose)
    out = {}
    for part in ("val", "test"):
        idx = np.flatnonzero(d[part])
        p = predict(model, d, idx, DEVICE)
        days = np.repeat(d["target_day"][idx], cube.N)
        out[part] = pd.DataFrame({"target_day": days, "station": np.tile(np.arange(cube.N), len(idx)),
                                  "y": d["y"][idx].ravel(), "pred": p.ravel()})
    return out, info'''))
    c.append(nbf.v4.new_markdown_cell("### Tuning (validation days only; the test period is never used)"))
    c.append(nbf.v4.new_code_cell(r'''best_cfg, tune_rows = {}, []
for m in MODELS:
    if not TUNE:
        best_cfg[m] = DEFAULT
        continue
    for cfg in GRID:
        _, info = run(m, 1, cfg, SEEDS[0])
        tune_rows.append({"model": m, **cfg, "val_MAE": info["best_val_MAE"], "epochs": info["epochs"]})
        print(f"{m:28s} {cfg}  val MAE {info['best_val_MAE']:.5f}  ({info['seconds']:.0f}s)")
    t = pd.DataFrame([r for r in tune_rows if r["model"] == m])
    b = t.loc[t["val_MAE"].idxmin()]
    best_cfg[m] = {"lr": float(b["lr"]), "lookback": int(b["lookback"]), "size": b["size"]}
    print("  -> chosen:", best_cfg[m])
pd.DataFrame(tune_rows).to_csv(f"{OUT_DIR}/deep_tuning.csv", index=False)
json.dump(best_cfg, open(f"{OUT_DIR}/deep_best_configs.json", "w"), indent=1)'''))
    c.append(nbf.v4.new_markdown_cell("### Final runs: every task x model x seed"))
    c.append(nbf.v4.new_code_cell(r'''rows, preds = [], []
for task, h in TASKS.items():
    for m in MODELS:
        for seed in SEEDS:
            out, info = run(m, h, best_cfg[m], seed)
            te = out["test"]
            r = {"task": task, "horizon": h, "model": m, "seed": seed, **best_cfg[m],
                 "epochs": info["epochs"], "best_val_MAE": info["best_val_MAE"], "seconds": info["seconds"],
                 **metrics(te["y"], te["pred"])}
            rows.append(r)
            for part, df in out.items():
                preds.append(df.assign(task=task, model=m, seed=seed, part=part))
            print(f"{task:7s} {m:28s} seed {seed}  test MAE {r['MAE']:.5f}  R2 {r['R2']:.3f}  ({info['seconds']:.0f}s)")
        pd.DataFrame(rows).to_csv(f"{OUT_DIR}/deep_runs.csv", index=False)     # saved as we go
pd.concat(preds).to_csv(f"{OUT_DIR}/deep_predictions.csv.gz", index=False, float_format="%.6f")'''))
    c.append(nbf.v4.new_markdown_cell("### Summary (mean over seeds; skill = % better than persistence)"))
    c.append(nbf.v4.new_code_cell(r'''runs = pd.DataFrame(rows)
summary = runs.groupby(["task", "model"]).agg(MAE=("MAE", "mean"), MAE_sd=("MAE", "std"),
                                               RMSE=("RMSE", "mean"), R2=("R2", "mean")).reset_index()
pers = {}
for task, h in TASKS.items():
    if h > 0:
        test_days = np.arange(cube.n_train, cube.T)
        pers[task] = metrics(cube.y[test_days].ravel(), cube.y[test_days - h].ravel())["MAE"]
summary["persistence_MAE"] = summary["task"].map(pers)
summary["skill_vs_persistence_pct"] = 100 * (1 - summary["MAE"] / summary["persistence_MAE"])
summary.to_csv(f"{OUT_DIR}/deep_summary.csv", index=False)
summary.round(5)'''))
    c.append(nbf.v4.new_code_cell(ZIP_RESULTS.replace("{name}", ZIP_NAME[variant])))
    return nb


def chronos_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    c = nb.cells
    c.append(nbf.v4.new_markdown_cell(r"""# Phase 2, notebook 2: Chronos zero-shot pH forecasts (Group 31)

**Chronos-Bolt** (Amazon, pre-trained on about 100 billion time-series points) forecasts each station's daily pH
**without any training on our data**. For every test day and horizon (1, 3, 7 days) it sees only the pH history
up to the forecast origin, exactly like the persistence baseline. It also gives 10-90 % quantiles (an 80 % range), which we compare with
our conformal intervals at the same level.

**Before you run:** Settings > Accelerator > **GPU T4 x2** or **P100**; Settings > **Internet On** (to install
`chronos-forecasting` and download the model); Add Input > the dataset with `water_dataset.mat`.
Expected GPU time: about 10 to 20 minutes."""))
    c.append(nbf.v4.new_code_cell("!pip install -q \"chronos-forecasting>=1.5\""))
    c.append(nbf.v4.new_code_cell(FIND_DATA))
    c.append(writefile("p2_data.py", SRC / "data.py"))
    c.append(writefile("p2_eval.py", SRC / "evaluation.py"))
    c.append(nbf.v4.new_code_cell(r'''from chronos import BaseChronosPipeline
from p2_data import load_cube
from p2_eval import metrics, skill

QUICK = False        # True = only the first 10 forecast origins, to test that everything works
MODELS = ["amazon/chronos-bolt-small", "amazon/chronos-bolt-base"]
HORIZONS = [1, 3, 7]
QUANTILES = [0.1, 0.2, 0.5, 0.8, 0.9]      # Chronos-Bolt is trained on 0.1..0.9
cube = load_cube(DATA)
T0, T = cube.n_train, cube.T
# origins whose 1..7-day forecasts land in the test period (target days 423..704)
origins = np.arange(T0 - max(HORIZONS), T - 1)
if QUICK:
    origins = origins[:10]'''))
    c.append(nbf.v4.new_code_cell(r'''rows, preds = [], []
for name in MODELS:
    pipe = BaseChronosPipeline.from_pretrained(name, device_map=DEVICE, torch_dtype=torch.float32)
    t0 = time.time()
    q_all = np.zeros((len(origins), cube.N, max(HORIZONS), len(QUANTILES)), np.float32)
    for i, t in enumerate(origins):
        ctx = torch.tensor(cube.y[: t + 1].T, dtype=torch.float32)          # (37 stations, t+1 days)
        q, _ = pipe.predict_quantiles(ctx, prediction_length=max(HORIZONS), quantile_levels=QUANTILES)
        q_all[i] = q.float().cpu().numpy()
    print(f"{name}: {time.time() - t0:.0f}s")
    short = name.split("/")[-1]
    for h in HORIZONS:
        keep = (origins + h >= T0) & (origins + h < T)
        o = origins[keep]
        qh = q_all[keep, :, h - 1, :]                                        # (S, N, Q)
        y = cube.y[o + h]
        df = pd.DataFrame({"target_day": np.repeat(o + h, cube.N), "station": np.tile(np.arange(cube.N), len(o)),
                           "y": y.ravel()})
        for j, ql in enumerate(QUANTILES):
            df[f"q{ql:g}"] = qh[:, :, j].ravel()
        df["pred"] = df["q0.5"]
        preds.append(df.assign(task=f"B_h{h}", model=short))
        pers = metrics(y.ravel(), cube.y[o].ravel())["MAE"]
        m = metrics(df["y"], df["pred"])
        cover = float(((df["y"] >= df["q0.1"]) & (df["y"] <= df["q0.9"])).mean())
        rows.append({"task": f"B_h{h}", "model": short, **m, "persistence_MAE": pers,
                     "skill_vs_persistence_pct": skill(m["MAE"], pers), "coverage_80": cover,
                     "width_80": float((df["q0.9"] - df["q0.1"]).mean())})
        print(rows[-1])
pd.DataFrame(rows).to_csv(f"{OUT_DIR}/chronos_summary.csv", index=False)
pd.concat(preds).to_csv(f"{OUT_DIR}/chronos_predictions.csv.gz", index=False, float_format="%.6f")
pd.DataFrame(rows).round(5)'''))
    c.append(nbf.v4.new_code_cell(ZIP_RESULTS.replace("{name}", "phase2_chronos_results")))
    return nb


EXTERNAL_INTRO = r"""# Phase 2, notebook 4: Graph WaveNet on 2018-2026 (external validation, Group 31)

Trains Graph WaveNet **only on the 705 days of UCI 733 (2016-2017)** and tests it, unchanged, on the original USGS
records of the same 37 stations from **2 January 2018 to 24 November 2026** (about 116,000 station-days), converted
into the dataset's exact scale (`python -m src.phase2.external --export`, checked against the original test days).

Models (Graph WaveNet's settings from notebook 1, no new tuning): basin graph + learned graph, basin graph only,
and no graph. 3 seeds each; results are averaged over seeds. Missing days in the inputs are filled with the last
observed value; scores use only days whose target (and, for forecasts, today's pH) was really observed, the same
rule as the LightGBM external test, so the two can be compared row by row.

**Before you run:** upload `data/processed/uci733_usgs_2016_2026.npz` as a Kaggle dataset and add it with
Add Input. Accelerator **GPU T4 x2**; Internet not needed. Test with `QUICK = True` first.
Expected GPU time: about 25 to 35 minutes. Then download `phase2_external_gwn_results.zip` from
Output > `/kaggle/working` **before** stopping the session."""

FIND_EXTERNAL = r'''import glob, os, sys, time, json
import numpy as np, pandas as pd, torch

hits = glob.glob("/kaggle/input/**/{NPZ}", recursive=True) + glob.glob("**/{NPZ}", recursive=True)
assert hits, "Add the Kaggle dataset that contains {NPZ} (Add Input > Your Work > Datasets)"
DATA = hits[0]
print("data:", DATA)
OUT_DIR = "/kaggle/working/results" if os.path.isdir("/kaggle/working") else "results_kaggle"
os.makedirs(OUT_DIR, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "")
if DEVICE == "cpu":
    print("WARNING: no GPU. In the right panel set Settings > Accelerator > GPU T4 x2.")'''


def external_notebook(variant: str = "basin", intro: str | None = None) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    c = nb.cells
    models = {"basin": '["GraphWaveNet-basin", "GraphWaveNet-basin-fixed", "GraphWaveNet-no-graph"]',
              "flow": '["GraphWaveNet-flow", "GraphWaveNet-flow-fixed"]',
              "history": '["GraphWaveNet-basin-fixed"]'}[variant]
    npz = "usgs_2010_2026.npz" if variant == "history" else "uci733_usgs_2016_2026.npz"
    label = " 2010-2017" if variant == "history" else ""
    c.append(nbf.v4.new_markdown_cell(intro or EXTERNAL_INTRO))
    c.append(nbf.v4.new_code_cell(FIND_EXTERNAL.replace("{NPZ}", npz)))
    c.append(nbf.v4.new_markdown_cell("### Project code (copied from `src/phase2/`; do not edit here)"))
    c.append(writefile("p2_data.py", SRC / "data.py"))
    c.append(writefile("p2_eval.py", SRC / "evaluation.py"))
    c.append(writefile("p2_deep.py", SRC / "deep.py"))
    c.append(nbf.v4.new_markdown_cell("### Settings and data"))
    c.append(nbf.v4.new_code_cell(r'''import importlib, p2_data, p2_eval, p2_deep
for m in (p2_data, p2_eval, p2_deep):
    importlib.reload(m)
from p2_data import Cube, make_windows, NON_PH_COLS
from p2_eval import metrics, skill
from p2_deep import build_model, distance_adjacency, flow_adjacency, transition_supports, prepare, train, predict, set_seed

QUICK = False                  # True = 3 epochs, 1 seed, 1 model and a short test period: only to test the notebook
SEEDS = [42] if QUICK else [42, 43, 44]
TASKS = {"B_h1": 1, "B_h3": 3, "B_h7": 7, "C_soft": 0}
MODELS = ''' + models + r'''
MODELS = MODELS[:1] if QUICK else MODELS
CFG = ''' + repr(_gwn_config()) + r'''
SIZE = (dict(residual_ch=32, dilation_ch=32, skip_ch=128, end_ch=256) if CFG["size"] == "base"
        else dict(residual_ch=16, dilation_ch=16, skip_ch=64, end_ch=128))
EPOCHS, PATIENCE = (3, 2) if QUICK else (300, 30)

z = np.load(DATA)
X_raw, y_raw = z["X"].astype(np.float32), z["y"].astype(np.float32)
dates, T0 = pd.DatetimeIndex(z["dates"]), int(z["n_train"])
OFFSET = int(z["day_offset"]) if "day_offset" in z.files else 0   # days before 2016-01-28 (UCI day 0)
LABEL = "''' + label + r'''"                      # added to model names in the outputs
if QUICK:                                  # last 400 training days and 60 test days, just to check that it runs
    S0 = max(0, T0 - 400)
    X_raw, y_raw, dates = X_raw[S0:T0 + 60], y_raw[S0:T0 + 60], dates[S0:T0 + 60]
    T0, OFFSET = T0 - S0, OFFSET - S0

def fill(a):
    """Missing inputs: last observed value of that station and channel, else its training-period mean."""
    shp = a.shape
    flat = np.array(pd.DataFrame(a.reshape(shp[0], -1)).ffill().to_numpy(), dtype=np.float32)   # writable copy
    mean = np.nanmean(a.reshape(shp[0], -1)[:T0], axis=0)
    r, k = np.where(np.isnan(flat))
    flat[r, k] = mean[k]
    return flat.reshape(shp).astype(np.float32)

cube = Cube(fill(X_raw), fill(y_raw), z["station_ids"], z["groups"], dates, n_train=T0)
print(f"{cube.T} days, training days {T0} (until {dates[T0 - 1].date()}), test until {dates[-1].date()}; "
      f"missing inputs filled: {np.isnan(X_raw[T0:]).mean():.1%}, missing targets: {np.isnan(y_raw[T0:]).mean():.1%}")
''' + graph_code("flow" if variant == "flow" else "basin") + r'''
SUPPORTS = transition_supports(A)
print("graph:", GRAPH, "| edges:", int((A > 0).sum()))'''))
    c.append(nbf.v4.new_markdown_cell("### Training and prediction"))
    c.append(nbf.v4.new_code_cell(r'''_cache = {}

def data_for(h):
    if h not in _cache:
        if h == 0:
            w = make_windows(cube, 0, CFG["lookback"], NON_PH_COLS, ph_history=False, val_days=60)
        else:
            w = make_windows(cube, h, CFG["lookback"], list(range(11)), ph_history=True, val_days=60)
        w["y"] = y_raw[w["target_day"]]        # real targets: unmeasured days are skipped by the loss
        _cache[h] = prepare(w, residual=h > 0, ph_channel=11 if h > 0 else None)
    return _cache[h]

def frame(d, part, pred, h):
    """Rows for one part (val/test): target day, station, raw observed target, raw pH on the forecast day."""
    idx = np.flatnonzero(d[part])
    td = d["target_day"][idx]
    return pd.DataFrame({"target_day": np.repeat(td - OFFSET, cube.N), "station": np.tile(np.arange(cube.N), len(idx)),
                         "y": y_raw[td].ravel(), "y_origin": (y_raw[td - h].ravel() if h > 0 else np.nan),
                         "pred": pred.ravel()})

def scored(df, h):
    ok = df["y"].notna() & (df["y_origin"].notna() if h > 0 else True)
    return df[ok]

runs, preds = [], []
for task, h in TASKS.items():
    d = data_for(h)
    for m in MODELS:
        acc = {"val": [], "test": []}
        for seed in SEEDS:
            set_seed(seed)
            model = build_model(m, d["x"].shape[-1], cube.N, supports=SUPPORTS, **SIZE)
            model, info = train(model, d, DEVICE, lr=CFG["lr"], max_epochs=EPOCHS, patience=PATIENCE, verbose=False)
            for part in acc:
                acc[part].append(predict(model, d, np.flatnonzero(d[part]), DEVICE))
            te = scored(frame(d, "test", acc["test"][-1], h), h)
            runs.append({"task": task, "model": m + LABEL, "seed": seed, "epochs": info["epochs"], "seconds": info["seconds"],
                         "best_val_MAE": info["best_val_MAE"], **metrics(te["y"], te["pred"])})
            print(f"{task:7s} {m:26s} seed {seed}  external MAE {runs[-1]['MAE']:.5f}  ({info['seconds']:.0f}s)")
        for part in acc:
            preds.append(frame(d, part, np.mean(acc[part], axis=0), h).assign(task=task, model=m + LABEL, part=part))
    pd.DataFrame(runs).to_csv(f"{OUT_DIR}/ext_runs.csv", index=False)
allp = pd.concat(preds)
allp.to_csv(f"{OUT_DIR}/ext_predictions.csv.gz", index=False, float_format="%.6f")'''))
    c.append(nbf.v4.new_markdown_cell("### Results on 2018-2026 (mean of seeds; skill = % better than persistence / station mean)"))
    c.append(nbf.v4.new_code_cell(r'''rows, by_year = [], []
for (task, m), g in allp[allp["part"] == "test"].groupby(["task", "model"]):
    h = TASKS[task]
    g = scored(g, h).copy()
    if h > 0:
        g["ref"] = g["y_origin"]
    else:
        means = pd.Series(np.nanmean(y_raw[max(OFFSET, 0):T0], axis=0))   # 2016-17 station means, as for LightGBM
        g["ref"] = g["station"].map(means)
    g["year"] = dates[g["target_day"].to_numpy() + OFFSET].year
    mm, rm = metrics(g["y"], g["pred"]), metrics(g["y"], g["ref"])
    rows.append({"task": task, "model": m, **mm, "ref_MAE": rm["MAE"], "skill_pct": skill(mm["MAE"], rm["MAE"]), "n": len(g)})
    for yr, gy in g.groupby("year"):
        a, b = metrics(gy["y"], gy["pred"])["MAE"], metrics(gy["y"], gy["ref"])["MAE"]
        by_year.append({"task": task, "model": m, "year": yr, "MAE": a, "ref_MAE": b, "skill_pct": skill(a, b), "n": len(gy)})
summary, by_year = pd.DataFrame(rows), pd.DataFrame(by_year)
summary.to_csv(f"{OUT_DIR}/ext_summary.csv", index=False)
by_year.to_csv(f"{OUT_DIR}/ext_by_year.csv", index=False)
display(summary.round(5))
by_year.pivot_table(index="year", columns=["task", "model"], values="skill_pct").round(1)'''))
    c.append(nbf.v4.new_code_cell(ZIP_RESULTS.replace("{name}", "phase2_external_gwn_results" if variant == "basin"
                                                      else ZIP_NAME[variant])))
    return nb


FLOW_INTRO = r"""# Phase 2, notebook 5: Graph WaveNet with a directed river-flow graph (Group 31)

The basin graph links nearby stations of the same river basin in both directions. Water, however, flows one way.
Here every link points **downstream**, from the station with the smaller drainage area to the one with the larger
area (tidal Savannah stations keep two-way links). Graph WaveNet's diffusion layers then pass information
downstream in one direction and upstream in the other, as the model was designed to do.

Two models, with Graph WaveNet's settings from notebook 1 (no new tuning), 3 seeds each:
**GraphWaveNet-flow** (flow graph + learned graph) and **GraphWaveNet-flow-fixed** (flow graph only).
They are tested exactly like the basin graph: **Part 1** on the 2017 test period (as notebook 3) and **Part 2** on
2018-2026 (as notebook 4).

**Before you run:** Accelerator **GPU T4 x2**; Add Input > **both** datasets: `water-quality-uci733`
(`water_dataset.mat`) and `water-quality-2016-2026` (`uci733_usgs_2016_2026.npz`). Internet not needed.
Test with `QUICK = True` in both settings cells first. Expected GPU time: about 30 to 40 minutes.
Download `phase2_flow_graph_results.zip` from Output > `/kaggle/working` **before** stopping the session."""


HISTORY_INTRO = r"""# Phase 2, notebook 6: Graph WaveNet trained on 2010-2017 (more history, Group 31)

Notebook 4 trained Graph WaveNet on the 705 days of UCI 733 (2016-2017). The USGS records go back further, so this
notebook trains the same model (basin graph, notebook 1 settings, 3 seeds) on **2010-01-01 to 2018-01-01**
(about 79,000 measured station-days, three times more) and tests it on exactly the same 2018-2026 days.
Days on which pH was not measured are skipped by the training loss (no learning from filled-in targets).
With LightGBM, more history raised the 2018-2026 skill from +7.5 % to +11 % (1 day ahead).

**Before you run:** upload `data/processed/usgs_2010_2026.npz` (3.8 MB; `python -m src.phase2.external --export-history`)
as a new Kaggle dataset (e.g. `water-quality-2010-2026`) and add it with Add Input. Accelerator **GPU T4 x2**;
Internet not needed. Test with `QUICK = True` first. Expected GPU time: about 40 to 60 minutes.
Download `phase2_history_gwn_results.zip` from Output > `/kaggle/working` **before** stopping the session."""


def flow_notebook() -> nbf.NotebookNode:
    """Part 1 = notebook 3 pipeline with the flow graph; Part 2 = notebook 4 pipeline with the flow graph."""
    part1 = deep_notebook("flow")
    part1.cells[0] = nbf.v4.new_markdown_cell(FLOW_INTRO)
    part1.cells = part1.cells[:-1]                                   # zip only once, at the very end
    part1.cells.insert(1, nbf.v4.new_markdown_cell("## Part 1: 2017 test period"))
    part2 = external_notebook("flow")
    part2.cells[0] = nbf.v4.new_markdown_cell("## Part 2: 2018-2026 (trained on all 705 days of 2016-17)")
    nb = nbf.v4.new_notebook()
    nb.cells = part1.cells + part2.cells
    return nb


def _discharge_b64() -> str:
    """log1p(daily mean discharge) for 2016-01-28 .. 2026-11-24 in dataset station order, as base64 npz text."""
    import base64
    import io

    import numpy as np

    from src.phase2.data import load_cube, usgs_site_number
    cube = load_cube(str(ROOT / "data" / "raw" / "water_dataset.mat"))
    wide = pd.read_csv(ROOT / "data" / "external" / "usgs" / "discharge_daily.csv.gz", index_col="date",
                       parse_dates=["date"])
    dates = pd.date_range(cube.dates[0], "2026-11-24", freq="D")
    Q = wide.reindex(index=dates, columns=[usgs_site_number(i) for i in cube.station_ids]).to_numpy(float)
    Q[Q < 0] = np.nan
    buf = io.BytesIO()
    np.savez_compressed(buf, logQ=np.round(np.log1p(Q), 3).astype(np.float16))
    return base64.b64encode(buf.getvalue()).decode()


NEW_INTRO = r"""# Phase 2, notebook 7: newer deep baselines and river discharge (Group 31)

Two questions a reviewer would ask, answered with the same data, split, seeds and scoring as notebooks 1-4:

1. **Do newer forecasting networks beat Graph WaveNet and LightGBM?** DLinear (Zeng et al., 2023), PatchTST
   (Nie et al., 2023), iTransformer (Liu et al., 2024) and AGCRN (Bai et al., 2020, a learned-graph recurrent
   network). Each gets the same small validation-only search as notebook 1 (learning rate x lookback x size, on the
   1-day task), then 3 seeds per task.
2. **Does river discharge help a graph model?** Graph WaveNet with the basin graph (notebook 3 settings, no new
   tuning) plus two input channels: log daily mean discharge from USGS (27 of 37 stations have a flow gauge; missing
   days carry the last value) and a gauge indicator. Compare with GraphWaveNet-basin-fixed from notebooks 3 and 4.

**Part 1** tests on the 2017 test period, **Part 2** trains on all 705 days of 2016-17 and tests on 2018-2026.
The discharge record is embedded in this notebook (no extra upload).

**Before you run:** Accelerator **GPU T4 x2**; Add Input > **both** datasets: `water-quality-uci733`
(`water_dataset.mat`) and `water-quality-2016-2026` (`uci733_usgs_2016_2026.npz`). Internet not needed.
Test with `QUICK = True` first (both settings cells). Expected GPU time: about 2 to 3 hours, so use
**Save Version > Save & Run All (Commit)**. Then download `phase2_new_models_results.zip` from the Output tab."""

Q_CODE = r'''import base64, io
Q_START = pd.Timestamp("2016-01-28")                 # UCI day 0
LQ_ALL = np.load(io.BytesIO(base64.b64decode(Q_B64)))["logQ"].astype(np.float32)   # (days, 37) log1p(cfs)

def q_channels(dates, T0):
    """Two input channels: log discharge (last known value, else the station's training mean, else the overall
    training mean for stations without a gauge) and a 0/1 gauge indicator. Uses only past or training values."""
    idx = (pd.DatetimeIndex(dates) - Q_START).days.to_numpy()
    LQ = np.full((len(idx), LQ_ALL.shape[1]), np.nan, np.float32)
    ok = (idx >= 0) & (idx < len(LQ_ALL))
    LQ[ok] = LQ_ALL[idx[ok]]
    gauged = np.isfinite(LQ[:T0]).any(axis=0)
    filled = np.array(pd.DataFrame(LQ).ffill().to_numpy(), dtype=np.float32)   # writable copy
    with np.errstate(all="ignore"):
        st_mean = np.nanmean(LQ[:T0], axis=0)
    st_mean = np.where(np.isfinite(st_mean), st_mean, np.nanmean(LQ[:T0]))
    r, k = np.where(np.isnan(filled))
    filled[r, k] = st_mean[k]
    ind = np.repeat(gauged[None, :].astype(np.float32), len(idx), axis=0)
    print(f"discharge: {gauged.sum()} gauged stations, observed station-days {np.isfinite(LQ).mean():.1%}")
    return np.stack([filled, ind], axis=2)'''


def new_models_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    c = nb.cells
    sizes = ('SIZES = {"DLinear": {"small": {}, "base": {}},\n'
             '         "PatchTST": {"small": dict(d_model=32), "base": dict(d_model=64)},\n'
             '         "iTransformer": {"small": dict(d_model=32), "base": dict(d_model=64)},\n'
             '         "AGCRN": {"small": dict(hidden=32), "base": dict(hidden=64)},\n'
             '         "GraphWaveNet-basin-fixed": {"small": dict(residual_ch=16, dilation_ch=16, skip_ch=64, end_ch=128),\n'
             '                                      "base": dict(residual_ch=32, dilation_ch=32, skip_ch=128, end_ch=256)}}')
    c.append(nbf.v4.new_markdown_cell(NEW_INTRO))
    c.append(nbf.v4.new_markdown_cell("## Part 1: 2017 test period"))
    c.append(nbf.v4.new_code_cell(FIND_DATA))
    c.append(nbf.v4.new_markdown_cell("### Project code (copied from `src/phase2/`; do not edit here)"))
    c.append(writefile("p2_data.py", SRC / "data.py"))
    c.append(writefile("p2_eval.py", SRC / "evaluation.py"))
    c.append(writefile("p2_deep.py", SRC / "deep.py"))
    c.append(nbf.v4.new_markdown_cell("### River discharge (USGS 00060, log1p of cubic feet per second; built by "
                                      "`src/phase2/discharge.py`)"))
    c.append(nbf.v4.new_code_cell(f'Q_B64 = "{_discharge_b64()}"'))
    c.append(nbf.v4.new_markdown_cell("### Settings"))
    c.append(nbf.v4.new_code_cell(r'''import importlib, p2_data, p2_eval, p2_deep
for m in (p2_data, p2_eval, p2_deep):
    importlib.reload(m)
from p2_data import Cube, load_cube, make_windows, NON_PH_COLS
from p2_eval import metrics, skill
from p2_deep import build_model, distance_adjacency, transition_supports, prepare, train, predict, set_seed

QUICK = False                  # True = 3 epochs, 1 seed, 2 grid points: only to test that everything works
SEEDS = [42] if QUICK else [42, 43, 44]
TASKS = {"B_h1": 1, "B_h3": 3, "B_h7": 7, "C_soft": 0}
NEW = ["DLinear", "PatchTST", "iTransformer", "AGCRN"]
MODELS = NEW + ["GraphWaveNet-basin-fixed+Q"]
''' + sizes + r'''
GRID = [{"lr": lr, "lookback": lb, "size": sz} for lr in (1e-3, 3e-4) for lb in (14, 30) for sz in ("small", "base")]
GRID = GRID[:2] if QUICK else GRID
GWN_CFG = ''' + repr(_gwn_config()) + r'''
EPOCHS, PATIENCE = (3, 2) if QUICK else (300, 30)
''' + Q_CODE + r'''

cube = load_cube(DATA)
cube = Cube(np.concatenate([cube.X, q_channels(cube.dates, cube.n_train)], axis=2), cube.y, cube.station_ids,
            cube.groups, cube.dates, n_train=cube.n_train)
''' + graph_code("basin") + r'''
SUPPORTS = transition_supports(A)
print("graph:", GRAPH, "| edges:", int((A > 0).sum()))

def columns(h, q):
    """Input channels: sensors (all 11 for forecasts, non-pH only for the soft sensor), plus discharge if q."""
    cols = list(range(11)) if h > 0 else list(NON_PH_COLS)
    return cols + ([11, 12] if q else [])

def make_net(m, n_in, cfg):
    base = m.replace("+Q", "")
    return build_model(m, n_in, cube.N, supports=SUPPORTS, lookback=cfg["lookback"], **SIZES[base][cfg["size"]])'''))
    c.append(nbf.v4.new_markdown_cell("### One training run"))
    c.append(nbf.v4.new_code_cell(r'''_cache = {}

def data_for(h, lookback, q):
    key = (h, lookback, q)
    if key not in _cache:
        cols = columns(h, q)
        w = make_windows(cube, h, lookback, cols, ph_history=h > 0)
        _cache[key] = prepare(w, residual=h > 0, ph_channel=len(cols) if h > 0 else None)
    return _cache[key]

def run(m, h, cfg, seed):
    d = data_for(h, cfg["lookback"], m.endswith("+Q"))
    set_seed(seed)
    model, info = train(make_net(m, d["x"].shape[-1], cfg), d, DEVICE, lr=cfg["lr"], max_epochs=EPOCHS,
                        patience=PATIENCE, verbose=False)
    out = {}
    for part in ("val", "test"):
        idx = np.flatnonzero(d[part])
        p = predict(model, d, idx, DEVICE)
        out[part] = pd.DataFrame({"target_day": np.repeat(d["target_day"][idx], cube.N),
                                  "station": np.tile(np.arange(cube.N), len(idx)),
                                  "y": d["y"][idx].ravel(), "pred": p.ravel()})
    return out, info'''))
    c.append(nbf.v4.new_markdown_cell("### Tuning the new baselines (validation days only; Graph WaveNet keeps notebook 1 settings)"))
    c.append(nbf.v4.new_code_cell(r'''best_cfg, tune_rows = {}, []
for m in MODELS:
    if m not in NEW:
        best_cfg[m] = GWN_CFG
        continue
    for cfg in GRID:
        _, info = run(m, 1, cfg, SEEDS[0])
        tune_rows.append({"model": m, **cfg, "val_MAE": info["best_val_MAE"], "epochs": info["epochs"]})
        print(f"{m:14s} {cfg}  val MAE {info['best_val_MAE']:.5f}  ({info['seconds']:.0f}s)")
    t = pd.DataFrame([r for r in tune_rows if r["model"] == m])
    b = t.loc[t["val_MAE"].idxmin()]
    best_cfg[m] = {"lr": float(b["lr"]), "lookback": int(b["lookback"]), "size": b["size"]}
    print("  -> chosen:", best_cfg[m])
pd.DataFrame(tune_rows).to_csv(f"{OUT_DIR}/deep_tuning.csv", index=False)
json.dump(best_cfg, open(f"{OUT_DIR}/deep_best_configs.json", "w"), indent=1)'''))
    c.append(nbf.v4.new_markdown_cell("### Final runs: every task x model x seed"))
    c.append(nbf.v4.new_code_cell(r'''rows, preds = [], []
for task, h in TASKS.items():
    for m in MODELS:
        for seed in SEEDS:
            out, info = run(m, h, best_cfg[m], seed)
            te = out["test"]
            rows.append({"task": task, "horizon": h, "model": m, "seed": seed, **best_cfg[m], "epochs": info["epochs"],
                         "best_val_MAE": info["best_val_MAE"], "seconds": info["seconds"], **metrics(te["y"], te["pred"])})
            for part, df in out.items():
                preds.append(df.assign(task=task, model=m, seed=seed, part=part))
            print(f"{task:7s} {m:28s} seed {seed}  test MAE {rows[-1]['MAE']:.5f}  ({info['seconds']:.0f}s)")
        pd.DataFrame(rows).to_csv(f"{OUT_DIR}/deep_runs.csv", index=False)
pd.concat(preds).to_csv(f"{OUT_DIR}/deep_predictions.csv.gz", index=False, float_format="%.6f")
runs = pd.DataFrame(rows)
summary = runs.groupby(["task", "model"]).agg(MAE=("MAE", "mean"), MAE_sd=("MAE", "std"), R2=("R2", "mean")).reset_index()
pers = {t: metrics(cube.y[cube.n_train:].ravel(), cube.y[np.arange(cube.n_train, cube.T) - h].ravel())["MAE"]
        for t, h in TASKS.items() if h > 0}
summary["skill_vs_persistence_pct"] = 100 * (1 - summary["MAE"] / summary["task"].map(pers))
summary.to_csv(f"{OUT_DIR}/deep_summary.csv", index=False)
summary.round(5)'''))
    c.append(nbf.v4.new_markdown_cell("## Part 2: 2018-2026 (trained on all 705 days of 2016-17, settings from Part 1)"))
    c.append(nbf.v4.new_code_cell(r'''hits = glob.glob("/kaggle/input/**/uci733_usgs_2016_2026.npz", recursive=True) + glob.glob("**/uci733_usgs_2016_2026.npz", recursive=True)
assert hits, "Add the Kaggle dataset that contains uci733_usgs_2016_2026.npz (Add Input > Your Work > Datasets)"
z = np.load(hits[0])
X_raw, y_raw = z["X"].astype(np.float32), z["y"].astype(np.float32)
dates, T0 = pd.DatetimeIndex(z["dates"]), int(z["n_train"])
OFFSET = int(z["day_offset"]) if "day_offset" in z.files else 0
if QUICK:
    X_raw, y_raw, dates = X_raw[:T0 + 60], y_raw[:T0 + 60], dates[:T0 + 60]

def fill(a):
    """Missing inputs: last observed value of that station and channel, else its training-period mean."""
    shp = a.shape
    flat = np.array(pd.DataFrame(a.reshape(shp[0], -1)).ffill().to_numpy(), dtype=np.float32)
    mean = np.nanmean(a.reshape(shp[0], -1)[:T0], axis=0)
    r, k = np.where(np.isnan(flat))
    flat[r, k] = mean[k]
    return flat.reshape(shp).astype(np.float32)

cube = Cube(np.concatenate([fill(X_raw), q_channels(dates, T0)], axis=2), fill(y_raw), z["station_ids"], z["groups"],
            dates, n_train=T0)
print(f"{cube.T} days, training days {T0}, test until {dates[-1].date()}")
_cache = {}

def data_for_ext(h, lookback, q):
    key = (h, lookback, q)
    if key not in _cache:
        cols = columns(h, q)
        w = make_windows(cube, h, lookback, cols, ph_history=h > 0, val_days=60)
        w["y"] = y_raw[w["target_day"]]        # real targets: unmeasured days are skipped by the loss
        _cache[key] = prepare(w, residual=h > 0, ph_channel=len(cols) if h > 0 else None)
    return _cache[key]

def frame(d, part, pred, h):
    idx = np.flatnonzero(d[part])
    td = d["target_day"][idx]
    return pd.DataFrame({"target_day": np.repeat(td - OFFSET, cube.N), "station": np.tile(np.arange(cube.N), len(idx)),
                         "y": y_raw[td].ravel(), "y_origin": (y_raw[td - h].ravel() if h > 0 else np.nan),
                         "pred": pred.ravel()})

def scored(df, h):
    ok = df["y"].notna() & (df["y_origin"].notna() if h > 0 else True)
    return df[ok]

ext_runs, ext_preds = [], []
for task, h in TASKS.items():
    for m in MODELS:
        cfg = best_cfg[m]
        d = data_for_ext(h, cfg["lookback"], m.endswith("+Q"))
        acc = {"val": [], "test": []}
        for seed in SEEDS:
            set_seed(seed)
            model, info = train(make_net(m, d["x"].shape[-1], cfg), d, DEVICE, lr=cfg["lr"], max_epochs=EPOCHS,
                                patience=PATIENCE, verbose=False)
            for part in acc:
                acc[part].append(predict(model, d, np.flatnonzero(d[part]), DEVICE))
            te = scored(frame(d, "test", acc["test"][-1], h), h)
            ext_runs.append({"task": task, "model": m, "seed": seed, "epochs": info["epochs"], "seconds": info["seconds"],
                             "best_val_MAE": info["best_val_MAE"], **metrics(te["y"], te["pred"])})
            print(f"{task:7s} {m:28s} seed {seed}  external MAE {ext_runs[-1]['MAE']:.5f}  ({info['seconds']:.0f}s)")
        for part in acc:
            ext_preds.append(frame(d, part, np.mean(acc[part], axis=0), h).assign(task=task, model=m, part=part))
    pd.DataFrame(ext_runs).to_csv(f"{OUT_DIR}/ext_runs.csv", index=False)
allp = pd.concat(ext_preds)
allp.to_csv(f"{OUT_DIR}/ext_predictions.csv.gz", index=False, float_format="%.6f")
rows = []
for (task, m), g in allp[allp["part"] == "test"].groupby(["task", "model"]):
    h = TASKS[task]
    g = scored(g, h)
    ref = g["y_origin"] if h > 0 else g["station"].map(pd.Series(np.nanmean(y_raw[:T0], axis=0)))
    mm, rm = metrics(g["y"], g["pred"]), metrics(g["y"], ref)
    rows.append({"task": task, "model": m, **mm, "skill_pct": skill(mm["MAE"], rm["MAE"]), "n": len(g)})
pd.DataFrame(rows).to_csv(f"{OUT_DIR}/ext_summary.csv", index=False)
pd.DataFrame(rows).round(5)'''))
    c.append(nbf.v4.new_code_cell(ZIP_RESULTS.replace("{name}", "phase2_new_models_results")))
    return nb


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for fname, nb in [("P2_01_deep_graph_models.ipynb", deep_notebook("main")),
                      ("P2_02_chronos_zero_shot.ipynb", chronos_notebook()),
                      ("P2_03_basin_graph.ipynb", deep_notebook("basin")),
                      ("P2_04_external_gwn.ipynb", external_notebook()),
                      ("P2_05_flow_graph.ipynb", flow_notebook()),
                      ("P2_06_history_gwn.ipynb", external_notebook("history", HISTORY_INTRO)),
                      ("P2_07_new_models_discharge.ipynb", new_models_notebook())]:
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nb.metadata["kaggle"] = {"accelerator": "gpu", "isInternetEnabled": True, "language": "python"}
        nbf.write(nb, OUT / fname)
        print("written", OUT / fname)


if __name__ == "__main__":
    main()
