"""Build the Kaggle notebooks in notebooks/phase2/ from the Phase 2 source files.

The notebooks embed src/phase2/data.py, evaluation.py and deep.py with %%writefile, so the
code that runs on Kaggle is exactly the code in this repository. Re-run after editing them:

    python -m src.phase2.make_notebooks
"""
from __future__ import annotations

import nbformat as nbf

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


def writefile(name: str, path) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(f"%%writefile {name}\n" + path.read_text(encoding="utf-8"))


def deep_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    c = nb.cells
    c.append(nbf.v4.new_markdown_cell(r"""# Phase 2, notebook 1: deep and graph models for pH (Group 31)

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
from p2_deep import (build_model, group_adjacency, distance_adjacency, transition_supports,
                     prepare, train, predict, set_seed)

QUICK = False                  # True = 3 epochs per run, only to test that everything works
TUNE = True                    # small validation-only search per model on the 1-day task
SEEDS = [42, 43, 44]
TASKS = {"B_h1": 1, "B_h3": 3, "B_h7": 7, "C_soft": 0}      # name -> horizon (0 = soft sensor)
MODELS = ["LSTM", "TCN", "GraphWaveNet", "GraphWaveNet-adaptive-only", "GraphWaveNet-no-graph"]
SIZES = {   # "small" / "base" network widths tried by the tuner
    "LSTM": {"small": dict(hidden=32), "base": dict(hidden=64)},
    "TCN": {"small": dict(channels=32), "base": dict(channels=64)},
    "GraphWaveNet": {"small": dict(residual_ch=16, dilation_ch=16, skip_ch=64, end_ch=128),
                     "base": dict(residual_ch=32, dilation_ch=32, skip_ch=128, end_ch=256)},
}
for name in ("GraphWaveNet-adaptive-only", "GraphWaveNet-no-graph"):
    SIZES[name] = SIZES["GraphWaveNet"]
DEFAULT = {"lr": 1e-3, "lookback": 30, "size": "base"}
GRID = [{"lr": lr, "lookback": lb, "size": sz} for lr in (1e-3, 3e-4) for lb in (14, 30) for sz in ("small", "base")]
EPOCHS, PATIENCE = (3, 2) if QUICK else (300, 30)

cube = load_cube(DATA)
# Physical graph: stations in the same connected water system (dataset's location_group).
# If you attached station_coords.csv (columns station_id, lat, lon), a distance graph is used instead.
coords = glob.glob("/kaggle/input/**/station_coords.csv", recursive=True)
if coords:
    cc = pd.read_csv(coords[0]).set_index("station_id").loc[cube.station_ids]
    A = distance_adjacency(cc["lat"].to_numpy(), cc["lon"].to_numpy(), cube.groups)
    GRAPH = "distance"
else:
    A = group_adjacency(cube.groups)
    GRAPH = "water-system groups"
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
    c.append(nbf.v4.new_code_cell(ZIP_RESULTS.replace("{name}", "phase2_deep_results")))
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


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for fname, nb in [("P2_01_deep_graph_models.ipynb", deep_notebook()),
                      ("P2_02_chronos_zero_shot.ipynb", chronos_notebook())]:
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nb.metadata["kaggle"] = {"accelerator": "gpu", "isInternetEnabled": True, "language": "python"}
        nbf.write(nb, OUT / fname)
        print("written", OUT / fname)


if __name__ == "__main__":
    main()
