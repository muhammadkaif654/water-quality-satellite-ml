"""Merge local baselines with the Kaggle deep / Chronos results into one table per task.

All metrics are recomputed here from the saved test predictions, on identical rows
(target day x station), so every model is compared on exactly the same test cases.
Deep models: the prediction of each seed is averaged (a seed ensemble); the spread of the
single-seed MAEs is reported as MAE_seed_sd.

Inputs  results/phase2/predictions/B_h{1,3,7}.csv.gz, C_soft_sensor.csv.gz   (python -m src.phase2.baselines)
        results/phase2/kaggle/deep/deep_predictions.csv.gz                  (Kaggle notebook 1, optional)
        results/phase2/kaggle/deep_basin/deep_predictions.csv.gz            (Kaggle notebook 3, optional)
        results/phase2/kaggle/chronos/chronos_predictions.csv.gz            (Kaggle notebook 2, optional)
Output  results/phase2/tables/main_results.csv
Run:    python -m src.phase2.collect
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.phase2.evaluation import block_bootstrap_mae, daily_abs_error, diebold_mariano, metrics, skill
from src.utils import ROOT

OUT = ROOT / "results" / "phase2"
TASKS = {"B_h1": ("B_h1.csv.gz", "Persistence"), "B_h3": ("B_h3.csv.gz", "Persistence"),
         "B_h7": ("B_h7.csv.gz", "Persistence"), "C_soft": ("C_soft_sensor.csv.gz", "Station mean")}
KEY = ["target_day", "station"]


def load_task(task: str) -> tuple[pd.DataFrame, dict[str, list[float]]]:
    fname, _ = TASKS[task]
    df = pd.read_csv(OUT / "predictions" / fname)
    seed_mae: dict[str, list[float]] = {}
    deep_files = sorted((OUT / "kaggle").glob("*/deep_predictions.csv.gz"))   # deep/, deep_basin/, flow/, ...
    if deep_files:
        d = pd.concat([pd.read_csv(f) for f in deep_files])
        d = d[(d["task"] == task) & (d["part"] == "test")]
        for model, g in d.groupby("model"):
            seed_mae[model] = [float(np.mean(np.abs(s["y"] - s["pred"]))) for _, s in g.groupby("seed")]
            avg = g.groupby(KEY, as_index=False).agg(pred=("pred", "mean"), y_k=("y", "first"))
            df = df.merge(avg.rename(columns={"pred": model}), on=KEY, how="left", validate="1:1")
            assert np.allclose(df["y"], df["y_k"], atol=1e-5), f"{model}: targets differ"
            df = df.drop(columns="y_k")
    chron = OUT / "kaggle" / "chronos" / "chronos_predictions.csv.gz"
    if chron.exists() and task.startswith("B_"):
        c = pd.read_csv(chron)
        for model, g in c[c["task"] == task].groupby("model"):
            df = df.merge(g[KEY + ["pred"]].rename(columns={"pred": f"Chronos ({model})"}), on=KEY,
                          how="left", validate="1:1")
    return df, seed_mae


PAIRS = [("GraphWaveNet", "LightGBM (lags)"), ("GraphWaveNet-adaptive-only", "LightGBM (lags)"),
         ("GraphWaveNet", "GraphWaveNet-no-graph"), ("GraphWaveNet-adaptive-only", "GraphWaveNet-no-graph"),
         ("GraphWaveNet-no-graph", "TCN"), ("GraphWaveNet", "TCN"),
         ("Chronos (chronos-bolt-small)", "LightGBM (lags)"),
         ("GraphWaveNet-basin", "LightGBM (lags)"), ("GraphWaveNet-basin", "GraphWaveNet"),
         ("GraphWaveNet-basin", "GraphWaveNet-no-graph"), ("GraphWaveNet-basin-fixed", "GraphWaveNet-no-graph"),
         ("GraphWaveNet-flow", "GraphWaveNet-basin"), ("GraphWaveNet-flow-fixed", "GraphWaveNet-basin-fixed")]


def pairwise_tests() -> pd.DataFrame:
    """Diebold-Mariano tests on daily MAE for the key model pairs, Holm-corrected within each task."""
    rows = []
    for task in TASKS:
        if not (OUT / "predictions" / TASKS[task][0]).exists():
            continue
        df, _ = load_task(task)
        for a, b in PAIRS:
            if a not in df or b not in df:
                continue
            dm, p, _ = diebold_mariano(daily_abs_error(df, a).to_numpy() - daily_abs_error(df, b).to_numpy())
            ma, mb = np.abs(df["y"] - df[a]).mean(), np.abs(df["y"] - df[b]).mean()
            rows.append({"task": task, "A": a, "B": b, "MAE_A": ma, "MAE_B": mb,
                         "diff_pct": 100 * (ma / mb - 1), "DM": dm, "p": p})
    r = pd.DataFrame(rows)
    if r.empty:
        return r
    r["p_holm"] = np.nan
    for _, g in r.groupby("task"):
        ps = g["p"].sort_values()
        m = len(ps)
        r.loc[ps.index, "p_holm"] = np.maximum.accumulate([min(1.0, (m - i) * p) for i, p in enumerate(ps)])
    return r


def main():
    rows = []
    for task, (_, ref) in TASKS.items():
        if not (OUT / "predictions" / TASKS[task][0]).exists():
            continue
        df, seed_mae = load_task(task)
        models = [c for c in df.columns if c not in KEY + ["origin", "y"]]
        missing = [m for m in models if df[m].isna().any()]
        if missing:
            raise ValueError(f"{task}: missing predictions for {missing}")
        ref_daily = daily_abs_error(df, ref).to_numpy()
        ref_mae = metrics(df["y"], df[ref])["MAE"]
        for m in models:
            met = metrics(df["y"], df[m])
            daily = daily_abs_error(df, m).to_numpy()
            lo, hi = block_bootstrap_mae(daily)
            r = {"task": task, "model": m, **met, "MAE_CI_low": lo, "MAE_CI_high": hi,
                 "reference": ref, "skill_pct": skill(met["MAE"], ref_mae)}
            if m != ref:
                r["DM_vs_reference"], r["DM_p"], _ = diebold_mariano(daily - ref_daily)
            if m in seed_mae:
                r["MAE_seed_mean"], r["MAE_seed_sd"] = np.mean(seed_mae[m]), np.std(seed_mae[m], ddof=1)
            rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "tables" / "main_results.csv", index=False, float_format="%.6f")
    pairwise_tests().to_csv(OUT / "tables" / "B_pairwise_tests.csv", index=False, float_format="%.6f")
    with pd.option_context("display.width", 200):
        for task, g in res.groupby("task", sort=False):
            print(f"\n=== {task}")
            print(g.sort_values("MAE")[["model", "MAE", "RMSE", "R2", "skill_pct", "DM_p"]].round(5)
                  .to_string(index=False))


if __name__ == "__main__":
    main()
