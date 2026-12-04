"""Kaggle notebook 7: newer deep baselines and Graph WaveNet with river discharge, compared on identical rows.

Comparisons (DM test on daily MAE, Holm-corrected within each setting x task; a separate family from
src/phase2/collect.py, so the earlier pairwise tests are unchanged):
    each newer model (DLinear, PatchTST, iTransformer, AGCRN)  vs  GWN with the fixed basin graph
    GWN fixed basin + discharge                                 vs  GWN with the fixed basin graph
    the best newer model (lowest MAE)                            vs  LightGBM (lags)
Settings: 2017 test (rows of results/phase2/predictions + Kaggle predictions, as collect.py) and 2018-2026
(rows of results/phase2/predictions/E_<task>.csv.gz, as external.merge_kaggle).

Run after collect and external --merge:  python -m src.phase2.new_models
Out: results/phase2/tables/H_new_models.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.phase2.collect import load_task
from src.phase2.evaluation import daily_abs_error, diebold_mariano
from src.utils import ROOT

TAB = ROOT / "results" / "phase2" / "tables"
KG = ROOT / "results" / "phase2" / "kaggle"
NEW = ["DLinear", "PatchTST", "iTransformer", "AGCRN"]
GWN, GWNQ, LGB = "GraphWaveNet-basin-fixed", "GraphWaveNet-basin-fixed+Q", "LightGBM (lags)"
TASKS = ["B_h1", "B_h3", "B_h7", "C_soft"]


def external_frame(task: str) -> pd.DataFrame:
    base = pd.read_csv(ROOT / "results" / "phase2" / "predictions" / f"E_{task}.csv.gz")
    df = base[["target_day", "station", "y", LGB]].copy()
    kg = pd.concat([pd.read_csv(f) for f in sorted(KG.glob("*/ext_predictions.csv.gz"))])
    kg = kg[(kg["part"] == "test") & (kg["task"] == task) & kg["model"].isin(NEW + [GWN, GWNQ])]
    for m, g in kg.groupby("model"):
        df = df.merge(g[["target_day", "station", "pred"]].rename(columns={"pred": m}), on=["target_day", "station"],
                      how="left", validate="1:1")
    assert not df.isna().any().any(), f"{task}: rows do not match"
    return df


def compare(df: pd.DataFrame, setting: str, task: str) -> list[dict]:
    mae = {m: float(np.mean(np.abs(df["y"] - df[m]))) for m in NEW + [GWN, GWNQ, LGB]}
    best_new = min(NEW, key=mae.get)
    pairs = [(m, GWN) for m in NEW] + [(GWNQ, GWN), (best_new, LGB)]
    rows = []
    for a, b in pairs:
        _, p, _ = diebold_mariano(daily_abs_error(df, a).to_numpy() - daily_abs_error(df, b).to_numpy())
        rows.append({"setting": setting, "task": task, "A": a, "B": b, "MAE_A": mae[a], "MAE_B": mae[b],
                     "diff_pct": 100 * (mae[a] / mae[b] - 1), "p": p})
    ps = pd.Series([r["p"] for r in rows]).sort_values()
    holm = np.maximum.accumulate([min(1.0, (len(ps) - i) * p) for i, p in enumerate(ps)])
    for i, h in zip(ps.index, holm):
        rows[i]["p_holm"] = h
    return rows


def main():
    rows = []
    for task in TASKS:
        rows += compare(load_task(task)[0], "2017 test", task)
        rows += compare(external_frame(task), "2018-2026", task)
    out = pd.DataFrame(rows)
    out.to_csv(TAB / "H_new_models.csv", index=False, float_format="%.6f")
    with pd.option_context("display.width", 200):
        print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
