"""Conformal intervals and abnormal-pH probabilities on top of Graph WaveNet (our best forecaster).

Graph WaveNet (learned graph, mean of 3 seeds, Kaggle notebook 1) gives predictions for the calibration days
(target days 363..422, the validation window) and the test days. Interval methods as in src/phase2/uncertainty.py:
split conformal, locally weighted (LW, with the same LightGBM difficulty model sigma(x)), rolling LW and ACI-LW.
Note: the calibration days were also used for the network's early stopping, which can make static methods slightly
optimistic; the online methods (Rolling-LW, ACI-LW) correct themselves from the test-period errors.

Run:  python -m src.phase2.uncertainty_gwn
Out:  results/phase2/tables/D_conformal_gwn.csv, results/phase2/predictions/D_intervals_gwn_<task>.csv.gz
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import yaml

from src.phase2.data import load_cube
from src.phase2.uncertainty import (as_X, conformal_quantile, excursion_band, interval_metrics, lgb_params,
                                    online_event_probability, online_intervals, scale_model, task_rows)
from src.utils import ROOT

P2 = ROOT / "results" / "phase2"
MODEL = "GraphWaveNet-adaptive-only"          # no fixed graph, so unaffected by the station-order fix
KEY = ["target_day", "station"]


def main():
    p2 = yaml.safe_load(open(ROOT / "configs" / "phase2.yaml", encoding="utf-8"))
    cp = p2["conformal"]
    cube = load_cube(str(ROOT / p2["paths"]["dataset"]))
    band_lo, band_hi = excursion_band(cube)
    deep = pd.concat([pd.read_csv(f) for f in sorted((P2 / "kaggle").glob("deep*/deep_predictions.csv.gz"))])
    deep = deep[deep["model"] == MODEL]
    out_rows = []
    for task, h in {"B_h1": 1, "B_h3": 3, "B_h7": 7, "C_soft": 0}.items():
        rows, cols = task_rows(cube, task, p2)
        fit = (rows["split"].to_numpy() == "train") & ~rows["is_val"].to_numpy()
        sigma = scale_model(as_X(rows, cols), rows["y"].to_numpy(), fit, rows["target_day"].to_numpy(),
                            lgb_params(task), p2["seeds"][0])
        sig = rows[KEY].assign(sigma=sigma)
        g = (deep[deep["task"] == task].groupby(KEY + ["part"], as_index=False)
             .agg(pred=("pred", "mean"), y=("y", "first")))
        on = g.merge(sig, on=KEY, how="inner", validate="m:1")
        cal, te = on[on["part"] == "val"], on[on["part"] == "test"].sort_values(KEY)
        cal_days = np.unique(cal["target_day"])
        on = on.drop(columns="part").reset_index(drop=True)
        te_idx = on.index[~on["target_day"].isin(cal_days)]
        te = on.loc[te_idx].sort_values(KEY)
        st = te["station"].to_numpy()
        event = (te["y"].to_numpy() < band_lo[st]) | (te["y"].to_numpy() > band_hi[st])
        res = np.abs(cal["y"].to_numpy() - cal["pred"].to_numpy())
        q_s = conformal_quantile(res, cp["alpha"])
        q_lw = conformal_quantile(res / cal["sigma"].to_numpy(), cp["alpha"])
        iv = {"Split": (te["pred"] - q_s, te["pred"] + q_s),
              "LW": (te["pred"] - q_lw * te["sigma"], te["pred"] + q_lw * te["sigma"])}
        for name, gm in [("Rolling-LW", None), ("ACI-LW", cp["gamma"])]:
            lo, hi = online_intervals(on, h, cp["alpha"], cp["window"], gm, cal_days)
            iv[name] = (lo.loc[te.index], hi.loc[te.index])
        p_ev = online_event_probability(on, h, cp["window"], cal_days, band_lo, band_hi).loc[te.index]
        save = te[KEY + ["y", "pred", "sigma"]].copy()
        for name, (lo, hi) in iv.items():
            save[f"{name}_lo"], save[f"{name}_hi"] = np.asarray(lo), np.asarray(hi)
            out_rows.append({"task": task, "model": "Graph WaveNet", "method": name,
                             **interval_metrics(te["y"], lo, hi, cp["alpha"], event, te["station"], te["target_day"])})
        save["p_event"], save["event"] = p_ev.to_numpy(), event
        save.to_csv(P2 / "predictions" / f"D_intervals_gwn_{task}.csv.gz", index=False, float_format="%.6f")
    res = pd.DataFrame(out_rows)
    lgb = pd.read_csv(P2 / "tables" / "D_conformal.csv")
    lgb = lgb[lgb["method"].isin(["Split", "LW", "Rolling-LW", "ACI-LW"])].assign(model="LightGBM")
    both = pd.concat([res, lgb[res.columns.intersection(lgb.columns)]], ignore_index=True)
    both.to_csv(P2 / "tables" / "D_conformal_gwn.csv", index=False, float_format="%.6f")
    with pd.option_context("display.width", 200):
        print(both.sort_values(["task", "method", "model"])[["task", "method", "model", "coverage", "width", "winkler",
              "coverage_events", "worst_station_coverage"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
