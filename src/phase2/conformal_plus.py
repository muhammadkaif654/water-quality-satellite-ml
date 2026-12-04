"""Newer online conformal methods and warnings of regulatory pH exceedances.

1. Two recent online conformal methods, on the same LightGBM point forecasts and locally weighted scores
   |y - pred| / sigma as ACI-LW (src/phase2/uncertainty.py), with the same delayed-feedback rule (a forecast for
   day d made h days earlier sees only outcomes of days <= d - h):
     NexCP-LW   non-exchangeable split conformal (Barber et al. 2023): weighted quantile of all past scores,
                weight rho ** (age in days), plus a point mass at +inf for the test point. rho = 0.99.
     QT-LW      quantile tracking, the P part of conformal PID control (Angelopoulos et al. 2023): each station
                keeps its own threshold q_s, updated after every revealed outcome by
                q_s <- q_s + lr * B (err - alpha), B = largest score of the last 60 known days. lr = 0.05.
   The settings are fixed in advance (not tuned on test data); a sensitivity table reports other values.
   Evaluated on the 2017 test days and on 2018-2026 (models trained on the UCI days, as src/phase2/external.py).

2. Warnings of days whose pH maximum leaves the US EPA criterion range for freshwater aquatic life
   (pH 6.5-9.0; in UCI scale 6.5 / 10.8 and 9.0 / 10.8). Same rules as src/phase2/warning.py with this fixed
   band in place of each station's own normal range: today exceeds (persistence), LightGBM point forecast,
   ACI-LW interval, conformal probability (P >= 0.25).

Run:  python -m src.phase2.conformal_plus
Out:  results/phase2/tables/H_conformal_plus.csv, H_conformal_plus_sensitivity.csv, H_epa_warning.csv
"""
from __future__ import annotations

from bisect import bisect_right

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

from src.phase2.data import load_cube
from src.phase2.external import long_cube
from src.phase2.uncertainty import (TASKS, as_X, conformal_quantile, excursion_band, fit_predict, interval_metrics,
                                    lgb_params, online_event_probability, online_intervals, scale_model, task_rows)
from src.phase2.warning import alarm_stats, beyond, calibration
from src.utils import ROOT

TAB = ROOT / "results" / "phase2" / "tables"
EPA = (6.5 / 10.8, 9.0 / 10.8)
RHO, LR, WINDOW_B = 0.99, 0.05, 60


def prepare(cube, task: str, p2: dict):
    """Point forecast and scale on calibration + test rows (outcome observed), as in uncertainty.run_task."""
    rows, cols = task_rows(cube, task, p2)
    params, seeds = lgb_params(task), p2["seeds"]
    X, y = as_X(rows, cols), rows["y"].to_numpy()
    split, is_val = rows["split"].to_numpy(), rows["is_val"].to_numpy()
    has_y = ~np.isnan(y)
    fit, cal, test = (split == "train") & ~is_val & has_y, is_val & has_y, (split == "test") & has_y
    days = rows["target_day"].to_numpy()
    pred = fit_predict(X, y, fit, params, seeds)
    sigma = scale_model(X, y, fit, days, params, seeds[0])
    keep = cal | test
    on = pd.DataFrame({"target_day": days[keep], "station": rows["station"].to_numpy()[keep], "y": y[keep],
                       "pred": pred[keep], "sigma": sigma[keep], "now": (rows["persistence"].to_numpy() if "persistence" in rows else np.full(len(rows), np.nan))[keep],
                       "is_test": test[keep]}).reset_index(drop=True)
    return on, np.unique(days[cal]), TASKS[task]


def weighted_quantile_inf(scores, weights, alpha):
    """(1 - alpha) quantile of sum_i w_i delta_{s_i} + 1 * delta_{+inf}, weights normalised (Barber et al. 2023)."""
    o = np.argsort(scores)
    s, w = scores[o], weights[o]
    cum = np.cumsum(w) / (w.sum() + 1.0)
    k = np.searchsorted(cum, 1 - alpha)
    return float(s[k]) if k < len(s) else float(s[-1] * 1.5)


def online_new(on: pd.DataFrame, h: int, alpha: float, cal_days, method: str, rho=RHO, lr=LR, max_days=500):
    """NexCP-LW or QT-LW intervals for the test rows of `on` (returned in on's index order)."""
    lag = max(h, 1)
    score = (np.abs(on["y"] - on["pred"]) / on["sigma"]).to_numpy()
    by_day = {d: score[idx] for d, idx in on.groupby("target_day").indices.items()}
    test = on[on["is_test"]].sort_values(["target_day", "station"])
    known = sorted(int(d) for d in cal_days)
    q0 = conformal_quantile(np.concatenate([by_day[d] for d in known]), alpha)
    q_st = {s: q0 for s in on["station"].unique()}
    pending = []
    lo, hi = pd.Series(np.nan, index=test.index), pd.Series(np.nan, index=test.index)
    for d, g in test.groupby("target_day", sort=True):
        n_av = bisect_right(known, d - lag)
        if method == "NexCP-LW":
            use = known[max(0, n_av - max_days):n_av]
            sc = np.concatenate([by_day[k] for k in use])
            w = np.concatenate([np.full(len(by_day[k]), rho ** (d - k)) for k in use])
            q = np.full(len(g), weighted_quantile_inf(sc, w, alpha))
        else:                                                      # QT-LW
            B = np.max(np.concatenate([by_day[k] for k in known[max(0, n_av - WINDOW_B):n_av]]))
            still = []
            for (rd, s, err) in pending:
                if rd <= d - lag:
                    q_st[s] = q_st[s] + lr * B * (err - alpha)
                else:
                    still.append((rd, s, err))
            pending = still
            q = np.array([max(q_st[s], 0.0) for s in g["station"]])
        lo[g.index] = g["pred"].to_numpy() - q * g["sigma"].to_numpy()
        hi[g.index] = g["pred"].to_numpy() + q * g["sigma"].to_numpy()
        if method == "QT-LW":
            err = ~((g["y"] >= lo[g.index]) & (g["y"] <= hi[g.index]))
            pending += list(zip([d] * len(g), g["station"], err.astype(float)))
        known.insert(bisect_right(known, d), int(d))
    return lo, hi


def interval_rows(on, cal_days, h, alpha, gamma, band, setting, task, sens=False):
    test = on[on["is_test"]].sort_values(["target_day", "station"])
    st = test["station"].to_numpy()
    event = ((test["y"] < band[0][st]) | (test["y"] > band[1][st])).to_numpy()
    res_cal = np.abs(on.loc[~on["is_test"], "y"] - on.loc[~on["is_test"], "pred"]).to_numpy()
    q = conformal_quantile(res_cal, alpha)
    iv = {"Split": (test["pred"] - q, test["pred"] + q)}
    lo, hi = online_intervals(on[["target_day", "station", "y", "pred", "sigma"]], h, alpha, 60, gamma, cal_days)
    iv["ACI-LW"] = (lo.reindex(test.index), hi.reindex(test.index))
    iv["NexCP-LW"] = online_new(on, h, alpha, cal_days, "NexCP-LW")
    iv["QT-LW"] = online_new(on, h, alpha, cal_days, "QT-LW")
    out = []
    for m, (l, u) in iv.items():
        l, u = np.asarray(l.reindex(test.index)), np.asarray(u.reindex(test.index))
        out.append({"setting": setting, "task": task, "method": m,
                    **interval_metrics(test["y"], l, u, alpha, event, st, test["target_day"])})
    sens_rows = []
    if sens:
        for rho in (0.95, 0.98, 0.99, 0.995, 0.999):
            l, u = online_new(on, h, alpha, cal_days, "NexCP-LW", rho=rho)
            sens_rows.append({"setting": setting, "task": task, "method": "NexCP-LW", "param": "rho", "value": rho,
                              **interval_metrics(test["y"], l.reindex(test.index), u.reindex(test.index), alpha,
                                                 event, st, test["target_day"])})
        for lr in (0.01, 0.02, 0.05, 0.1, 0.2):
            l, u = online_new(on, h, alpha, cal_days, "QT-LW", lr=lr)
            sens_rows.append({"setting": setting, "task": task, "method": "QT-LW", "param": "lr", "value": lr,
                              **interval_metrics(test["y"], l.reindex(test.index), u.reindex(test.index), alpha,
                                                 event, st, test["target_day"])})
    return out, sens_rows, iv["ACI-LW"], test


def epa_warning(on, cal_days, h, aci, test, p2, setting, task, N):
    band_lo, band_hi = np.full(N, EPA[0]), np.full(N, EPA[1])
    st = test["station"].to_numpy()
    y, now, pred = test["y"].to_numpy(), test["now"].to_numpy(), test["pred"].to_numpy()
    ev = (y < EPA[0]) | (y > EPA[1])
    normal_now = (now >= EPA[0]) & (now <= EPA[1])
    p = online_event_probability(on[["target_day", "station", "y", "pred", "sigma"]], h, 60, cal_days,
                                 band_lo, band_hi)
    p = p.reindex(test.index).to_numpy()
    lo, hi = (np.asarray(a.reindex(test.index)) for a in aci)
    scores = {"Today exceeds": beyond(now, now, band_lo[st], band_hi[st]),
              "LightGBM point forecast": beyond(pred, pred, band_lo[st], band_hi[st]),
              "LightGBM interval (ACI-LW)": beyond(lo, hi, band_lo[st], band_hi[st]),
              "LightGBM probability": p}
    ok = ~np.isnan(now)
    out = []
    for r, sc in scores.items():
        sc = np.asarray(sc, float)
        alarm = sc >= p2["warning"]["prob_threshold"] if r == "LightGBM probability" else sc > 0
        m = ok & ~np.isnan(sc)
        onset = ev & normal_now
        out.append({"setting": setting, "task": task, "rule": r, "events": int(ev[m].sum()),
                    "onsets": int(onset[m].sum()), "n": int(m.sum()),
                    "PR_AUC": average_precision_score(ev[m], sc[m]), "ROC_AUC": roc_auc_score(ev[m], sc[m]),
                    "PR_AUC_onsets": average_precision_score(onset[m & normal_now], sc[m & normal_now]),
                    **alarm_stats(ev[m], alarm[m], onset[m], m.sum()),
                    **(calibration(ev[m], sc[m]) if r == "LightGBM probability" else {})})
    return out


def main():
    p2 = yaml.safe_load(open(ROOT / "configs" / "phase2.yaml", encoding="utf-8"))
    alpha, gamma = p2["conformal"]["alpha"], p2["conformal"]["gamma"]
    res, sens, warn = [], [], []
    for setting in ("2017 test", "2018-2026"):
        cube = load_cube(str(ROOT / p2["paths"]["dataset"])) if setting == "2017 test" else long_cube()[0]
        uci = load_cube(str(ROOT / p2["paths"]["dataset"]))
        band = excursion_band(uci)                      # station normal range from UCI training days
        for task in TASKS:
            on, cal_days, h = prepare(cube, task, p2)
            r, s, aci, test = interval_rows(on, cal_days, h, alpha, gamma, band, setting, task,
                                            sens=(setting == "2017 test"))
            res += r
            sens += s
            print(pd.DataFrame(r)[["setting", "task", "method", "coverage", "width", "winkler", "coverage_events",
                                   "worst_station_coverage", "worst_30day_coverage"]].round(4).to_string(index=False),
                  flush=True)
            if h > 0:
                w = epa_warning(on, cal_days, h, aci, test, p2, setting, task, cube.N)
                warn += w
                print(pd.DataFrame(w)[["rule", "events", "onsets", "PR_AUC", "ROC_AUC", "recall", "precision",
                                       "recall_onsets", "false_alarms_per_station_30d"]].round(4).to_string(index=False),
                      flush=True)
    pd.DataFrame(res).to_csv(TAB / "H_conformal_plus.csv", index=False, float_format="%.6f")
    pd.DataFrame(sens).to_csv(TAB / "H_conformal_plus_sensitivity.csv", index=False, float_format="%.6f")
    pd.DataFrame(warn).to_csv(TAB / "H_epa_warning.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
