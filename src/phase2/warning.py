"""Task D (part 2): early warning of abnormal-pH days, 1, 3 and 7 days ahead.

Event: the station's pH on the target day is outside its normal range (2.5-97.5 percentiles of that
station's training-period pH). Onset: an event on the target day while the station was still normal on
the forecast day (the hard and most useful case).

Warning rules compared on the same test rows (target days 423..704):
    Today abnormal       warn if pH is already outside the normal range on the forecast day
    Point forecast       warn if the LightGBM forecast is outside the normal range
    Conformal (ACI-LW)   warn if the 90 % ACI-LW interval reaches outside the normal range
                         (if coverage holds on event days, recall is at least about the coverage)
    Conformal probability  warn if P(abnormal) >= prob_threshold, where P comes from the online conformal
                         predictive distribution of the LightGBM forecast (src/phase2/uncertainty.py)
    Classifier           LightGBM classifier of P(event), trained on the fit days (target days 0..362),
                         alarm threshold chosen on the calibration days (363..422) for a target recall

Scores for ranking metrics: how far today's pH / the forecast / the interval edge lies beyond the normal
range, and the classifier probability. Metrics: PR-AUC, ROC-AUC, and at the alarm rule: recall, precision,
F1, recall on onsets, false alarms per station per 30 days.

Run after src.phase2.uncertainty:  python -m src.phase2.warning
Out: results/phase2/tables/D_warning.csv, results/phase2/figures/D_warning_pr.png
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from src.phase2.data import load_cube
from src.phase2.uncertainty import as_X, task_rows
from src.utils import ROOT

HORIZONS = {"B_h1": 1, "B_h3": 3, "B_h7": 7}
RULES = ["Today abnormal", "LightGBM point forecast", "LightGBM interval (ACI-LW)", "LightGBM probability",
         "Graph WaveNet point forecast", "Graph WaveNet interval (ACI-LW)", "Graph WaveNet probability", "Classifier"]
PROB_RULES = ("LightGBM probability", "Graph WaveNet probability", "Classifier")
FIG_RULES = ["Today abnormal", "LightGBM probability", "Graph WaveNet point forecast", "Graph WaveNet probability",
             "Classifier"]
COLORS = {"Today abnormal": "#9E9E9E", "LightGBM probability": "#4E79A7", "Graph WaveNet point forecast": "#C9A227",
          "Graph WaveNet probability": "#1F3A5F", "Classifier": "#E15759"}


def beyond(lo, hi, band_lo, band_hi):
    """How far [lo, hi] reaches outside [band_lo, band_hi] (positive = outside)."""
    return np.maximum(band_lo - lo, hi - band_hi)


def calibration(y, p, bins=10) -> dict:
    """Brier score and expected calibration error of a probability forecast."""
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 0, 1)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    ece = sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any())
    return {"Brier": float(np.mean((p - y) ** 2)), "ECE": float(ece)}


def alarm_stats(y, alarm, onset, n_station_days):
    y, alarm, onset = (np.asarray(a, bool) for a in (y, alarm, onset))
    tp, fp = (alarm & y).sum(), (alarm & ~y).sum()
    rec = tp / max(y.sum(), 1)
    prec = tp / max(alarm.sum(), 1)
    return {"recall": rec, "precision": prec, "F1": 2 * prec * rec / max(prec + rec, 1e-12),
            "recall_onsets": (alarm & onset).sum() / max(onset.sum(), 1),
            "false_alarms_per_station_30d": fp / n_station_days * 30, "alarm_rate": alarm.mean()}


def main():
    p2 = yaml.safe_load(open(ROOT / "configs" / "phase2.yaml", encoding="utf-8"))
    out = ROOT / p2["paths"]["out"]
    cube = load_cube(str(ROOT / p2["paths"]["dataset"]))
    lo_pct, hi_pct = p2["warning"]["band"]
    ytr = cube.y[: cube.n_train]
    band_lo, band_hi = np.percentile(ytr, lo_pct, axis=0), np.percentile(ytr, hi_pct, axis=0)
    rows_out, curves = [], {}

    for task, h in HORIZONS.items():
        rows, cols = task_rows(cube, task, p2)
        st = rows["station"].to_numpy()
        y_now = rows["persistence"].to_numpy()                          # pH on the forecast day
        y_tgt = rows["y"].to_numpy()
        event = (y_tgt < band_lo[st]) | (y_tgt > band_hi[st])
        normal_now = (y_now >= band_lo[st]) & (y_now <= band_hi[st])
        X = as_X(rows, cols)
        X["beyond_today"] = beyond(y_now, y_now, band_lo[st], band_hi[st])
        X["dist_lo"], X["dist_hi"] = y_now - band_lo[st], band_hi[st] - y_now
        X["band_width"] = band_hi[st] - band_lo[st]
        split, is_val = rows["split"].to_numpy(), rows["is_val"].to_numpy()
        fit, cal, test = (split == "train") & ~is_val, is_val, split == "test"

        probs = []
        for s in p2["seeds"]:
            clf = LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=50,
                                 subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=s,
                                 n_jobs=-1, verbose=-1)
            clf.fit(X[fit], event[fit])
            probs.append(clf.predict_proba(X)[:, 1])
        prob = np.mean(probs, axis=0)
        # threshold on the calibration days: highest threshold that reaches the target recall
        pc, rc, th = precision_recall_curve(event[cal], prob[cal])
        ok = np.flatnonzero(rc[:-1] >= p2["warning"]["target_recall"])
        thr = th[ok[-1]] if len(ok) else 0.5

        # conformal intervals (test rows only), aligned on (target_day, station)
        iv = pd.read_csv(out / "predictions" / f"D_intervals_{task}.csv.gz")
        te = rows[test][["target_day", "station"]].reset_index(drop=True)
        iv = te.merge(iv, on=["target_day", "station"], how="left", validate="1:1")
        ivg = te.merge(pd.read_csv(out / "predictions" / f"D_intervals_gwn_{task}.csv.gz"),
                       on=["target_day", "station"], how="left", validate="1:1")
        assert iv["pred"].notna().all() and ivg["pred"].notna().all()
        s_te = st[test]
        scores = {"Today abnormal": beyond(y_now[test], y_now[test], band_lo[s_te], band_hi[s_te]),
                  "Classifier": prob[test]}
        for name, d in [("LightGBM", iv), ("Graph WaveNet", ivg)]:
            scores[f"{name} point forecast"] = beyond(d["pred"], d["pred"], band_lo[s_te], band_hi[s_te])
            scores[f"{name} interval (ACI-LW)"] = beyond(d["ACI-LW_lo"], d["ACI-LW_hi"], band_lo[s_te], band_hi[s_te])
            scores[f"{name} probability"] = d["p_event"].to_numpy()
        alarms = {k: np.asarray(v) > 0 for k, v in scores.items() if k not in PROB_RULES}
        for k in ("LightGBM probability", "Graph WaveNet probability"):
            alarms[k] = scores[k] >= p2["warning"]["prob_threshold"]
        alarms["Classifier"] = prob[test] >= thr
        ev, onset = event[test], event[test] & normal_now[test]
        n_sd = test.sum()
        curves[task] = {}
        for r in RULES:
            sc = np.asarray(scores[r], float)
            rows_out.append({"task": task, "rule": r, "events": int(ev.sum()), "onsets": int(onset.sum()),
                             "PR_AUC": average_precision_score(ev, sc), "ROC_AUC": roc_auc_score(ev, sc),
                             "PR_AUC_onsets": average_precision_score(onset[normal_now[test]],
                                                                      sc[normal_now[test]]),
                             **alarm_stats(ev, alarms[r], onset, n_sd),
                             "threshold": thr if r == "Classifier" else
                                          (p2["warning"]["prob_threshold"] if r in PROB_RULES else 0.0),
                             **(calibration(ev, sc) if r in PROB_RULES else {})})
            curves[task][r] = precision_recall_curve(ev, sc)
        print(f"\n=== {task}: {int(ev.sum())} abnormal station-days in test ({ev.mean():.1%}), "
              f"{int(onset.sum())} onsets; classifier threshold {thr:.3f}")
        t = pd.DataFrame([r for r in rows_out if r["task"] == task])
        print(t[["rule", "PR_AUC", "PR_AUC_onsets", "recall", "precision", "F1", "recall_onsets",
                 "false_alarms_per_station_30d", "Brier", "ECE"]].round(3).to_string(index=False))

    res = pd.DataFrame(rows_out)
    res.to_csv(out / "tables" / "D_warning.csv", index=False, float_format="%.5f")

    # sized for 0.92\textwidth in the paper; the 1-day legend sits in the empty lower-left corner
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.3), sharey=True)
    for k, (ax, task) in enumerate(zip(axes, HORIZONS)):
        for r in FIG_RULES:
            p, rc, _ = curves[task][r]
            auc = res[(res.task == task) & (res.rule == r)]["PR_AUC"].iloc[0]
            ax.plot(rc, p, color=COLORS[r], lw=1.5, label=f"{r.replace('Graph WaveNet', 'GWN')} (AP {auc:.2f})")
        base = res[res.task == task]["events"].iloc[0] / (cube.T - cube.n_train) / cube.N
        ax.axhline(base, color="#444", ls=":", lw=0.8)
        ax.set_title(f"{HORIZONS[task]} day{'s' if HORIZONS[task] > 1 else ''} ahead", fontsize=10)
        ax.set_xlabel("recall", fontsize=9.5)
        ax.tick_params(labelsize=8.5)
        if k == 0:
            ax.legend(fontsize=7.2, frameon=False, loc="lower left", bbox_to_anchor=(0.03, 0.1),
                      handlelength=1.2, labelspacing=0.3)
        else:
            ax.legend(fontsize=8, frameon=False, loc="upper right")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("precision", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out / "figures" / "D_warning_pr.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
