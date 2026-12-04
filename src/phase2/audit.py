"""Task A: leakage audit. How much do evaluation choices inflate accuracy on UCI 733?

The same models (the Chen et al. 2026 ensemble of SVR, GPR and RF with inverse-CV-MAE
weights, and LightGBM with the Phase 1 settings) are trained under six protocols that
differ only in the inputs, the target day and the split:

    (Verified against USGS: the target is the same day's MAXIMUM pH, and the inputs include that day's pH
    minimum and median; see src/phase2/verify_labels.py.)
    A1  published setup (Chen 2026): all 11 inputs, same-day target, time-ordered split
    A2  A1 with a random row split (common in the literature)
    A3  "no pH" by the FILE labels, random split (setup of Kenawy et al. 2026);
        the file's "DO_max" column is really the same-day pH MEDIAN, so pH is still an input
    A4  A3 with a time-ordered split
    A5  truly no pH input (corrected labels), time-ordered: an honest soft sensor
    A6  all 11 inputs of day t, target = pH of day t+1, time-ordered: an honest next-day forecast

Reference: persistence (pH tomorrow = pH today) for A6.

Run:  python -m src.phase2.audit            (about 10-20 minutes on a laptop CPU)
Out:  results/phase2/tables/A_leakage_audit_runs.csv, A_leakage_audit.csv
      results/phase2/figures/A_leakage_audit.png
"""
from __future__ import annotations

import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMRegressor
from sklearn.base import clone

from src.data import Standardizer
from src.ensemble import combine, cross_validate, inverse_mae_weights
from src.models import build_models
from src.phase2.data import FILE_LABEL_NON_PH_COLS, NON_PH_COLS, load_cube, make_tabular
from src.phase2.evaluation import metrics
from src.utils import ROOT, load_config

PROTOCOLS = [
    # id, label, feature columns, horizon, split
    ("A1", "Published setup: 11 inputs incl. same-day pH, time split", list(range(11)), 0, "time"),
    ("A2", "Same as A1 but random split", list(range(11)), 0, "random"),
    ("A3", "'No pH' by file labels (hidden pH median kept), random split", FILE_LABEL_NON_PH_COLS, 0, "random"),
    ("A4", "'No pH' by file labels (hidden pH median kept), time split", FILE_LABEL_NON_PH_COLS, 0, "time"),
    ("A5", "Honest soft sensor: no pH input at all, time split", NON_PH_COLS, 0, "time"),
    ("A6", "Honest next-day forecast from day-t inputs, time split", list(range(11)), 1, "time"),
]


def run_protocol(rows: pd.DataFrame, cols: list[str], split: str, seed: int, p1cfg: dict,
                 test_fraction: float, log) -> dict[str, np.ndarray | dict]:
    """Fit the Chen ensemble (+ members) and LightGBM; return test predictions and weights."""
    if split == "time":
        tr = rows["split"].to_numpy() == "train"
        te = ~tr
        cv_mode = "contiguous_days"
    else:
        rng = np.random.default_rng(seed)
        te = np.zeros(len(rows), bool)
        te[rng.choice(len(rows), int(round(test_fraction * len(rows))), replace=False)] = True
        tr = ~te
        cv_mode = "shuffled"
    X, y, days = rows[cols].to_numpy(), rows["y"].to_numpy(), rows["target_day"].to_numpy()
    cfg = dict(p1cfg, seed=seed)
    base = build_models(cfg, len(cols))
    fold_mae, _ = cross_validate(base, X[tr], y[tr], days[tr], p1cfg["ensemble"]["cv_folds"],
                                 cv_mode, seed, log=lambda m: None)
    weights = inverse_mae_weights({n: float(np.mean(v)) for n, v in fold_mae.items()})

    scaler = Standardizer().fit(X[tr], y[tr])
    Xtr, ytr = scaler.transform(X[tr], y[tr])
    Xte = scaler.transform(X[te])
    preds = {n: scaler.inverse_target(clone(m).fit(Xtr, ytr).predict(Xte)) for n, m in base.items()}
    preds["Ensemble"] = combine(preds, weights)
    lgb = LGBMRegressor(**p1cfg["comparison_models"]["lightgbm"], random_state=seed, n_jobs=-1, verbose=-1)
    preds["LightGBM"] = scaler.inverse_target(lgb.fit(Xtr, ytr).predict(Xte))
    return {"preds": preds, "y": y[te], "test_mask": te, "weights": weights}


def plot(summary: pd.DataFrame, persistence_mae: float, out):
    ens = summary[summary["model"] == "Ensemble"].set_index("protocol")
    order = [p[0] for p in PROTOCOLS]
    labels = [f"{p[0]}  {p[1]}" for p in PROTOCOLS]
    vals = ens.loc[order, "MAE_mean"].to_numpy()
    errs = ens.loc[order, "MAE_sd"].fillna(0).to_numpy()
    leaky = {"A1": True, "A2": True, "A3": True, "A4": True, "A5": False, "A6": False}
    colors = ["#B4413C" if leaky[p] else "#2A7F86" for p in order]
    fig, ax = plt.subplots(figsize=(9.6, 4.2))
    yy = np.arange(len(order))[::-1]
    ax.barh(yy, vals, xerr=errs, color=colors, height=0.62, capsize=3, error_kw={"lw": 0.8})
    for yi, v, e in zip(yy, vals, errs):
        ax.text(v + e + 0.00025, yi, f"{v:.4f}", va="center", fontsize=8.5)
    ax.axvline(persistence_mae, color="#444", ls="--", lw=1)
    ax.text(persistence_mae + 0.0002, -0.75, f"persistence for A6 (pH tomorrow = pH today): {persistence_mae:.4f}",
            fontsize=7.8, color="#444", va="center")
    ax.set_yticks(yy, labels, fontsize=8.5)
    ax.set_ylim(-1.1, len(order) - 0.5)
    ax.set_xlabel("Test MAE of the Chen et al. ensemble (normalised pH scale)")
    ax.set_xlim(0, max(vals) * 1.32)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Leakage audit: same models, different evaluation choices", fontsize=10.5, loc="left", pad=22)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#B4413C", label="uses same-day pH of the target day"),
                       Patch(color="#2A7F86", label="honest (no same-day pH)")],
              fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False,
              borderaxespad=0.1)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    p2 = yaml.safe_load(open(ROOT / "configs" / "phase2.yaml", encoding="utf-8"))
    p1 = load_config()
    out = ROOT / p2["paths"]["out"]
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    cube = load_cube(str(ROOT / p2["paths"]["dataset"]))
    log = print

    runs, persistence_mae = [], None
    for pid, label, fcols, h, split in PROTOCOLS:
        rows = make_tabular(cube, h, fcols, lags=[0], calendar=False)
        cols = [f"{cube.names[c]}_l0" for c in fcols]
        seeds = p2["audit"]["shuffled_seeds"] if split == "random" else [p2["seed"]]
        for seed in seeds:
            t0 = time.time()
            r = run_protocol(rows, cols, split, seed, p1, p2["audit"]["random_test_fraction"], log)
            for name, p in r["preds"].items():
                runs.append({"protocol": pid, "label": label, "split": split, "horizon": h,
                             "n_features": len(cols), "seed": seed, "model": name,
                             "n_test": int(r["test_mask"].sum()), **metrics(r["y"], p)})
            if pid == "A6":
                persistence_mae = metrics(rows.loc[r["test_mask"], "y"],
                                          rows.loc[r["test_mask"], "persistence"])["MAE"]
            ens = metrics(r["y"], r["preds"]["Ensemble"])
            log(f"{pid} seed {seed}: ensemble MAE {ens['MAE']:.5f}  RMSE {ens['RMSE']:.5f}  "
                f"weights " + ", ".join(f"{k} {v:.3f}" for k, v in r["weights"].items())
                + f"  ({time.time() - t0:.0f}s)")
    runs = pd.DataFrame(runs)
    runs.to_csv(out / "tables" / "A_leakage_audit_runs.csv", index=False)

    summary = (runs.groupby(["protocol", "label", "split", "horizon", "n_features", "model"], sort=False)
               [["MAE", "RMSE", "R2"]].agg(["mean", "std"]))
    summary.columns = [f"{a}_{'mean' if b == 'mean' else 'sd'}" for a, b in summary.columns]
    summary = summary.reset_index()
    a1 = summary[(summary.protocol == "A1") & (summary.model == "Ensemble")]["MAE_mean"].iloc[0]
    summary["MAE_vs_A1_pct"] = 100 * (summary["MAE_mean"] / a1 - 1)
    summary.loc[len(summary)] = {"protocol": "A6", "label": "Reference: persistence, pH(t+1) = pH(t)",
                                 "split": "time", "horizon": 1, "n_features": 0, "model": "Persistence",
                                 "MAE_mean": persistence_mae, "MAE_vs_A1_pct": 100 * (persistence_mae / a1 - 1)}
    summary.to_csv(out / "tables" / "A_leakage_audit.csv", index=False, float_format="%.6f")
    plot(summary, persistence_mae, out / "figures" / "A_leakage_audit.png")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary[["protocol", "model", "MAE_mean", "MAE_sd", "RMSE_mean", "R2_mean", "MAE_vs_A1_pct"]]
              .round(5).to_string(index=False))


if __name__ == "__main__":
    main()
