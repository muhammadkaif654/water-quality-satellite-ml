"""Phase 1, step 3: weighted ensemble and comparison models.

Follows Chen et al. (2026), Sections 2.3 and 3.2:
- 5-fold cross-validation of SVR, GPR and RF on the training set
  (standardisation refitted inside each fold);
- ensemble weights = inverse mean CV MAE, normalised (paper: RF 34.27 %,
  SVR 33.26 %, GPR 32.47 %);
- ensemble prediction = weighted average of the base models trained on the
  full training set (predictions saved by step 2);
- LightGBM and XGBoost trained for comparison;
- full Table 1 comparison and the paper's Figure 5 (bar charts of MAE, RMSE,
  R2, MAPE) and weight allocation (Figure 4b).

Requires step 2 to have run (results/predictions/base_predictions_*.csv).

Run from the repository root:
    python -m src.train_ensemble
"""
from __future__ import annotations

import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import Standardizer, load_dataset
from src.ensemble import combine, cross_validate, cv_folds, inverse_mae_weights
from src.metrics import all_metrics
from src.models import build_comparison_models, build_models
from src.utils import ROOT, load_config, project_path

BASE = ["SVR", "GPR", "RF"]
PAPER_WEIGHTS = {"RF": 0.3427, "SVR": 0.3326, "GPR": 0.3247}
PAPER_CV_MAE = {"SVR": 0.0056, "GPR": 0.0058, "RF": 0.0055, "Ensemble": 0.0053}  # Section 3.6
PAPER_TABLE1 = {
    "SVR": (0.0068, 0.0124, 0.8238, 1.01),
    "GPR": (0.0066, 0.0117, 0.8419, 0.97),
    "RF": (0.0066, 0.0115, 0.8473, 0.98),
    "Ensemble": (0.0062, 0.0113, 0.8533, 0.93),
    "LightGBM": (0.0063, 0.0111, 0.8581, 0.94),
    "XGBoost": (0.0064, 0.0113, 0.8547, 0.95),
    "TabNet": (0.0109, 0.0166, 0.6829, 1.63),
}
PAPER_ENSEMBLE_TRAIN = {"MAE": 0.0044, "R2": 0.9229}
METRICS = ["MAE", "RMSE", "R2", "MAPE"]


def load_base_predictions(split: str) -> pd.DataFrame:
    path = ROOT / "results" / "predictions" / f"base_predictions_{split}.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found: run `python -m src.train_base` first (step 2).")
    return pd.read_csv(path)


def plot_comparison(table: pd.DataFrame, weights: dict, out_metrics, out_weights):
    order = ["SVR", "GPR", "RF", "Ensemble", "LightGBM", "XGBoost", "TabNet"]
    fig, axes = plt.subplots(1, 4, figsize=(22, 4.8))
    x = np.arange(len(order))
    for ax, k in zip(axes, METRICS):
        ours = [table.loc[m, k] for m in order]
        paper = [PAPER_TABLE1[m][METRICS.index(k)] for m in order]
        ax.bar(x - 0.2, paper, 0.4, label="Paper", color="#9aa5b1")
        ax.bar(x + 0.2, ours, 0.4, label="Ours", color="#2f6db5")
        ax.set_xticks(x, order, rotation=30)
        ax.set_title(f"{k}{' (%)' if k == 'MAPE' else ''}")
        ax.set_ylim(min(ours + paper) * 0.9, max(ours + paper) * (1.02 if k == "R2" else 1.05))
    axes[0].legend()
    fig.suptitle("Test-set performance: ours vs paper (Table 1 / Figure 5)")
    fig.tight_layout()
    fig.savefig(out_metrics, dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(len(BASE))
    ax.bar(x - 0.2, [PAPER_WEIGHTS[m] * 100 for m in BASE], 0.4, label="Paper", color="#9aa5b1")
    ax.bar(x + 0.2, [weights[m] * 100 for m in BASE], 0.4, label="Ours", color="#2f6db5")
    for i, m in enumerate(BASE):
        ax.text(i + 0.2, weights[m] * 100 + 0.2, f"{weights[m] * 100:.2f}", ha="center", fontsize=8)
        ax.text(i - 0.2, PAPER_WEIGHTS[m] * 100 + 0.2, f"{PAPER_WEIGHTS[m] * 100:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x, BASE)
    ax.set(ylabel="Weight (%)", title="Ensemble weight allocation (Figure 4b)", ylim=(25, 40))
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_weights, dpi=150)
    plt.close(fig)


def main():
    cfg = load_config()
    figs, tabs = project_path(cfg["paths"]["figures"]), project_path(cfg["paths"]["tables"])
    preds_dir = project_path("results/predictions")
    e = cfg["ensemble"]

    ds = load_dataset()
    X, y, days = ds.X_train, ds.y_train, ds.train["day"].to_numpy()

    # 1. Cross-validation of the base learners -> weights
    print(f"5-fold CV ({e['cv_split']}) of the base learners ...", flush=True)
    base_models = build_models(cfg, n_features=X.shape[1])
    fold_mae, oof = cross_validate(base_models, X, y, days, e["cv_folds"], e["cv_split"], cfg["seed"])
    mean_mae = {m: float(np.mean(v)) for m, v in fold_mae.items()}
    weights = inverse_mae_weights(mean_mae)

    # Ensemble CV MAE per fold, from the out-of-fold predictions
    oof_ens = combine(oof, weights)
    fold_ids = np.zeros(len(y), dtype=int)
    for f, (_, va) in enumerate(cv_folds(days, e["cv_folds"], e["cv_split"], cfg["seed"]), start=1):
        fold_ids[va] = f
    fold_mae["Ensemble"] = [float(np.mean(np.abs(y[fold_ids == f] - oof_ens[fold_ids == f])))
                            for f in range(1, e["cv_folds"] + 1)]

    cv = pd.DataFrame(fold_mae, index=[f"fold_{i}" for i in range(1, e["cv_folds"] + 1)]).T
    cv["mean"], cv["std"] = cv.mean(axis=1), cv.std(axis=1, ddof=1)
    cv["paper_mean"] = [PAPER_CV_MAE.get(m, np.nan) for m in cv.index]
    cv.to_csv(tabs / "cv_fold_mae.csv", float_format="%.6f")

    w = pd.DataFrame({"cv_mae_mean": mean_mae, "weight": weights, "paper_weight": PAPER_WEIGHTS})
    w.to_csv(tabs / "ensemble_weights.csv", float_format="%.6f")

    # Sensitivity check: the other fold scheme, to show how the choice affects CV MAE and weights
    other = "shuffled" if e["cv_split"] == "contiguous_days" else "contiguous_days"
    print(f"5-fold CV ({other}) for comparison ...", flush=True)
    fold_mae_o, _ = cross_validate(base_models, X, y, days, e["cv_folds"], other, cfg["seed"],
                                   log=lambda s: None)
    mean_o = {m: float(np.mean(v)) for m, v in fold_mae_o.items()}
    weights_o = inverse_mae_weights(mean_o)
    split_cmp = pd.DataFrame({
        f"cv_mae_{e['cv_split']}": mean_mae, f"weight_{e['cv_split']}": weights,
        f"cv_mae_{other}": mean_o, f"weight_{other}": weights_o,
        "paper_cv_mae": {m: PAPER_CV_MAE[m] for m in BASE}, "paper_weight": PAPER_WEIGHTS,
    })
    split_cmp.to_csv(tabs / "cv_split_comparison.csv", float_format="%.6f")

    # 2. Ensemble = weighted average of the full-training-set base models (step 2)
    p_tr, p_te = load_base_predictions("train"), load_base_predictions("test")
    assert np.allclose(p_tr["pH"], ds.y_train) and np.allclose(p_te["pH"], ds.y_test)
    p_tr["Ensemble"] = combine({m: p_tr[m] for m in BASE}, weights)
    p_te["Ensemble"] = combine({m: p_te[m] for m in BASE}, weights)

    # 3. Comparison models
    scaler = Standardizer().fit(ds.X_train, ds.y_train)
    Xs_tr, ys_tr = scaler.transform(ds.X_train, ds.y_train)
    Xs_te = scaler.transform(ds.X_test)
    times = {}
    for name, model in build_comparison_models(cfg).items():
        print(f"Training {name} ...", flush=True)
        t0 = time.perf_counter()
        model.fit(Xs_tr, ys_tr)
        times[name] = time.perf_counter() - t0
        if hasattr(model, "best_epoch_"):
            print(f"  {name} early-stopped at best epoch {model.best_epoch_}", flush=True)
        p_tr[name] = scaler.inverse_target(model.predict(Xs_tr))
        p_te[name] = scaler.inverse_target(model.predict(Xs_te))

    models = ["SVR", "GPR", "RF", "Ensemble", "LightGBM", "XGBoost", "TabNet"]
    test = pd.DataFrame({m: all_metrics(ds.y_test, p_te[m]) for m in models}).T
    train = pd.DataFrame({m: all_metrics(ds.y_train, p_tr[m]) for m in models}).T
    table = test.copy()
    for i, k in enumerate(METRICS):
        table[f"paper_{k}"] = [PAPER_TABLE1[m][i] for m in table.index]
    table.to_csv(tabs / "model_comparison_test.csv", float_format="%.6f")
    train.to_csv(tabs / "model_comparison_train.csv", float_format="%.6f")
    p_tr.to_csv(preds_dir / "all_predictions_train.csv", index=False, float_format="%.8f")
    p_te.to_csv(preds_dir / "all_predictions_test.csv", index=False, float_format="%.8f")
    plot_comparison(test, weights, figs / "fig5_model_comparison.png", figs / "fig4b_ensemble_weights.png")

    # 4. Summary
    lines = ["Phase 1 step 3: weighted ensemble", "",
             "Cross-validation MAE per fold (pH scale):", cv.round(4).to_string(), "",
             "Ensemble weights (ours vs paper):",
             w.assign(weight=lambda d: (d.weight * 100).round(2),
                      paper_weight=lambda d: (d.paper_weight * 100).round(2)).round(5).to_string(), "",
             "Fold scheme sensitivity (CV MAE and weights under both schemes):",
             split_cmp.round(4).to_string(), "",
             "Test set (ours | paper):"]
    for m in table.index:
        ours = " ".join(f"{k} {table.loc[m, k]:.4f}" if pd.notna(table.loc[m, k]) else f"{k}   -   "
                        for k in METRICS)
        paper = " ".join(f"{table.loc[m, f'paper_{k}']:.4f}" for k in METRICS)
        lines.append(f"  {m:9s} {ours} | {paper}")
    lines += ["", f"Ensemble on the training set: MAE {train.loc['Ensemble', 'MAE']:.4f}, "
              f"R2 {train.loc['Ensemble', 'R2']:.4f} (paper: MAE {PAPER_ENSEMBLE_TRAIN['MAE']}, "
              f"R2 {PAPER_ENSEMBLE_TRAIN['R2']})",
              "Comparison model fit times (s): " + ", ".join(f"{k} {v:.2f}" for k, v in times.items())]
    text = "\n".join(lines)
    (tabs / "ensemble_summary.txt").write_text(text, encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    main()
