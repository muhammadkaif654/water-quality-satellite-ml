"""Phase 1, step 2: train the three base learners (SVR, GPR, RF).

Follows Chen et al. (2026), Sections 2.1-2.2 and 3.2:
- z-score features and pH with training-set statistics;
- fit SVR, GPR and RF on the 15,651 training samples, timing each fit;
- predict the training and test sets and map predictions back to the pH scale;
- report MAE, RMSE, R2 and MAPE next to the paper's Table 1.

Run from the repository root:
    python -m src.train_base
Outputs:
    results/tables/base_models_metrics.csv     train + test metrics, with the paper's values
    results/tables/base_models_training_time.csv
    results/predictions/base_predictions_train.csv / _test.csv   (used by later steps)
    results/figures/fig_base_models_test_predictions.png
    results/models/<model>.joblib               (not committed)
"""
from __future__ import annotations

import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import Standardizer, load_dataset
from src.metrics import all_metrics
from src.models import build_models
from src.utils import load_config, project_path

# Paper Table 1 (test set) and Section 3.2 (training times, seconds)
PAPER_TEST = {
    "SVR": {"MAE": 0.0068, "RMSE": 0.0124, "R2": 0.8238, "MAPE": 1.01},
    "GPR": {"MAE": 0.0066, "RMSE": 0.0117, "R2": 0.8419, "MAPE": 0.97},
    "RF": {"MAE": 0.0066, "RMSE": 0.0115, "R2": 0.8473, "MAPE": 0.98},
}
PAPER_TIME = {"SVR": 3.63, "GPR": 21.85, "RF": 5.74}


def plot_predictions(y_test, preds, metrics, out):
    fig, axes = plt.subplots(1, len(preds), figsize=(5 * len(preds), 4.6), sharex=True, sharey=True)
    lo, hi = y_test.min(), y_test.max()
    for ax, (name, p) in zip(axes, preds.items()):
        ax.scatter(y_test, p, s=3, alpha=0.25)
        ax.plot([lo, hi], [lo, hi], "r--", lw=1)
        m = metrics[name]
        ax.set(title=f"{name}: R² {m['R2']:.4f}, MAE {m['MAE']:.4f}",
               xlabel="Observed pH (normalised)", ylabel="Predicted pH (normalised)")
    fig.suptitle("Base learners on the test set (10,434 samples)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    cfg = load_config()
    figs, tabs = project_path(cfg["paths"]["figures"]), project_path(cfg["paths"]["tables"])
    preds_dir, models_dir = project_path("results/predictions"), project_path(cfg["paths"]["models"])

    ds = load_dataset()
    scaler = Standardizer().fit(ds.X_train, ds.y_train)
    X_tr, y_tr = scaler.transform(ds.X_train, ds.y_train)
    X_te = scaler.transform(ds.X_test)

    models = build_models(cfg, n_features=X_tr.shape[1])
    rows, times = [], []
    pred_tr = ds.train[["day", "date", "station", "pH"]].copy()
    pred_te = ds.test[["day", "date", "station", "pH"]].copy()

    for name, model in models.items():
        print(f"Training {name} ...", flush=True)
        t0 = time.perf_counter()
        model.fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0

        p_tr = scaler.inverse_target(model.predict(X_tr))
        p_te = scaler.inverse_target(model.predict(X_te))
        pred_tr[name], pred_te[name] = p_tr, p_te

        m_tr, m_te = all_metrics(ds.y_train, p_tr), all_metrics(ds.y_test, p_te)
        for split, m in [("train", m_tr), ("test", m_te)]:
            rows.append({"model": name, "split": split, **m})
        times.append({"model": name, "fit_seconds": round(fit_s, 2), "paper_seconds": PAPER_TIME[name]})
        print(f"  fit {fit_s:.1f}s | test MAE {m_te['MAE']:.4f} RMSE {m_te['RMSE']:.4f} "
              f"R2 {m_te['R2']:.4f} MAPE {m_te['MAPE']:.2f}%", flush=True)
        joblib.dump(model, models_dir / f"{name.lower()}.joblib")

    rf = models["RF"]
    print(f"RF out-of-bag R2 (standardised target): {rf.oob_score_:.4f}")
    gpr = models["GPR"]
    print(f"GPR kernel fitted on the active set: {gpr.kernel_}")

    metrics = pd.DataFrame(rows)
    test = metrics[metrics.split == "test"].set_index("model")
    for k in ["MAE", "RMSE", "R2", "MAPE"]:
        metrics[f"paper_{k}"] = [PAPER_TEST[r.model][k] if r.split == "test" else np.nan
                                 for r in metrics.itertuples()]
    metrics.to_csv(tabs / "base_models_metrics.csv", index=False, float_format="%.6f")
    pd.DataFrame(times).to_csv(tabs / "base_models_training_time.csv", index=False)
    pred_tr.to_csv(preds_dir / "base_predictions_train.csv", index=False, float_format="%.8f")
    pred_te.to_csv(preds_dir / "base_predictions_test.csv", index=False, float_format="%.8f")
    plot_predictions(ds.y_test, {n: pred_te[n].to_numpy() for n in models},
                     test.to_dict("index"), figs / "fig_base_models_test_predictions.png")

    cmp = []
    for name in models:
        for k in ["MAE", "RMSE", "R2", "MAPE"]:
            cmp.append({"model": name, "metric": k, "paper": PAPER_TEST[name][k], "ours": test.loc[name, k]})
    print("\nTest set, ours vs paper (Table 1):")
    print(pd.DataFrame(cmp).pivot(index="model", columns="metric", values=["paper", "ours"])
          .round(4).to_string())
    print("\nTraining times (s):")
    print(pd.DataFrame(times).to_string(index=False))


if __name__ == "__main__":
    main()
