"""Phase 1, step 4: statistical evaluation of all models on the test set.

Follows Chen et al. (2026), Sections 2.4, 3.2 and 3.6:
- test metrics (MAE, RMSE, R2, MAPE) for all models (Table 1);
- 5-fold cross-validation MAE, mean +/- SD (Figure 10a; folds from step 3);
- 95 % confidence intervals from a circular block bootstrap with 1000
  iterations and block size 5 (Figure 10b). A block is 5 consecutive test
  days with all 37 stations, so day-to-day dependence is preserved;
- Wilcoxon signed-rank tests on paired absolute errors for the 6 pairs of
  SVR, GPR, RF and the ensemble, with a Bonferroni correction
  (alpha = 0.05 / 6), plus Cohen's d (paired) and Cliff's delta (Table 2);
- ensemble prediction plots: training set, test set and residual Q-Q plot
  (Figure 4d-f).

Requires step 3 (results/predictions/all_predictions_*.csv, results/tables/cv_fold_mae.csv).

Run from the repository root:
    python -m src.evaluate
"""
from __future__ import annotations

from itertools import combinations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.metrics import all_metrics
from src.utils import ROOT, load_config, project_path

MODELS = ["SVR", "GPR", "RF", "Ensemble", "LightGBM", "XGBoost", "TabNet"]
TABLE2_MODELS = ["Ensemble", "SVR", "GPR", "RF"]

# Paper Table 2 (Wilcoxon W, p-value, Cohen's d) and Section 3.6 values
PAPER_TABLE2 = {
    ("Ensemble", "SVR"): (21_710_705, 1.09e-71, -0.178),
    ("Ensemble", "GPR"): (23_908_740, 5.28e-27, -0.095),
    ("Ensemble", "RF"): (24_219_537, 1.84e-22, -0.097),
    ("SVR", "GPR"): (28_778_285, 4.08e-7, 0.055),
    ("SVR", "RF"): (28_101_394, 4.16e-3, 0.040),
    ("GPR", "RF"): (26_940_514, 0.364, -0.007),
}
PAPER_BOOT_ENSEMBLE = {"ci_low": 0.0060, "ci_high": 0.0066, "iqr_low": 0.0061, "iqr_high": 0.0063}


def load_predictions(split: str) -> pd.DataFrame:
    path = ROOT / "results" / "predictions" / f"all_predictions_{split}.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found: run `python -m src.train_ensemble` first (step 3).")
    return pd.read_csv(path)


def block_bootstrap(test: pd.DataFrame, models, iterations: int, block: int, seed: int,
                    level: float = 95) -> tuple[pd.DataFrame, np.ndarray]:
    """Circular block bootstrap over test days. Returns CI table and MAE draws (iterations x models)."""
    days = np.sort(test.day.unique())
    n_days = len(days)
    abs_err = np.stack([np.abs(test[m] - test.pH).to_numpy() for m in models], axis=1)
    day_pos = np.searchsorted(days, test.day.to_numpy())
    # per-day sum of absolute errors and per-day sample counts
    day_sum = np.zeros((n_days, len(models)))
    np.add.at(day_sum, day_pos, abs_err)
    day_n = np.bincount(day_pos, minlength=n_days)

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n_days / block))
    draws = np.empty((iterations, len(models)))
    for b in range(iterations):
        starts = rng.integers(0, n_days, n_blocks)
        idx = ((starts[:, None] + np.arange(block)) % n_days).ravel()[:n_days]
        draws[b] = day_sum[idx].sum(axis=0) / day_n[idx].sum()

    a = (100 - level) / 2
    ci = pd.DataFrame({
        "MAE_test": [np.abs(test[m] - test.pH).mean() for m in models],
        "boot_mean": draws.mean(axis=0),
        "ci_low": np.percentile(draws, a, axis=0), "ci_high": np.percentile(draws, 100 - a, axis=0),
        "iqr_low": np.percentile(draws, 25, axis=0), "iqr_high": np.percentile(draws, 75, axis=0),
        "ci_width": np.percentile(draws, 100 - a, axis=0) - np.percentile(draws, a, axis=0),
    }, index=models)
    return ci, draws


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """P(a > b) - P(a < b) over all pairs, via the Mann-Whitney U statistic."""
    u = stats.mannwhitneyu(a, b, alternative="two-sided").statistic
    return float(2 * u / (len(a) * len(b)) - 1)


def significance(test: pd.DataFrame, pairs, alpha: float) -> pd.DataFrame:
    rows = []
    n_tests = len(pairs)
    for m1, m2 in pairs:
        e1, e2 = np.abs(test[m1] - test.pH).to_numpy(), np.abs(test[m2] - test.pH).to_numpy()
        d = e1 - e2
        w = stats.wilcoxon(e1, e2, zero_method="wilcox")
        paper = PAPER_TABLE2.get((m1, m2), (np.nan, np.nan, np.nan))
        rows.append({
            "comparison": f"{m1} vs {m2}",
            "mean_abs_err_diff": d.mean(),
            "wilcoxon_W": w.statistic, "p_value": w.pvalue,
            "significant": bool(w.pvalue < alpha / n_tests),
            "cohens_d": d.mean() / d.std(ddof=1),
            "cliffs_delta": cliffs_delta(e1, e2),
            "n_ties_dropped": int((d == 0).sum()),
            "paper_W": paper[0], "paper_p": paper[1], "paper_cohens_d": paper[2],
        })
    return pd.DataFrame(rows)


def fig_ensemble_predictions(train, test, out):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    for a, df, name in [(ax[0], train, "Training"), (ax[1], test, "Test")]:
        m = all_metrics(df.pH, df.Ensemble)
        a.scatter(df.pH, df.Ensemble, s=3, alpha=0.25)
        lo, hi = df.pH.min(), df.pH.max()
        a.plot([lo, hi], [lo, hi], "r--", lw=1)
        a.set(title=f"({'d' if name == 'Training' else 'e'}) {name} set: R² {m['R2']:.4f}, MAE {m['MAE']:.4f}",
              xlabel="Observed pH (normalised)", ylabel="Ensemble prediction")
    res = (test.pH - test.Ensemble).to_numpy()
    stats.probplot(res, dist="norm", plot=ax[2])
    ax[2].set_title("(f) Q-Q plot of test residuals")
    ax[2].get_lines()[0].set_markersize(2)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_robustness(cv: pd.DataFrame, ci: pd.DataFrame, out):
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8))
    base = ["SVR", "GPR", "RF", "Ensemble"]
    x = np.arange(len(base))
    ax[0].bar(x, cv.loc[base, "mean"], yerr=cv.loc[base, "std"], capsize=5, color="#2f6db5",
              label="Ours (contiguous-day folds), mean ± SD")
    ax[0].scatter(x, cv.loc[base, "paper_mean"], color="black", marker="D", zorder=3, label="Paper mean")
    ax[0].set_xticks(x, base)
    ax[0].set(ylabel="CV MAE", title="(a) 5-fold cross-validation MAE", ylim=(0.004, None))
    ax[0].legend(fontsize=8)

    order = ci.sort_values("MAE_test").index
    y = np.arange(len(order))
    ax[1].errorbar(ci.loc[order, "MAE_test"], y,
                   xerr=[ci.loc[order, "MAE_test"] - ci.loc[order, "ci_low"],
                         ci.loc[order, "ci_high"] - ci.loc[order, "MAE_test"]],
                   fmt="o", capsize=4, color="#2f6db5", label="Ours: test MAE, 95 % CI")
    e = list(order).index("Ensemble")
    ax[1].plot([PAPER_BOOT_ENSEMBLE["ci_low"], PAPER_BOOT_ENSEMBLE["ci_high"]], [e + 0.25, e + 0.25],
               color="black", lw=2, label="Paper: ensemble 95 % CI")
    ax[1].set_yticks(y, order)
    ax[1].set(xlabel="Test MAE", title="(b) Circular block bootstrap (1000 draws, 5-day blocks)")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    cfg = load_config()
    figs, tabs = project_path(cfg["paths"]["figures"]), project_path(cfg["paths"]["tables"])
    ev = cfg["evaluation"]
    bs, alpha = ev["bootstrap"], 0.05

    train, test = load_predictions("train"), load_predictions("test")
    cv_path = tabs / "cv_fold_mae.csv"
    if not cv_path.exists():
        raise SystemExit(f"{cv_path} not found: run `python -m src.train_ensemble` first (step 3).")
    cv = pd.read_csv(cv_path, index_col=0)

    # 1. Test metrics (Table 1)
    metrics = pd.DataFrame({m: all_metrics(test.pH, test[m]) for m in MODELS}).T

    # 2. Bootstrap confidence intervals (Figure 10b)
    ci, _ = block_bootstrap(test, MODELS, bs["iterations"], bs["block_size"], bs["seed"], bs["ci"])
    ci.to_csv(tabs / "bootstrap_ci.csv", float_format="%.6f")

    # 3. Significance tests (Table 2) + extra: ensemble vs the comparison models
    t2 = significance(test, list(combinations(TABLE2_MODELS, 2)), alpha)
    t2.to_csv(tabs / "table2_significance.csv", index=False, float_format="%.6g")
    extra = significance(test, [("Ensemble", m) for m in ["LightGBM", "XGBoost", "TabNet"]], alpha)
    extra.drop(columns=["paper_W", "paper_p", "paper_cohens_d"]) \
        .to_csv(tabs / "significance_ensemble_vs_comparison.csv", index=False, float_format="%.6g")

    # Day-level check: errors are autocorrelated, so also test daily mean absolute errors
    daily = test.assign(**{f"ae_{m}": (test[m] - test.pH).abs() for m in TABLE2_MODELS}) \
        .groupby("day")[[f"ae_{m}" for m in TABLE2_MODELS]].mean()
    daily_rows = []
    for m1, m2 in combinations(TABLE2_MODELS, 2):
        w = stats.wilcoxon(daily[f"ae_{m1}"], daily[f"ae_{m2}"])
        daily_rows.append({"comparison": f"{m1} vs {m2}", "n_days": len(daily),
                           "p_value_daily": w.pvalue, "significant": bool(w.pvalue < alpha / 6)})
    daily_t = pd.DataFrame(daily_rows)
    daily_t.to_csv(tabs / "significance_daily_level.csv", index=False, float_format="%.6g")

    # 4. Figures
    fig_ensemble_predictions(train, test, figs / "fig4def_ensemble_predictions.png")
    fig_robustness(cv, ci, figs / "fig10_cv_and_bootstrap.png")

    # 5. Summary
    show = t2[["comparison", "wilcoxon_W", "p_value", "significant", "cohens_d", "cliffs_delta",
               "paper_W", "paper_p", "paper_cohens_d"]]
    lines = [
        "Phase 1 step 4: statistical evaluation (test set, 10,434 samples)", "",
        "Test metrics:", metrics.round(4).to_string(), "",
        "5-fold CV MAE (contiguous-day folds, from step 3):",
        cv[["mean", "std", "paper_mean"]].round(4).to_string(), "",
        f"Circular block bootstrap ({bs['iterations']} draws, {bs['block_size']}-day blocks), 95 % CI of test MAE:",
        ci.round(4).to_string(),
        f"  Paper ensemble: 95 % CI {PAPER_BOOT_ENSEMBLE['ci_low']}-{PAPER_BOOT_ENSEMBLE['ci_high']}, "
        f"IQR {PAPER_BOOT_ENSEMBLE['iqr_low']}-{PAPER_BOOT_ENSEMBLE['iqr_high']}", "",
        f"Wilcoxon signed-rank on paired absolute errors, Bonferroni alpha = {alpha}/6 = {alpha / 6:.4f} (Table 2):",
        show.to_string(index=False, float_format=lambda v: f"{v:.4g}"), "",
        f"Ensemble vs comparison models (Bonferroni alpha = {alpha}/3):",
        extra[["comparison", "mean_abs_err_diff", "p_value", "significant", "cohens_d", "cliffs_delta"]]
        .to_string(index=False, float_format=lambda v: f"{v:.4g}"), "",
        "Day-level check (daily mean absolute error, 282 days; errors within a day are not independent):",
        daily_t.to_string(index=False, float_format=lambda v: f"{v:.4g}"),
    ]
    text = "\n".join(lines)
    (tabs / "evaluation_summary.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
