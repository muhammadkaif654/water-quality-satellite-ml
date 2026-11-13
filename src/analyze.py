"""Phase 1, step 5: analysis of the ensemble and its base learners.

Follows Chen et al. (2026), Sections 2.5-2.6 and 3.3-3.6:
- Figure 6 / Section 3.3: spatiotemporal errors (station-level MAE, daily MAE,
  error percentiles, agreement between base learners);
- Figure 7 / Section 3.4: residual diagnostics (residuals vs fitted,
  distribution, per-station autocorrelation, Durbin-Watson, Ljung-Box,
  standardised residuals, Jarque-Bera, station x day error heatmap);
- Figure 8 / Section 3.5: feature importance (RF out-of-bag permutation
  importance, feature-target correlation, partial dependence, ensemble
  permutation importance, feature interactions);
- Figure 9 / Section 3.6: ablation (remove one base learner, single models)
  and weight sensitivity.

Requires steps 2-3 (saved models in results/models, predictions and
ensemble weights in results/).

Run from the repository root:
    python -m src.analyze
"""
from __future__ import annotations

from itertools import combinations

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.data import Standardizer, load_dataset
from src.ensemble import combine, inverse_mae_weights
from src.utils import ROOT, load_config, project_path

BASE = ["SVR", "GPR", "RF"]

# Values reported in the paper, for comparison
PAPER = {
    "station_mae_min": (0.0036, 13), "station_mae_max": (0.0150, 12),
    "high_error_stations": [12, 33, 29],
    "daily_mae_range": (0.0036, 0.0185),
    "median_error": 0.0007, "error_iqr": 0.0089, "p95_error": 0.0146,
    "inter_model_sd": 0.0030,
    "residual_mean": 0.000326, "residual_sd": 0.0082,
    "lag1_acf_mean": 0.23, "durbin_watson_mean": 1.46, "ljung_box_significant": 30,
    "beyond_2sd_pct": 2.25, "beyond_3sd_pct": 0.97,
    "rf_importance_pct": {"DO_max": 22.1, "cond_mean": 17.5, "cond_max": 11.2, "temp_mean": 10.0, "temp_max": 8.6},
    "ens_perm_importance_pct": {"DO_max": 29.4, "cond_mean": 10.2, "temp_mean": 9.7},
    "strongest_interaction": ("cond_mean", "DO_min", 0.31), "interactions_above_0.10": 15,
    "ablation_mae": {"Full ensemble": 0.0062, "Without RF": 0.0065, "Without GPR": 0.0064,
                     "Without SVR": 0.0062, "SVR only": 0.0068, "GPR only": 0.0066, "RF only": 0.0066},
    "ablation_delta_pct": {"Without RF": 4.43, "Without GPR": 1.90, "Without SVR": -0.88,
                           "SVR only": 9.15, "GPR only": 4.94, "RF only": 5.53},
}


# ---------------------------------------------------------------- helpers

def load_inputs(cfg):
    ds = load_dataset()
    scaler = Standardizer().fit(ds.X_train, ds.y_train)
    models = {}
    for m in BASE:
        path = ROOT / cfg["paths"]["models"] / f"{m.lower()}.joblib"
        if not path.exists():
            raise SystemExit(f"{path} not found: run `python -m src.train_base` first (step 2).")
        models[m] = joblib.load(path)
    w = pd.read_csv(ROOT / "results" / "tables" / "ensemble_weights.csv", index_col=0)
    pred = pd.read_csv(ROOT / "results" / "predictions" / "all_predictions_test.csv")
    return ds, scaler, models, w, pred


def ensemble_predict(X_raw, scaler, models, weights):
    Xs = scaler.transform(X_raw)
    return combine({m: scaler.inverse_target(models[m].predict(Xs)) for m in weights}, weights)


def pct(series: pd.Series) -> pd.Series:
    """Normalise importances to % of the total positive importance."""
    pos = series.clip(lower=0)
    return pos / pos.sum() * 100


# ---------------------------------------------------------------- Figure 8: features

def rf_oob_permutation_importance(rf, X, y, seed):
    """MATLAB-style OOB permuted predictor importance: per tree, increase in OOB MSE
    after permuting a feature; averaged over trees and divided by its SD."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    deltas = np.zeros((len(rf.estimators_), d))
    for t, (tree, samples) in enumerate(zip(rf.estimators_, rf.estimators_samples_)):
        oob = np.setdiff1d(np.arange(n), samples)
        Xo, yo = X[oob], y[oob]
        base = np.mean((tree.predict(Xo) - yo) ** 2)
        for j in range(d):
            Xp = Xo.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            deltas[t, j] = np.mean((tree.predict(Xp) - yo) ** 2) - base
    sd = deltas.std(axis=0, ddof=1)
    return deltas.mean(axis=0) / np.where(sd > 0, sd, 1)


def ensemble_permutation_importance(X_raw, y, scaler, models, weights, repeats, seed):
    rng = np.random.default_rng(seed)
    base = np.mean(np.abs(ensemble_predict(X_raw, scaler, models, weights) - y))
    imp = np.zeros(X_raw.shape[1])
    for j in range(X_raw.shape[1]):
        for _ in range(repeats):
            Xp = X_raw.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            imp[j] += np.mean(np.abs(ensemble_predict(Xp, scaler, models, weights) - y)) - base
    return imp / repeats


def partial_dependence(X_raw, feature_idx, scaler, models, weights, n_grid=20):
    lo, hi = np.percentile(X_raw[:, feature_idx], [5, 95])
    grid = np.linspace(lo, hi, n_grid)
    avg = []
    for v in grid:
        Xg = X_raw.copy()
        Xg[:, feature_idx] = v
        avg.append(ensemble_predict(Xg, scaler, models, weights).mean())
    return grid, np.array(avg)


def interaction_matrix(df: pd.DataFrame, features, target="pH"):
    """Conditional-correlation interaction strength (paper Section 2.5):
    how much corr(feature_i, pH) changes between the low and high halves of
    feature_j (split at its median), averaged over both directions."""
    d = len(features)
    M = np.zeros((d, d))
    for i, j in combinations(range(d), 2):
        s = []
        for a, b in [(i, j), (j, i)]:
            hi = df[features[b]] > df[features[b]].median()
            c_hi = df.loc[hi, features[a]].corr(df.loc[hi, target])
            c_lo = df.loc[~hi, features[a]].corr(df.loc[~hi, target])
            s.append(abs(np.nan_to_num(c_hi) - np.nan_to_num(c_lo)))
        M[i, j] = M[j, i] = np.mean(s)
    return pd.DataFrame(M, index=features, columns=features)


def figure8(ds, scaler, models, weights, cfg, figs, tabs, log):
    names = ds.feature_names
    seed = cfg["seed"]
    Xs_tr, ys_tr = scaler.transform(ds.X_train, ds.y_train)

    log("  RF out-of-bag permutation importance ...")
    rf_imp = pd.Series(rf_oob_permutation_importance(models["RF"], Xs_tr, ys_tr, seed), index=names)
    corr = ds.train[names].corrwith(ds.train.pH)
    log("  ensemble permutation importance (test set) ...")
    ens_imp = pd.Series(ensemble_permutation_importance(ds.X_test, ds.y_test, scaler, models, weights,
                                                        repeats=3, seed=seed), index=names)
    inter = interaction_matrix(ds.train, names)

    table = pd.DataFrame({
        "rf_oob_importance": rf_imp, "rf_oob_importance_pct": pct(rf_imp),
        "paper_rf_pct": pd.Series(PAPER["rf_importance_pct"]),
        "ensemble_perm_mae_increase": ens_imp, "ensemble_perm_pct": pct(ens_imp),
        "paper_ensemble_perm_pct": pd.Series(PAPER["ens_perm_importance_pct"]),
        "corr_with_pH": corr,
    }).loc[names]
    table.to_csv(tabs / "feature_importance.csv", float_format="%.6f")
    inter.to_csv(tabs / "feature_interactions.csv", float_format="%.4f")

    top2 = list(table.ensemble_perm_pct.sort_values(ascending=False).index[:2])
    rng = np.random.default_rng(seed)
    sample = ds.X_train[rng.choice(len(ds.X_train), 1000, replace=False)]
    log(f"  partial dependence for {top2} ...")
    pdp = {f: partial_dependence(sample, names.index(f), scaler, models, weights) for f in top2}

    fig, ax = plt.subplots(2, 3, figsize=(18, 10))
    o = table.rf_oob_importance_pct.sort_values()
    ax[0, 0].barh(o.index, o.values, color="#2f6db5")
    ax[0, 0].set(title="(a) RF out-of-bag permutation importance", xlabel="% of total")
    o = corr.reindex(corr.abs().sort_values().index)
    ax[0, 1].barh(o.index, o.values, color=["#c0392b" if v < 0 else "#2f6db5" for v in o.values])
    ax[0, 1].axvline(0, color="black", lw=0.8)
    ax[0, 1].set(title="(b, f) Feature-pH correlation (sign = effect direction)", xlabel="Pearson r")
    for f in top2:
        g, p = pdp[f]
        ax[0, 2].plot(g, p, marker="o", ms=3, label=f)
    ax[0, 2].set(title="(c) Partial dependence of the ensemble", xlabel="Feature value (as stored)",
                 ylabel="Predicted pH (normalised)")
    ax[0, 2].legend()
    o = table.ensemble_perm_pct.sort_values()
    ax[1, 0].barh(o.index, o.values, color="#2f6db5")
    ax[1, 0].set(title="(d) Ensemble permutation importance (test set)", xlabel="% of total MAE increase")
    im = ax[1, 1].imshow(inter.values, cmap="viridis")
    ax[1, 1].set_xticks(range(len(names)), names, rotation=90)
    ax[1, 1].set_yticks(range(len(names)), names)
    ax[1, 1].set_title("(e) Feature interaction strength")
    ax[1, 1].grid(False)
    fig.colorbar(im, ax=ax[1, 1])
    ax[1, 2].axis("off")
    ax[1, 2].text(0, 0.95, "Note on feature labels", fontsize=11, weight="bold", va="top")
    ax[1, 2].text(0, 0.85, "Labels are as stored in the dataset file. Our checks\n"
                           "(data/README.md) suggest the column labelled 'DO_max'\n"
                           "behaves like pH min, 'pH_min' like conductance and\n"
                           "'cond_mean' like DO max.", fontsize=10, va="top")
    fig.tight_layout()
    fig.savefig(figs / "fig8_feature_importance.png", dpi=150)
    plt.close(fig)

    iu = np.triu_indices(len(names), 1)
    vals = inter.values[iu]
    k = int(np.argmax(vals))
    strongest = (names[iu[0][k]], names[iu[1][k]], float(vals[k]))
    return table, strongest, int((vals > 0.10).sum()), len(vals)


# ---------------------------------------------------------------- Figures 6-7: errors

def ljung_box(x, lags=10):
    x = x - x.mean()
    n = len(x)
    denom = np.sum(x ** 2)
    r = np.array([np.sum(x[k:] * x[:-k]) / denom for k in range(1, lags + 1)])
    q = n * (n + 2) * np.sum(r ** 2 / (n - np.arange(1, lags + 1)))
    return q, stats.chi2.sf(q, lags), r[0]


def figures6_7(pred, figs, tabs):
    pred = pred.copy()
    pred["err"] = pred.pH - pred.Ensemble          # residual (observed - predicted)
    pred["abs_err"] = pred.err.abs()
    pred["test_day"] = pred.day - pred.day.min() + 1
    pred["inter_model_sd"] = pred[BASE].std(axis=1, ddof=0)

    station = pred.groupby("station").agg(mae=("abs_err", "mean"), ph_sd=("pH", "std")).reset_index()
    daily = pred.groupby("test_day").agg(mae=("abs_err", "mean")).reset_index()

    # Per-station residual autocorrelation
    diag = []
    for s, g in pred.sort_values("day").groupby("station"):
        e = g.err.to_numpy()
        q, p, r1 = ljung_box(e, 10)
        dw = np.sum(np.diff(e) ** 2) / np.sum(e ** 2)
        diag.append({"station": s, "lag1_acf": r1, "durbin_watson": dw, "ljung_box_Q": q, "ljung_box_p": p})
    diag = pd.DataFrame(diag)
    station = station.merge(diag, on="station")
    station.to_csv(tabs / "station_errors.csv", index=False, float_format="%.6f")
    daily.to_csv(tabs / "daily_errors.csv", index=False, float_format="%.6f")

    e = pred.err.to_numpy()
    z = (e - e.mean()) / e.std()
    jb = stats.jarque_bera(e)
    resid = {
        "residual_mean": e.mean(), "residual_sd": e.std(), "skewness": stats.skew(e),
        "excess_kurtosis": stats.kurtosis(e), "jarque_bera_p": jb.pvalue,
        "median_error": np.median(e), "error_iqr": np.subtract(*np.percentile(e, [75, 25])),
        "p95_abs_error": np.percentile(np.abs(e), 95),
        "beyond_2sd_pct": np.mean(np.abs(z) > 2) * 100, "beyond_3sd_pct": np.mean(np.abs(z) > 3) * 100,
        "inter_model_sd_mean": pred.inter_model_sd.mean(),
        "lag1_acf_mean": diag.lag1_acf.mean(), "durbin_watson_mean": diag.durbin_watson.mean(),
        "ljung_box_significant_stations": int((diag.ljung_box_p < 0.05).sum()),
    }

    # Figure 6: spatiotemporal
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 3)
    ax = fig.add_subplot(gs[0, :2])
    worst = station.nlargest(1, "mae").station.iloc[0]
    best = station.nsmallest(1, "mae").station.iloc[0]
    for s, c in [(best, "#2f6db5"), (worst, "#c0392b")]:
        g = pred[pred.station == s]
        ax.plot(g.test_day, g.pH, color=c, lw=1, label=f"Station {s} observed")
        ax.plot(g.test_day, g.Ensemble, color=c, lw=1, ls="--", alpha=0.8, label=f"Station {s} predicted")
    ax.set(title="(a) Observed vs predicted pH: best and worst station", xlabel="Test day", ylabel="pH (normalised)")
    ax.legend(fontsize=8, ncol=2)
    ax = fig.add_subplot(gs[0, 2])
    ax.bar(station.station, station.mae,
           color=["#c0392b" if s in station.nlargest(3, "mae").station.values else "#2f6db5" for s in station.station])
    ax.set(title="(b) MAE per station (red = 3 highest)", xlabel="Station", ylabel="MAE")
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(daily.test_day, daily.mae, lw=1)
    sl = stats.linregress(daily.test_day, daily.mae)
    ax.plot(daily.test_day, sl.intercept + sl.slope * daily.test_day, "r--", lw=1,
            label=f"trend slope {sl.slope:.2e}/day")
    ax.set(title="(c) Daily MAE over the test period", xlabel="Test day", ylabel="MAE")
    ax.legend(fontsize=8)
    ax = fig.add_subplot(gs[1, 1])
    q = np.arange(1, 100)
    ax.plot(q, np.percentile(np.abs(e), q))
    ax.axhline(resid["p95_abs_error"], color="r", ls="--", lw=1, label=f"95th pct {resid['p95_abs_error']:.4f}")
    ax.set(title="(d) Absolute error percentiles", xlabel="Percentile", ylabel="|error|")
    ax.legend(fontsize=8)
    ax = fig.add_subplot(gs[1, 2])
    ax.hist(pred.inter_model_sd, bins=60, color="#2f6db5")
    p90 = pred.inter_model_sd.quantile(0.9)
    ax.axvline(p90, color="r", ls="--", lw=1, label=f"90th pct {p90:.4f}")
    ax.set(title=f"(e) Base-learner disagreement (mean SD {resid['inter_model_sd_mean']:.4f})",
           xlabel="SD of SVR, GPR, RF predictions", ylabel="Samples")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figs / "fig6_spatiotemporal_errors.png", dpi=150)
    plt.close(fig)

    # Figure 7: error diagnosis
    fig, ax = plt.subplots(2, 3, figsize=(18, 10))
    ax[0, 0].scatter(pred.Ensemble, e, s=3, alpha=0.25)
    ax[0, 0].axhline(0, color="r", lw=1)
    ax[0, 0].set(title="(a) Residuals vs fitted", xlabel="Predicted pH", ylabel="Residual")
    ax[0, 1].hist(e, bins=120, density=True, color="#2f6db5", alpha=0.7)
    xs = np.linspace(np.percentile(e, 0.1), np.percentile(e, 99.9), 300)
    ax[0, 1].plot(xs, stats.norm.pdf(xs, e.mean(), e.std()), "r", lw=1.5, label="normal fit")
    ax[0, 1].set(title=f"(b) Residual distribution (mean {e.mean():.5f}, SD {e.std():.4f})",
                 xlabel="Residual", xlim=(xs[0], xs[-1]))
    ax[0, 1].legend(fontsize=8)
    ax[0, 2].bar(diag.station, diag.lag1_acf, color="#2f6db5")
    ax[0, 2].axhline(diag.lag1_acf.mean(), color="r", ls="--", lw=1, label=f"mean {diag.lag1_acf.mean():.2f}")
    ax[0, 2].set(title="(c) Lag-1 autocorrelation of residuals per station", xlabel="Station", ylabel="ACF(1)")
    ax[0, 2].legend(fontsize=8)
    ax[1, 0].scatter(np.arange(len(z)), z, s=2, alpha=0.3)
    for k in (2, 3):
        ax[1, 0].axhline(k, color="r" if k == 3 else "orange", ls="--", lw=1)
        ax[1, 0].axhline(-k, color="r" if k == 3 else "orange", ls="--", lw=1)
    ax[1, 0].set(title=f"(d) Standardised residuals ({resid['beyond_2sd_pct']:.2f}% beyond ±2σ, "
                       f"{resid['beyond_3sd_pct']:.2f}% beyond ±3σ)", xlabel="Sample", ylabel="z")
    bins = pd.qcut(pred.pH, 10, duplicates="drop")
    bq = pred.groupby(bins, observed=True).abs_err.mean()
    ax[1, 1].bar(range(len(bq)), bq.values, color="#2f6db5")
    ax[1, 1].set_xticks(range(len(bq)), [f"{iv.mid:.3f}" for iv in bq.index], rotation=45)
    ax[1, 1].set(title="(e) MAE by observed-pH decile", xlabel="Observed pH (bin centre)", ylabel="MAE")
    heat = pred.pivot(index="station", columns="test_day", values="abs_err")
    im = ax[1, 2].imshow(heat, aspect="auto", cmap="magma",
                         vmax=np.percentile(pred.abs_err, 99),
                         extent=[0.5, heat.shape[1] + 0.5, heat.index.max() + 0.5, heat.index.min() - 0.5])
    ax[1, 2].grid(False)
    ax[1, 2].set(title="(f) Absolute error: station x test day", xlabel="Test day", ylabel="Station")
    fig.colorbar(im, ax=ax[1, 2])
    fig.tight_layout()
    fig.savefig(figs / "fig7_error_diagnosis.png", dpi=150)
    plt.close(fig)

    return station, daily, resid


# ---------------------------------------------------------------- Figure 9: ablation

def figure9(pred, cv_mae, figs, tabs):
    y = pred.pH.to_numpy()
    mae = lambda p: float(np.mean(np.abs(y - p)))
    configs = {"Full ensemble": BASE, "Without RF": ["SVR", "GPR"], "Without GPR": ["SVR", "RF"],
               "Without SVR": ["GPR", "RF"], "SVR only": ["SVR"], "GPR only": ["GPR"], "RF only": ["RF"]}
    rows = []
    for name, members in configs.items():
        w = inverse_mae_weights({m: cv_mae[m] for m in members})   # weights recomputed from CV MAE
        p = combine({m: pred[m] for m in members}, w)
        rows.append({"configuration": name, "weights": ", ".join(f"{m} {w[m] * 100:.1f}%" for m in members),
                     "MAE": mae(p)})
    abl = pd.DataFrame(rows)
    full = abl.loc[abl.configuration == "Full ensemble", "MAE"].item()
    abl["delta_vs_full_pct"] = (abl.MAE - full) / full * 100
    abl["paper_MAE"] = abl.configuration.map(PAPER["ablation_mae"])
    abl["paper_delta_pct"] = abl.configuration.map(PAPER["ablation_delta_pct"])
    abl.to_csv(tabs / "ablation.csv", index=False, float_format="%.6f")

    # Weight sensitivity over the simplex (step 0.02)
    step = 0.02
    grid = []
    for ws in np.arange(0, 1 + 1e-9, step):
        for wg in np.arange(0, 1 - ws + 1e-9, step):
            wr = 1 - ws - wg
            grid.append({"w_SVR": ws, "w_GPR": wg, "w_RF": wr,
                         "MAE": mae(ws * pred.SVR + wg * pred.GPR + wr * pred.RF)})
    sens = pd.DataFrame(grid)
    sens.to_csv(tabs / "weight_sensitivity.csv", index=False, float_format="%.6f")
    best = sens.loc[sens.MAE.idxmin()]

    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    c = ["#7f8c8d" if n == "Full ensemble" else "#2f6db5" for n in abl.configuration]
    ax[0].bar(abl.configuration, abl.MAE, color=c, label="Ours")
    ax[0].scatter(abl.configuration, abl.paper_MAE, color="black", marker="D", zorder=3, label="Paper")
    ax[0].set(title="(a) Ablation: test MAE by configuration", ylabel="MAE",
              ylim=(min(abl.MAE.min(), abl.paper_MAE.min()) * 0.95, None))
    ax[0].tick_params(axis="x", rotation=30)
    ax[0].legend(fontsize=8)
    sub = abl[abl.configuration != "Full ensemble"]
    x = np.arange(len(sub))
    ax[1].bar(x - 0.2, sub.paper_delta_pct, 0.4, color="#9aa5b1", label="Paper")
    ax[1].bar(x + 0.2, sub.delta_vs_full_pct, 0.4, color="#2f6db5", label="Ours")
    ax[1].axhline(0, color="black", lw=0.8)
    ax[1].set_xticks(x, sub.configuration, rotation=30)
    ax[1].set(title="(b, c) MAE change vs full ensemble", ylabel="Δ MAE (%)")
    ax[1].legend(fontsize=8)
    piv = sens.pivot(index="w_GPR", columns="w_SVR", values="MAE")
    im = ax[2].imshow(piv.values, origin="lower", cmap="viridis_r", aspect="auto",
                      extent=[0, 1, 0, 1])
    ax[2].scatter(best.w_SVR, best.w_GPR, color="red", marker="*", s=150, label=f"best MAE {best.MAE:.5f}")
    w_full = inverse_mae_weights(cv_mae)
    ax[2].scatter(w_full["SVR"], w_full["GPR"], color="white", edgecolor="black", s=80,
                  label=f"CV weights, MAE {full:.5f}")
    ax[2].set(title="(d) Weight sensitivity (w_RF = 1 - w_SVR - w_GPR)", xlabel="w_SVR", ylabel="w_GPR")
    ax[2].grid(False)
    ax[2].legend(fontsize=8, loc="upper right")
    fig.colorbar(im, ax=ax[2], label="Test MAE")
    fig.tight_layout()
    fig.savefig(figs / "fig9_ablation.png", dpi=150)
    plt.close(fig)
    return abl, best, sens


# ---------------------------------------------------------------- main

def main():
    cfg = load_config()
    figs, tabs = project_path(cfg["paths"]["figures"]), project_path(cfg["paths"]["tables"])
    log = lambda s: print(s, flush=True)

    ds, scaler, models, wtab, pred = load_inputs(cfg)
    weights = wtab["weight"].to_dict()
    cv_mae = wtab["cv_mae_mean"].to_dict()

    log("Figure 8: feature importance ...")
    fi, strongest, n_strong, n_pairs = figure8(ds, scaler, models, weights, cfg, figs, tabs, log)
    log("Figures 6-7: spatiotemporal errors and residual diagnostics ...")
    station, daily, resid = figures6_7(pred, figs, tabs)
    log("Figure 9: ablation and weight sensitivity ...")
    abl, best, sens = figure9(pred, cv_mae, figs, tabs)

    st = station.sort_values("mae")
    top3 = station.nlargest(3, "mae")
    hi_sd = station.ph_sd.mean()
    lines = [
        "Phase 1 step 5: analysis (ensemble, test set)", "",
        "Spatiotemporal errors (Section 3.3):",
        f"  Station MAE: min {st.mae.iloc[0]:.4f} (station {st.station.iloc[0]}), "
        f"max {st.mae.iloc[-1]:.4f} (station {st.station.iloc[-1]}); paper min 0.0036 (13), max 0.0150 (12)",
        f"  Three highest-error stations: {list(top3.station)} (paper: 12, 33, 29); their pH SD "
        f"{top3.ph_sd.round(4).tolist()} vs network mean {hi_sd:.4f}",
        f"  Stations with MAE < 0.0080: {(station.mae < 0.008).sum()} of {len(station)}",
        f"  Daily MAE range: {daily.mae.min():.4f}-{daily.mae.max():.4f} (paper 0.0036-0.0185); "
        f"peak days {daily.nlargest(3, 'mae').test_day.tolist()} (paper: around 55-60, 85-90, 210-215)",
        f"  Median error {resid['median_error']:.4f} (paper 0.0007), IQR {resid['error_iqr']:.4f} (paper 0.0089), "
        f"95th pct |error| {resid['p95_abs_error']:.4f} (paper 0.0146)",
        f"  Mean base-learner SD {resid['inter_model_sd_mean']:.4f} (paper 0.0030)", "",
        "Residual diagnostics (Section 3.4):",
        f"  Mean {resid['residual_mean']:.6f} (paper 0.000326), SD {resid['residual_sd']:.4f} (paper 0.0082), "
        f"skew {resid['skewness']:.2f}, excess kurtosis {resid['excess_kurtosis']:.1f}, "
        f"Jarque-Bera p {resid['jarque_bera_p']:.2g}",
        f"  Beyond ±2σ {resid['beyond_2sd_pct']:.2f}% (paper 2.25%), beyond ±3σ {resid['beyond_3sd_pct']:.2f}% (paper 0.97%)",
        f"  Mean lag-1 ACF {resid['lag1_acf_mean']:.2f} (paper 0.23), mean Durbin-Watson "
        f"{resid['durbin_watson_mean']:.2f} (paper 1.46), Ljung-Box significant in "
        f"{resid['ljung_box_significant_stations']}/37 stations (paper 30/37)", "",
        "Feature importance (Section 3.5; labels as stored in the file):",
        fi[["rf_oob_importance_pct", "paper_rf_pct", "ensemble_perm_pct", "paper_ensemble_perm_pct",
            "corr_with_pH"]].sort_values("ensemble_perm_pct", ascending=False).round(2).to_string(),
        f"  Strongest interaction: {strongest[0]} x {strongest[1]} = {strongest[2]:.2f} "
        f"(paper: cond_mean x DO_min = 0.31); pairs > 0.10: {n_strong}/{n_pairs} (paper 15/55)", "",
        "Ablation (Section 3.6):",
        abl.round(5).to_string(index=False), "",
        f"Weight sensitivity: best weights SVR {best.w_SVR:.2f}, GPR {best.w_GPR:.2f}, RF {best.w_RF:.2f} "
        f"-> MAE {best.MAE:.5f}; share of weight grid with MAE < 0.0065: {(sens.MAE < 0.0065).mean() * 100:.1f}%",
    ]
    text = "\n".join(lines)
    (tabs / "analysis_summary.txt").write_text(text, encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    main()
