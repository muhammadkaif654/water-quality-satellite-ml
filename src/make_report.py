"""Phase 1, step 6: build the assets for the Overleaf report.

- Writes every results table as a LaTeX `tabular` in report/phase1/tables/
  directly from the CSV files in results/tables (no numbers typed by hand).
- Copies the figures used by the report into report/phase1/figures/.
- Computes one extra reference number used in the discussion: a naive
  persistence baseline (predict today's pH with the same station's pH
  yesterday).
- Zips report/phase1 into report/phase1_overleaf.zip for Overleaf
  ("New Project -> Upload Project").

Requires steps 1-5 and src/verify.py to have run.

Run from the repository root:
    python -m src.make_report
"""
from __future__ import annotations

import importlib.metadata as md
import platform
import shutil
import zipfile

import numpy as np
import pandas as pd

from src.data import load_dataset
from src.utils import ROOT, load_config

REPORT = ROOT / "report" / "phase1"
TABLES = REPORT / "tables"
FIGURES = REPORT / "figures"
RES = ROOT / "results" / "tables"

FIGURE_FILES = [
    "fig2_data_overview.png", "fig3_preprocessing.png", "fig5_model_comparison.png",
    "fig4b_ensemble_weights.png", "fig4def_ensemble_predictions.png", "fig10_cv_and_bootstrap.png",
    "fig6_spatiotemporal_errors.png", "fig7_error_diagnosis.png", "fig8_feature_importance.png",
    "fig9_ablation.png",
]

TEX_NAMES = {  # feature short name -> LaTeX
    "cond_max": r"cond\_max", "pH_max": r"pH\_max", "pH_min": r"pH\_min", "cond_min": r"cond\_min",
    "cond_mean": r"cond\_mean", "DO_max": r"DO\_max", "DO_mean": r"DO\_mean", "DO_min": r"DO\_min",
    "temp_mean": r"temp\_mean", "temp_min": r"temp\_min", "temp_max": r"temp\_max",
}


def f4(v) -> str:
    return "--" if pd.isna(v) else f"{v:.4f}"


def pval(p) -> str:
    if pd.isna(p):
        return "--"
    if p < 1e-3:
        m, e = f"{p:.2e}".split("e")
        return rf"${m}\times10^{{{int(e)}}}$"
    return f"{p:.3f}"


def sgn(v: float, nd: int = 2) -> str:
    """Signed number in math mode (proper minus sign)."""
    return f"${v:+.{nd}f}$"


def write(name: str, body: str) -> None:
    (TABLES / f"{name}.tex").write_text(body.strip() + "\n", encoding="utf-8")


def tabular(spec: str, header: str, rows: list[str]) -> str:
    return "\n".join([rf"\begin{{tabular}}{{{spec}}}", r"\toprule", header + r" \\", r"\midrule",
                      *[r + r" \\" for r in rows], r"\bottomrule", r"\end{tabular}"])


# ---------------------------------------------------------------- tables

def table_features(ds):
    likely = {"pH_min": "conductance", "cond_mean": "DO max", "DO_max": "pH min"}
    labels = pd.read_csv(RES / "feature_label_check.csv", index_col=0)
    rows = []
    for i, (short, full) in enumerate(zip(ds.feature_names, ds.feature_labels), start=1):
        quantity = full.split(",")[0].replace("Specific conductance", "Spec. conductance")
        stat = full[full.rfind("(") + 1:-1]
        rows.append(f"F{i} & {TEX_NAMES[short]} & {quantity} ({stat.lower()}) & "
                    f"{labels.loc[short, 'corr_with_pH_target']:.2f} & {likely.get(short, '--')}")
    return tabular("@{}cllrl@{}", r"No. & Name & Label in the file & $r$ with pH & Behaves like",
                   rows)


def table_preprocessing():
    t = pd.read_csv(RES / "explore_vs_paper.csv", index_col=0)
    names = {"train_samples": "Training samples", "test_samples": "Test samples",
             "pH_min": "pH min (normalised)", "pH_max": "pH max (normalised)", "pH_mean": "pH mean",
             "pH_std": "pH SD", "ks_p": "KS test $p$ (train vs test pH)", "pc1": "PC1 variance (\\%)",
             "pc2": "PC2 variance (\\%)", "corr_DO_max": "$r$(DO\\_max, pH)", "corr_pH_max": "$r$(pH\\_max, pH)"}
    rows = []
    for k, lab in names.items():
        p, o = t.loc[k, "paper"], t.loc[k, "ours"]
        if k.endswith("samples"):
            rows.append(f"{lab} & {int(p):,} & {int(o):,}")
        elif k == "ks_p":
            rows.append(f"{lab} & {p:.4f} & {pval(o) if o > 0 else '$<10^{-9}$'}")
        elif k in ("pc1", "pc2"):
            rows.append(f"{lab} & {p:.1f} & {o:.1f}")
        else:
            rows.append(f"{lab} & {p:.4f} & {o:.4f}" if k.startswith("corr") else f"{lab} & {p:.3f} & {o:.3f}")
    return tabular("@{}lrr@{}", "Quantity & Paper & Ours", rows)


def table_hyperparameters(cfg):
    m, e, c = cfg["models"], cfg["ensemble"], cfg["comparison_models"]
    t = c["tabnet"]
    rows = [
        rf"SVR & RBF kernel, $C={m['svr']['C']}$, $\varepsilon={m['svr']['epsilon']}$, $\gamma=1/d=1/11$",
        r"GPR & Squared exponential (isotropic) + noise; SR approx., active set "
        rf"{m['gpr']['active_set_size']}",
        rf"RF & {m['rf']['n_estimators']} trees, min. leaf {m['rf']['min_samples_leaf']}, "
        r"$\lceil\sqrt{d}\rceil=4$ features/split",
        rf"Ensemble & Inverse-MAE weights from {e['cv_folds']}-fold CV (contiguous days)",
        rf"LightGBM & {c['lightgbm']['n_estimators']} trees, lr {c['lightgbm']['learning_rate']}, "
        rf"{c['lightgbm']['num_leaves']} leaves (defaults)",
        rf"XGBoost & {c['xgboost']['n_estimators']} trees, lr {c['xgboost']['learning_rate']}, "
        rf"depth {c['xgboost']['max_depth']} (defaults)",
        rf"TabNet & $n_d=n_a={t['n_d']}$, {t['n_steps']} steps, $\le${t['max_epochs']} epochs, "
        rf"patience {t['patience']}",
        rf"All & Seed {cfg['seed']}; z-score on training data only",
    ]
    return tabular("@{}lp{6.2cm}@{}", "Model & Settings", rows)


def table_environment():
    # read versions from package metadata, so a library that cannot be loaded
    # (e.g. a DLL blocked by Windows) is still reported correctly
    libs = ["numpy", "scipy", "pandas", "scikit-learn", "lightgbm", "xgboost", "torch", "matplotlib",
            "pytorch-tabnet"]
    vers = []
    for lib in libs:
        try:
            vers.append(f"{lib} {md.version(lib)}" + (" (CPU)" if lib == "torch" else ""))
        except md.PackageNotFoundError:
            vers.append(f"{lib} (not installed)")
    rows = [
        f"Language & Python {platform.python_version()}",
        "Libraries & " + ", ".join(v.replace("+cpu", " (CPU)") for v in vers),
        "Hardware & Laptop CPU (Intel Core i7-13620H, 16 GB RAM); no GPU",
        f"OS & {platform.system()} {platform.release()}",
    ]
    return tabular("@{}lp{6.4cm}@{}", "Item & Details", rows)


def table_main_results():
    t = pd.read_csv(RES / "model_comparison_test.csv", index_col=0)
    order = ["SVR", "GPR", "RF", "Ensemble", "LightGBM", "XGBoost", "TabNet"]
    best = {k: (t.loc[order, k].idxmax() if k == "R2" else t.loc[order, k].idxmin()) for k in ["MAE", "RMSE", "R2", "MAPE"]}
    rows = []
    for mname in order:
        p = [t.loc[mname, f"paper_{k}"] for k in ["MAE", "RMSE", "R2", "MAPE"]]
        rows.append(f"{mname} & Paper & {p[0]:.4f} & {p[1]:.4f} & {p[2]:.4f} & {p[3]:.2f}")
        cells = []
        for k in ["MAE", "RMSE", "R2", "MAPE"]:
            v = f"{t.loc[mname, k]:.2f}" if k == "MAPE" else f"{t.loc[mname, k]:.4f}"
            cells.append(rf"\textbf{{{v}}}" if best[k] == mname else v)
        rows.append(" & Ours & " + " & ".join(cells))
    return tabular("@{}llrrrr@{}", r"Model & Source & MAE & RMSE & $R^2$ & MAPE (\%)", rows)


def table_cv_weights():
    cv = pd.read_csv(RES / "cv_fold_mae.csv", index_col=0)
    sp = pd.read_csv(RES / "cv_split_comparison.csv", index_col=0)
    rows = []
    for m in ["SVR", "GPR", "RF"]:
        rows.append(f"{m} & {cv.loc[m, 'mean']:.4f} $\\pm$ {cv.loc[m, 'std']:.4f} & {sp.loc[m, 'cv_mae_shuffled']:.4f} & "
                    f"{sp.loc[m, 'paper_cv_mae']:.4f} & {sp.loc[m, 'weight_contiguous_days'] * 100:.2f} & "
                    f"{sp.loc[m, 'weight_shuffled'] * 100:.2f} & {sp.loc[m, 'paper_weight'] * 100:.2f}")
    rows.append(f"Ensemble & {cv.loc['Ensemble', 'mean']:.4f} $\\pm$ {cv.loc['Ensemble', 'std']:.4f} & -- & "
                f"{cv.loc['Ensemble', 'paper_mean']:.4f} & -- & -- & --")
    head = (r"& \multicolumn{3}{c}{CV MAE} & \multicolumn{3}{c}{Weight (\%)} \\ \cmidrule(lr){2-4}\cmidrule(l){5-7}"
            "\nModel & Contig. & Shuff. & Paper & Contig. & Shuff. & Paper")
    return tabular("@{}lrrrrrr@{}", head, rows)


def table_bootstrap():
    b = pd.read_csv(RES / "bootstrap_ci.csv", index_col=0).sort_values("MAE_test")
    rows = [f"{m} & {r.MAE_test:.4f} & [{r.ci_low:.4f}, {r.ci_high:.4f}] & [{r.iqr_low:.4f}, {r.iqr_high:.4f}]"
            for m, r in b.iterrows()]
    rows.append(r"Ensemble (paper) & 0.0062 & [0.0060, 0.0066] & [0.0061, 0.0063]")
    return tabular("@{}lrcc@{}", r"Model & Test MAE & 95\% CI & IQR", rows)


def table_significance():
    t = pd.read_csv(RES / "table2_significance.csv")
    d = pd.read_csv(RES / "significance_daily_level.csv").set_index("comparison")
    rows = []
    for r in t.itertuples():
        rows.append(f"{r.comparison} & {pval(r.p_value)} & {pval(d.loc[r.comparison, 'p_value_daily'])} & "
                    f"{sgn(r.cohens_d, 3)} & {pval(r.paper_p)} & {sgn(r.paper_cohens_d, 3)}")
    head = (r"& \multicolumn{3}{c}{Ours} & \multicolumn{2}{c}{Paper} \\ \cmidrule(lr){2-4}\cmidrule(l){5-6}"
            "\nComparison & $p$ (sample) & $p$ (day) & $d$ & $p$ & $d$")
    return tabular("@{}lccrcr@{}", head, rows)


def table_spatiotemporal(pred: pd.DataFrame):
    st = pd.read_csv(RES / "station_errors.csv")
    daily = pd.read_csv(RES / "daily_errors.csv")
    e = (pred.pH - pred.Ensemble).to_numpy()
    z = (e - e.mean()) / e.std()
    top3 = st.nlargest(3, "mae").station.tolist()
    peaks = daily.nlargest(3, "mae").test_day.tolist()
    rows = [
        rf"Lowest station MAE & 0.0036 (st.\ 13) & {st.mae.min():.4f} (st.\ {int(st.loc[st.mae.idxmin(), 'station'])})",
        rf"Highest station MAE & 0.0150 (st.\ 12) & {st.mae.max():.4f} (st.\ {int(st.loc[st.mae.idxmax(), 'station'])})",
        rf"Three highest-error stations & 12, 33, 29 & {', '.join(str(int(s)) for s in top3)}",
        rf"Daily MAE range & 0.0036--0.0185 & {daily.mae.min():.4f}--{daily.mae.max():.4f}",
        rf"Highest-error test days & $\approx$55--60, 85--90 & {', '.join(str(int(p)) for p in sorted(peaks))}",
        rf"Median error / IQR & 0.0007 / 0.0089 & {np.median(e):.4f} / {np.subtract(*np.percentile(e, [75, 25])):.4f}",
        rf"95th pct.\ $|$error$|$ & 0.0146 & {np.percentile(np.abs(e), 95):.4f}",
        rf"Residual mean / SD & 0.00033 / 0.0082 & {e.mean():.5f} / {e.std():.4f}",
        rf"Beyond $\pm2\sigma$ / $\pm3\sigma$ (\%) & 2.25 / 0.97 & {np.mean(np.abs(z) > 2) * 100:.2f} / {np.mean(np.abs(z) > 3) * 100:.2f}",
        rf"Mean lag-1 ACF / Durbin--Watson & 0.23 / 1.46 & {st.lag1_acf.mean():.2f} / {st.durbin_watson.mean():.2f}",
        rf"Ljung--Box significant stations & 30/37 & {int((st.ljung_box_p < 0.05).sum())}/37",
    ]
    return tabular("@{}lll@{}", "Quantity & Paper & Ours", rows)


def table_feature_importance():
    t = pd.read_csv(RES / "feature_importance.csv", index_col=0).sort_values("ensemble_perm_pct", ascending=False)
    rows = []
    for f, r in t.iterrows():
        rows.append(f"{TEX_NAMES[f]} & {r.rf_oob_importance_pct:.1f} & "
                    f"{'--' if pd.isna(r.paper_rf_pct) else f'{r.paper_rf_pct:.1f}'} & {r.ensemble_perm_pct:.1f} & "
                    f"{'--' if pd.isna(r.paper_ensemble_perm_pct) else f'{r.paper_ensemble_perm_pct:.1f}'} & {sgn(r.corr_with_pH)}")
    head = (r"& \multicolumn{2}{c}{RF OOB (\%)} & \multicolumn{2}{c}{Ensemble perm.\ (\%)} & \\ "
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}" "\nFeature & Ours & Paper & Ours & Paper & $r$")
    return tabular("@{}lrrrrr@{}", head, rows)


def table_ablation():
    t = pd.read_csv(RES / "ablation.csv")
    boot = pd.read_csv(RES / "verify_ablation_bootstrap.csv").set_index("configuration")
    rows = []
    for r in t.itertuples():
        ci = (f"[{sgn(boot.loc[r.configuration, 'ci_low'])}, {sgn(boot.loc[r.configuration, 'ci_high'])}]"
              if r.configuration in boot.index else "--")
        delta = "--" if r.configuration == "Full ensemble" else sgn(r.delta_vs_full_pct)
        pdelta = "--" if pd.isna(r.paper_delta_pct) else sgn(r.paper_delta_pct)
        rows.append(f"{r.configuration} & {r.MAE:.5f} & {delta} & {ci} & {r.paper_MAE:.4f} & {pdelta}")
    head = (r"& \multicolumn{3}{c}{Ours} & \multicolumn{2}{c}{Paper} \\ \cmidrule(lr){2-4}\cmidrule(l){5-6}"
            "\nConfiguration & MAE & $\\Delta$\\% & 95\\% CI & MAE & $\\Delta$\\%")
    return tabular("@{}lrrcrr@{}", head, rows)


def table_robustness():
    seeds = pd.read_csv(RES / "verify_ablation_seeds.csv")
    qual = pd.read_csv(RES / "verify_ablation_svr_quality.csv")
    st = pd.read_csv(RES / "verify_svr_vs_rf_stations.csv")
    tune = pd.read_csv(RES / "verify_rf_tuning.csv", index_col=0)
    wf = pd.read_csv(RES / "verify_walk_forward.csv")
    lines = [l.strip() for l in (RES / "verify_summary.txt").read_text(encoding="utf-8").splitlines()]

    def line_starting(prefix: str) -> str:
        return next(l for l in lines if l.startswith(prefix))

    dm_line = line_starting("B3.")
    dm = dm_line.split("DM = ")[1].split(",")[0]
    dm_p = dm_line.split("p = ")[1].split(";")[0]
    shuffled = line_starting("shuffled (weights")
    sh = {k: shuffled.split(f"Without {k} ")[1].split("%")[0] for k in ["SVR", "RF"]}
    rev = line_starting("SVR MAE")
    rev_vals = {k.split()[0]: float(k.split()[-1]) for k in rev.split(", ")}
    dm_p_tex = dm_p.replace("e-", r"\times10^{-") + "}" if "e-" in dm_p else dm_p
    b6 = next(l for l in lines if l.startswith("SVR better in") and l.endswith("/5"))
    rf_best = tune.drop("SVR (paper settings)")
    weak = qual[(qual.gamma.astype(str) == "0.003") & (qual.epsilon == 0.1)].iloc[0]
    rows = [
        rf"Seeds for RF and GPR (6) & Removing SVR hurts most in {int((seeds.largest_drop == 'Without SVR').sum())}/6 runs",
        rf"Weights from shuffled CV & Without SVR {sgn(float(sh['SVR']))}\%, without RF {sgn(float(sh['RF']))}\%",
        rf"SVR weakened ($\gamma=0.003$) & SVR MAE {weak.SVR_mae:.4f}; without SVR {sgn(weak['Without SVR'])}\%, "
        rf"without RF {sgn(weak['Without RF'])}\%",
        rf"Wins per station & SVR better at {int((st.winner == 'SVR').sum())}/37 stations",
        rf"Diebold--Mariano (daily MAE) & DM $={dm}$, $p={dm_p_tex}$",
        rf"Tuned RF (18 settings, CV) & Best RF test MAE {rf_best.test_mae.min():.5f} vs SVR "
        rf"{tune.loc['SVR (paper settings)', 'test_mae']:.5f}",
        rf"Reverse time (train late, test early) & SVR {rev_vals['SVR']:.5f}, GPR {rev_vals['GPR']:.5f}, RF {rev_vals['RF']:.5f}",
        rf"Walk-forward ({len(wf)} windows of 60 days) & SVR beats RF in {int((wf.SVR_mae < wf.RF_mae).sum())}/{len(wf)}; "
        rf"removing SVR hurts more in {int((wf.without_SVR_pct > wf.without_RF_pct).sum())}/{len(wf)}",
        rf"80\% training subsets (5 runs) & {b6}",
    ]
    return tabular("@{}p{3.3cm}p{4.9cm}@{}", "Check & Result", rows)


def persistence_baseline(ds) -> dict:
    """Predict pH(t) at a station with that station's pH on day t-1 (test set)."""
    full = pd.concat([ds.train, ds.test]).sort_values(["station", "day"])
    full["prev"] = full.groupby("station").pH.shift(1)
    test = full[full.day >= ds.test.day.min()]
    mae = float(np.mean(np.abs(test.pH - test.prev)))
    return {"persistence_test_mae": mae}


def main():
    cfg = load_config()
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    needed = ["verify_summary.txt", "ablation.csv", "table2_significance.csv", "model_comparison_test.csv"]
    missing = [n for n in needed if not (RES / n).exists()]
    if missing:
        raise SystemExit(f"Missing results {missing}: run steps 1-5 and src/verify.py first.")

    ds = load_dataset()
    pred = pd.read_csv(ROOT / "results" / "predictions" / "all_predictions_test.csv")

    write("features", table_features(ds))
    write("preprocessing_check", table_preprocessing())
    write("hyperparameters", table_hyperparameters(cfg))
    write("environment", table_environment())
    write("main_results", table_main_results())
    write("cv_weights", table_cv_weights())
    write("bootstrap", table_bootstrap())
    write("significance", table_significance())
    write("spatiotemporal", table_spatiotemporal(pred))
    write("feature_importance", table_feature_importance())
    write("ablation", table_ablation())
    write("robustness", table_robustness())

    extra = persistence_baseline(ds)
    pd.Series(extra).to_csv(RES / "persistence_baseline.csv", header=["value"], float_format="%.6f")

    for f in FIGURE_FILES:
        shutil.copy2(ROOT / "results" / "figures" / f, FIGURES / f)

    zpath = REPORT.parent / "phase1_overleaf.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(REPORT.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(REPORT))
    print(f"Tables -> {TABLES}\nFigures -> {FIGURES}\nZip -> {zpath}")
    print(f"Persistence baseline test MAE: {extra['persistence_test_mae']:.5f}")


if __name__ == "__main__":
    main()
