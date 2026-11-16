"""Robustness checks for two findings that differ from the paper.

Finding A (ablation): in our implementation, removing SVR from the ensemble
hurts most, whereas the paper found removing RF hurt most and removing SVR
slightly helped.
Finding B: SVR is a better standalone model than RF in our implementation.

Checks for A:
  A1  block-bootstrap 95 % CIs of the ablation deltas (2000 draws, 5-day blocks)
      and day-level Wilcoxon tests between configurations;
  A2  ablation with weights from both CV schemes (contiguous days, shuffled);
  A3  six random seeds for RF and GPR;
  A4  SVR quality: weaker SVR settings, down to the paper's accuracy level
      (paper weights are used for these variants, since the weights barely
      matter; see results/tables/weight_sensitivity.csv).
Checks for B:
  B1  all four metrics;
  B2  wins per station (sign test) and per month;
  B3  Diebold-Mariano test on daily MAE (Newey-West HAC variance);
  B4  RF tuned over 18 settings by contiguous-day CV (plus an oracle choice on
      the test set, which is optimistic for RF);
  B5  reverse time (train on the later 282 days, test on the earlier 423) and
      walk-forward windows over all 705 days (train on all days before the
      origin, test on the next 60), including an equal-weight ablation;
  B6  five runs on a random 80 % of training days;
  B7  leakage check: CV MAE under contiguous vs shuffled folds.

Requires steps 2-3 (saved predictions, CV tables). Takes about 10 minutes.

Run from the repository root:
    python -m src.verify
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR

from src.data import Standardizer, load_dataset
from src.ensemble import combine, cross_validate, inverse_mae_weights
from src.metrics import all_metrics
from src.models import SRGaussianProcess
from src.utils import ROOT, load_config, project_path

BASE = ["SVR", "GPR", "RF"]
CONFIGS = {"Full": BASE, "Without RF": ["SVR", "GPR"], "Without GPR": ["SVR", "RF"],
           "Without SVR": ["GPR", "RF"]}
PAPER_WEIGHT_MAE = {"SVR": 1 / 0.3326, "GPR": 1 / 0.3247, "RF": 1 / 0.3427}  # gives the paper's weights
SEEDS = [0, 1, 2, 3, 4, 42]
SVR_VARIANTS = [(g, e) for g in ["auto", 0.01, 0.003] for e in [0.1, 0.3, 0.5]]
RF_GRID = [dict(n_estimators=n, max_features=f, min_samples_leaf=l)
           for n in [100, 500] for f in [4, 6, 11] for l in [1, 5, 10]]
WALK_FORWARD_ORIGINS = [300, 360, 420, 480, 540, 600, 645]
WALK_FORWARD_HORIZON = 60


# ---------------------------------------------------------------- helpers

def mae(a, b) -> float:
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))


def make_svr(gamma="auto", epsilon=0.1):
    return SVR(kernel="rbf", C=1.0, epsilon=epsilon, gamma=gamma)


def make_rf(seed, **kw):
    params = {"n_estimators": 100, "min_samples_leaf": 5, "max_features": 4, **kw}
    return RandomForestRegressor(**params, n_jobs=-1, random_state=seed)


def make_gpr(seed):
    return SRGaussianProcess(active_set_size=500, n_restarts_optimizer=2, random_state=seed)


def fit_predict(model, Xtr, ytr, Xte):
    sc = Standardizer().fit(Xtr, ytr)
    Xs, ys = sc.transform(Xtr, ytr)
    return sc.inverse_target(model.fit(Xs, ys).predict(sc.transform(Xte)))


def ablation_pct(P: dict, y, weight_mae: dict | None = None) -> dict:
    """% change in MAE vs the full ensemble when each model is removed.
    Weights = inverse of `weight_mae`, recomputed for the remaining models (equal if None)."""
    wm = weight_mae or {k: 1.0 for k in P}
    full = mae(y, combine(P, inverse_mae_weights({k: wm[k] for k in P})))
    out = {}
    for drop in P:
        rest = {k: v for k, v in P.items() if k != drop}
        out[f"Without {drop}"] = (mae(y, combine(rest, inverse_mae_weights({k: wm[k] for k in rest}))) / full - 1) * 100
    return out


def diebold_mariano(d: np.ndarray):
    """DM statistic for a loss differential series d, Newey-West variance with lag T^(1/3)."""
    T = len(d)
    L = int(np.floor(T ** (1 / 3)))
    dc = d - d.mean()
    lrv = np.sum(dc ** 2) / T
    for k in range(1, L + 1):
        lrv += 2 * (1 - k / (L + 1)) * np.sum(dc[k:] * dc[:-k]) / T
    dm = d.mean() / np.sqrt(lrv / T)
    return dm, 2 * stats.norm.sf(abs(dm)), L


# ---------------------------------------------------------------- finding A

def check_ablation(ds, pred, cv_split, tabs, log):
    y = pred.pH.to_numpy()
    P = {m: pred[m].to_numpy() for m in BASE}
    out = []

    # A1: block bootstrap + day-level tests (contiguous-day CV weights, as in step 5)
    cvm = cv_split["cv_mae_contiguous_days"].to_dict()
    preds = {c: combine({m: P[m] for m in ms}, inverse_mae_weights({m: cvm[m] for m in ms}))
             for c, ms in CONFIGS.items()}
    days = pred.day.to_numpy()
    ud = np.unique(days)
    pos = np.searchsorted(ud, days)
    nd = len(ud)
    dn = np.bincount(pos, minlength=nd)
    dsum = {c: np.bincount(pos, weights=np.abs(y - p), minlength=nd) for c, p in preds.items()}
    rng = np.random.default_rng(0)
    nb = int(np.ceil(nd / 5))
    draws = {c: np.empty(2000) for c in CONFIGS}
    for b in range(2000):
        idx = ((rng.integers(0, nd, nb)[:, None] + np.arange(5)) % nd).ravel()[:nd]
        for c in CONFIGS:
            draws[c][b] = dsum[c][idx].sum() / dn[idx].sum()
    rows = []
    for c in ["Without RF", "Without GPR", "Without SVR"]:
        d = (draws[c] / draws["Full"] - 1) * 100
        rows.append({"configuration": c, "delta_pct": (mae(y, preds[c]) / mae(y, preds["Full"]) - 1) * 100,
                     "ci_low": np.percentile(d, 2.5), "ci_high": np.percentile(d, 97.5)})
    boot = pd.DataFrame(rows)
    boot.to_csv(tabs / "verify_ablation_bootstrap.csv", index=False, float_format="%.4f")
    worse = np.mean(draws["Without SVR"] > draws["Without RF"]) * 100
    daily = pd.DataFrame({c: dsum[c] / dn for c in CONFIGS})
    tests = []
    for a, b in [("Without SVR", "Without RF"), ("Without SVR", "Without GPR"),
                 ("Without RF", "Full"), ("Without SVR", "Full")]:
        tests.append(f"    {a} vs {b}: day-level Wilcoxon p = {stats.wilcoxon(daily[a], daily[b]).pvalue:.2g}, "
                     f"{a} worse on {np.mean(daily[a] > daily[b]) * 100:.0f}% of days")
    out += ["A1. Block bootstrap (2000 draws, 5-day blocks), % MAE change vs full ensemble:",
            boot.round(2).to_string(index=False),
            f"    'Without SVR' worse than 'Without RF' in {worse:.1f}% of draws", *tests, ""]

    # A2: weights from both CV schemes
    out.append("A2. Ablation with weights from each CV scheme:")
    for scheme in ["contiguous_days", "shuffled"]:
        w = cv_split[f"cv_mae_{scheme}"].to_dict()
        ab = ablation_pct(P, y, w)
        ws = inverse_mae_weights(w)
        out.append(f"    {scheme} (weights " + ", ".join(f"{m} {ws[m] * 100:.1f}%" for m in BASE) + "): "
                   + ", ".join(f"{k} {v:+.2f}%" for k, v in ab.items()))
    out.append("")

    # A3: seeds
    log("  A3: seeds ...")
    sc = Standardizer().fit(ds.X_train, ds.y_train)
    Xs, ys = sc.transform(ds.X_train, ds.y_train)
    Xte = sc.transform(ds.X_test)
    rows = []
    for s in SEEDS:
        Ps = {"SVR": P["SVR"],
              "GPR": sc.inverse_target(make_gpr(s).fit(Xs, ys).predict(Xte)),
              "RF": sc.inverse_target(make_rf(s).fit(Xs, ys).predict(Xte))}
        ab = ablation_pct(Ps, y, cvm)
        rows.append({"seed": s, "RF_mae": mae(y, Ps["RF"]), "GPR_mae": mae(y, Ps["GPR"]), **ab,
                     "largest_drop": max(ab, key=ab.get)})
    seeds = pd.DataFrame(rows)
    seeds.to_csv(tabs / "verify_ablation_seeds.csv", index=False, float_format="%.5f")
    out += ["A3. Six seeds for RF and GPR (SVR is deterministic):", seeds.round(5).to_string(index=False), ""]

    # A4: SVR quality
    log("  A4: SVR quality variants ...")
    rows = []
    for g, e in SVR_VARIANTS:
        p = sc.inverse_target(make_svr(g, e).fit(Xs, ys).predict(Xte))
        ab = ablation_pct({**P, "SVR": p}, y, PAPER_WEIGHT_MAE)
        rows.append({"gamma": g, "epsilon": e, "SVR_mae": mae(y, p), **ab, "largest_drop": max(ab, key=ab.get)})
    qual = pd.DataFrame(rows)
    qual.to_csv(tabs / "verify_ablation_svr_quality.csv", index=False, float_format="%.5f")
    out += ["A4. SVR quality vs ablation (paper weights; paper SVR MAE 0.0068, paper: without SVR -0.88%, "
            "without RF +4.43%):", qual.round(5).to_string(index=False), ""]
    return out


# ---------------------------------------------------------------- finding B

def check_svr_vs_rf(ds, pred, cv_split, cfg, tabs, log):
    y = pred.pH.to_numpy()
    seed = cfg["seed"]
    out = []

    # B1
    m = pd.DataFrame({k: all_metrics(y, pred[k]) for k in ["SVR", "RF"]}).T
    out += ["B1. Test metrics:", m.round(5).to_string(), ""]

    # B2
    pred = pred.assign(ae_SVR=(pred.SVR - pred.pH).abs(), ae_RF=(pred.RF - pred.pH).abs(),
                       month=pd.to_datetime(pred.date).dt.to_period("M"))
    st = pred.groupby("station")[["ae_SVR", "ae_RF"]].mean()
    st["winner"] = np.where(st.ae_SVR < st.ae_RF, "SVR", "RF")
    st.to_csv(tabs / "verify_svr_vs_rf_stations.csv", float_format="%.6f")
    wins = int((st.winner == "SVR").sum())
    size = pred.groupby("month").size()
    mo = pred.groupby("month")[["ae_SVR", "ae_RF"]].mean()[size >= 37 * 7]
    out += ["B2. Wins:",
            f"    stations: SVR better at {wins}/37 (sign test p = {stats.binomtest(wins, 37).pvalue:.2g}); "
            f"RF better at stations {list(st.index[st.winner == 'RF'])}",
            f"    months (>= 7 test days): SVR better in {(mo.ae_SVR < mo.ae_RF).sum()}/{len(mo)}",
            f"    samples: SVR error smaller in {np.mean(pred.ae_SVR < pred.ae_RF) * 100:.1f}%, "
            f"RF smaller in {np.mean(pred.ae_RF < pred.ae_SVR) * 100:.1f}%", ""]

    # B3
    daily = pred.groupby("day")[["ae_SVR", "ae_RF"]].mean()
    d = (daily.ae_SVR - daily.ae_RF).to_numpy()
    dm, p, lag = diebold_mariano(d)
    out += [f"B3. Diebold-Mariano (daily MAE, {len(d)} days, HAC lag {lag}): DM = {dm:.2f}, p = {p:.2g}; "
            f"SVR better on {np.mean(d < 0) * 100:.0f}% of days", ""]

    # B4
    log("  B4: RF tuning by CV (about 3 minutes) ...")
    X, Y, days = ds.X_train, ds.y_train, ds.train.day.to_numpy()
    names = [f"RF n{g['n_estimators']} f{g['max_features']} l{g['min_samples_leaf']}" for g in RF_GRID]
    models = {n: make_rf(seed, **g) for n, g in zip(names, RF_GRID)}
    models["SVR (paper settings)"] = make_svr()
    fm, _ = cross_validate(models, X, Y, days, 5, "contiguous_days", seed, log=lambda s: None)
    tune = pd.DataFrame({"cv_mae": {k: np.mean(v) for k, v in fm.items()}})
    tune["test_mae"] = np.nan
    for n, g in zip(names, RF_GRID):
        tune.loc[n, "test_mae"] = mae(y, fit_predict(make_rf(seed, **g), X, Y, ds.X_test))
    tune.loc["SVR (paper settings)", "test_mae"] = mae(y, pred.SVR)
    tune = tune.sort_values("cv_mae")
    tune.to_csv(tabs / "verify_rf_tuning.csv", float_format="%.6f")
    rf_only = tune.drop("SVR (paper settings)")
    out += [f"B4. RF tuned over {len(RF_GRID)} settings by contiguous-day CV:",
            tune.head(6).round(5).to_string(),
            f"    SVR CV rank: {list(tune.index).index('SVR (paper settings)') + 1} of {len(tune)}",
            f"    best-CV RF ({rf_only.index[0]}): test MAE {rf_only.test_mae.iloc[0]:.5f}; "
            f"best RF on the test set (oracle): {rf_only.test_mae.min():.5f}; SVR: {mae(y, pred.SVR):.5f}", ""]

    # B5a reverse time
    log("  B5: reverse time and walk-forward ...")
    yt = ds.y_train
    P = {"SVR": fit_predict(make_svr(), ds.X_test, ds.y_test, ds.X_train),
         "GPR": fit_predict(make_gpr(seed), ds.X_test, ds.y_test, ds.X_train),
         "RF": fit_predict(make_rf(seed), ds.X_test, ds.y_test, ds.X_train)}
    ab = ablation_pct(P, yt)
    out += ["B5a. Reverse time (train on the later 282 days, test on the earlier 423):",
            "    " + ", ".join(f"{k} MAE {mae(yt, v):.5f}" for k, v in P.items()),
            "    equal-weight ablation: " + ", ".join(f"{k} {v:+.2f}%" for k, v in ab.items()), ""]

    # B5b walk-forward
    allx = np.vstack([ds.X_train, ds.X_test])
    ally = np.concatenate([ds.y_train, ds.y_test])
    alld = np.concatenate([ds.train.day.to_numpy(), ds.test.day.to_numpy()])
    rows = []
    for origin in WALK_FORWARD_ORIGINS:
        tr = alld < origin
        te = (alld >= origin) & (alld < origin + WALK_FORWARD_HORIZON)
        P = {"SVR": fit_predict(make_svr(), allx[tr], ally[tr], allx[te]),
             "GPR": fit_predict(make_gpr(seed), allx[tr], ally[tr], allx[te]),
             "RF": fit_predict(make_rf(seed), allx[tr], ally[tr], allx[te])}
        yy = ally[te]
        ab = ablation_pct(P, yy)
        rows.append({"train_days": origin, "test_days": f"{origin}-{min(origin + WALK_FORWARD_HORIZON, 705) - 1}",
                     **{f"{k}_mae": mae(yy, v) for k, v in P.items()},
                     "without_SVR_pct": ab["Without SVR"], "without_RF_pct": ab["Without RF"],
                     "without_GPR_pct": ab["Without GPR"]})
        log(f"    window from day {origin} done")
    wf = pd.DataFrame(rows)
    wf.to_csv(tabs / "verify_walk_forward.csv", index=False, float_format="%.5f")
    out += [f"B5b. Walk-forward ({len(wf)} windows of {WALK_FORWARD_HORIZON} days, equal-weight ablation):",
            wf.round(5).to_string(index=False),
            f"    SVR beats RF in {(wf.SVR_mae < wf.RF_mae).sum()}/{len(wf)} windows; removing SVR hurts more "
            f"than removing RF in {(wf.without_SVR_pct > wf.without_RF_pct).sum()}/{len(wf)}", ""]

    # B6
    log("  B6: 80 % training subsets ...")
    rng = np.random.default_rng(0)
    ud = np.unique(days)
    rows = []
    for i in range(5):
        keep = np.isin(days, rng.choice(ud, int(0.8 * len(ud)), replace=False))
        rows.append({"run": i, "SVR_mae": mae(y, fit_predict(make_svr(), X[keep], Y[keep], ds.X_test)),
                     "RF_mae": mae(y, fit_predict(make_rf(i), X[keep], Y[keep], ds.X_test))})
    sub = pd.DataFrame(rows)
    out += ["B6. Five runs on a random 80% of training days:", sub.round(5).to_string(index=False),
            f"    SVR better in {(sub.SVR_mae < sub.RF_mae).sum()}/5", ""]

    # B7
    out.append("B7. CV MAE, contiguous-day vs shuffled folds (shuffled folds let neighbouring days leak):")
    for k in BASE:
        a, b = cv_split.loc[k, "cv_mae_contiguous_days"], cv_split.loc[k, "cv_mae_shuffled"]
        out.append(f"    {k}: {a:.5f} -> {b:.5f} ({(b / a - 1) * 100:+.1f}%)")
    out.append(f"    real future test MAE: SVR {mae(y, pred.SVR):.5f}, RF {mae(y, pred.RF):.5f}")
    return out


def main():
    cfg = load_config()
    tabs = project_path(cfg["paths"]["tables"])
    log = lambda s: print(s, flush=True)
    for p in [ROOT / "results" / "predictions" / "all_predictions_test.csv", tabs / "cv_split_comparison.csv"]:
        if not p.exists():
            raise SystemExit(f"{p} not found: run steps 2-3 first.")
    ds = load_dataset()
    pred = pd.read_csv(ROOT / "results" / "predictions" / "all_predictions_test.csv")
    cv_split = pd.read_csv(tabs / "cv_split_comparison.csv", index_col=0)

    t0 = time.time()
    log("Finding A: ablation ...")
    lines = ["Robustness checks (src/verify.py)", "",
             "Finding A: removing SVR hurts the ensemble most (paper: removing RF hurts most)", ""]
    lines += check_ablation(ds, pred, cv_split, tabs, log)
    log("Finding B: SVR vs RF ...")
    lines += ["Finding B: SVR is a better standalone model than RF", ""]
    lines += check_svr_vs_rf(ds, pred, cv_split, cfg, tabs, log)
    text = "\n".join(lines)
    (tabs / "verify_summary.txt").write_text(text, encoding="utf-8")
    print("\n" + text)
    print(f"\nDone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
