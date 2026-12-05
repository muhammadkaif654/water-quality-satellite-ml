"""Task D (part 1): conformal prediction intervals for pH forecasts and the soft sensor.

Point model: LightGBM with lags (the strongest Phase 2 baseline), with the hyperparameters chosen in
src/phase2/baselines.py, refit on the FIT days only (target days 0..362), so that the calibration days
(363..422) give out-of-sample residuals. Test days: 423..704.

Interval methods (nominal coverage 1 - alpha, default 90 %):
    QR         LightGBM quantile regression (5 % and 95 %), no conformal step
    Split      split conformal, one global residual quantile
    Mondrian   split conformal with a separate quantile for every station
    LW         locally weighted split conformal: |residual| / sigma(x), where sigma(x) is a LightGBM
               model of the expected absolute error trained on out-of-fold residuals (Lei et al. 2018)
    CQR        conformalized quantile regression (Romano et al. 2019)
    Rolling-LW online: LW scores of the last `window` days whose outcome is already known when the
               forecast is made (a forecast for day d made h days earlier only sees outcomes <= d - h)
    ACI-LW     Rolling-LW + adaptive conformal inference (Gibbs and Candes 2021): each station's
               miscoverage level is nudged after every revealed outcome, alpha_s <- alpha_s + gamma (alpha - err)

Metrics: coverage, mean width, Winkler interval score, coverage on abnormal-pH days (excursions outside
the station's normal training range), worst-station coverage, worst 30-day rolling coverage.

Also saved per test row: p_event, the probability of an abnormal-pH day from the online conformal
predictive distribution (used by src/phase2/warning.py).

Run:  python -m src.phase2.uncertainty            (python -m src.phase2.uncertainty --figure: redraw Fig. 2 only)
Out:  results/phase2/tables/D_conformal.csv, D_conformal_gamma.csv, D_conformal_by_station.csv
      results/phase2/predictions/D_intervals_<task>.csv.gz
      results/phase2/figures/D_conformal_coverage_width.png, D_rolling_coverage.png, D_example_station.png
"""
from __future__ import annotations

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMRegressor

from src.phase2.data import NON_PH_COLS, load_cube, make_tabular
from src.utils import ROOT

TASKS = {"B_h1": 1, "B_h3": 3, "B_h7": 7, "C_soft": 0}
METHODS = ["QR", "Split", "Mondrian", "LW", "CQR", "Rolling-LW", "ACI-LW"]
COLORS = {"QR": "#9E9E9E", "Split": "#C9A227", "Mondrian": "#8C6BB1", "LW": "#4E79A7", "CQR": "#E15759",
          "Rolling-LW": "#59A14F", "ACI-LW": "#1F3A5F"}


# ------------------------------------------------------------------ data and point models

def task_rows(cube, task: str, p2: dict) -> tuple[pd.DataFrame, list[str]]:
    h = TASKS[task]
    if h > 0:
        fc = p2["forecast"]
        rows = make_tabular(cube, h, list(range(11)), lags=fc["lags"], ph_history=True, rolling=fc["rolling"],
                            spatial=False, calendar=True, val_days=p2["data"]["val_days"])
    else:
        rows = make_tabular(cube, 0, NON_PH_COLS, lags=p2["soft_sensor"]["lags"], calendar=True,
                            val_days=p2["data"]["val_days"])
    cols = ["station"] + [c for c in rows.columns if c not in
                          ("origin", "target_day", "station", "group", "y", "persistence", "split", "is_val")]
    return rows, cols


def lgb_params(task: str) -> dict:
    tun = pd.read_csv(ROOT / "results" / "phase2" / "tables" / "B_C_lightgbm_tuning.csv")
    name = f"B_h{TASKS[task]} LightGBM (lags)" if task.startswith("B") else "C LightGBM (lags)"
    r = tun[(tun["model"] == name) & (tun["chosen"] == True)].iloc[0]           # noqa: E712
    p2 = yaml.safe_load(open(ROOT / "configs" / "phase2.yaml", encoding="utf-8"))["lightgbm"]
    return dict(num_leaves=int(r["num_leaves"]), min_child_samples=int(r["min_child_samples"]),
                objective=r["objective"], n_estimators=int(r["best_iteration"]),
                learning_rate=p2["learning_rate"], subsample=p2["subsample"], subsample_freq=p2["subsample_freq"],
                colsample_bytree=p2["colsample_bytree"], n_jobs=-1, verbose=-1)


def as_X(rows: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    X = rows[cols].copy()
    X["station"] = X["station"].astype("category")
    return X


def fit_predict(X, y, fit, params, seeds, **override) -> np.ndarray:
    preds = []
    for s in seeds:
        m = LGBMRegressor(**{**params, **override}, random_state=s).fit(X[fit], y[fit])
        preds.append(m.predict(X))
    return np.mean(preds, axis=0)


def scale_model(X, y, fit, days, params, seed, folds=5) -> np.ndarray:
    """sigma(x): expected |residual|, learned from out-of-fold residuals on the fit days."""
    fit_idx = np.flatnonzero(fit)
    blocks = np.array_split(np.unique(days[fit_idx]), folds)
    oof = np.full(len(y), np.nan)
    for b in blocks:
        va = fit_idx[np.isin(days[fit_idx], b)]
        tr = np.setdiff1d(fit_idx, va)
        m = LGBMRegressor(**params, random_state=seed).fit(X.iloc[tr], y[tr])
        oof[va] = np.abs(y[va] - m.predict(X.iloc[va]))
    floor = max(np.percentile(oof[fit_idx], 10), 1e-4)
    sm = LGBMRegressor(**{**params, "objective": "l2"}, random_state=seed).fit(X[fit], oof[fit])
    return np.maximum(sm.predict(X), floor)


# ------------------------------------------------------------------ conformal helpers

def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    s = np.sort(np.asarray(scores))
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return float(s[min(k, n) - 1]) if k <= n else float(s[-1] * 1.5)


def online_intervals(df: pd.DataFrame, h: int, alpha: float, window: int, gamma: float | None,
                     cal_days: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rolling locally weighted conformal, optionally with per-station ACI.

    df rows: target_day, station, y, pred, sigma for cal + test rows. Returns lo, hi for test rows (in df
    order restricted to test). Outcomes become known on their target day; a forecast for day d (origin
    d - h) may use only outcomes with target day <= d - h (for h = 0, <= d - 1).
    """
    lag = max(h, 1)
    df = df.copy()
    df["score"] = np.abs(df["y"] - df["pred"]) / df["sigma"]
    score_by_day = {d: g["score"].to_numpy() for d, g in df.groupby("target_day")}
    test = df[~df["target_day"].isin(cal_days)].sort_values(["target_day", "station"])
    stations = np.sort(df["station"].unique())
    alpha_s = {s: alpha for s in stations}
    pending = []                      # (reveal_day, station, err) for ACI updates
    lo = np.empty(len(test))
    hi = np.empty(len(test))
    known_days = sorted(cal_days.tolist())
    pos = 0
    for d, g in test.groupby("target_day", sort=True):
        avail = [k for k in known_days if k <= d - lag][-window:]
        pool = np.concatenate([score_by_day[k] for k in avail])
        if gamma is not None:          # apply ACI updates for outcomes revealed by the origin
            still = []
            for (rd, s, err) in pending:
                if rd <= d - lag:
                    alpha_s[s] = alpha_s[s] + gamma * (alpha - err)
                else:
                    still.append((rd, s, err))
            pending = still
        for _, r in g.iterrows():
            a = alpha_s[r["station"]] if gamma is not None else alpha
            q = np.max(pool) * 1.5 if a <= 0 else (0.0 if a >= 1 else conformal_quantile(pool, a))
            lo[pos], hi[pos] = r["pred"] - q * r["sigma"], r["pred"] + q * r["sigma"]
            if gamma is not None:
                pending.append((d, r["station"], float(not (lo[pos] <= r["y"] <= hi[pos]))))
            pos += 1
        known_days.append(d)
    order = test.index
    return pd.Series(lo, index=order), pd.Series(hi, index=order)


def online_event_probability(df: pd.DataFrame, h: int, window: int, cal_days: np.ndarray,
                             band_lo: np.ndarray, band_hi: np.ndarray) -> pd.Series:
    """P(pH outside the station's normal range) from a conformal predictive distribution.

    The forecast distribution of a test row is pred + sigma * r, where r runs over the signed,
    locally weighted residuals (y - pred) / sigma of the last `window` days whose outcomes are known
    at the forecast origin (same availability rule as the online intervals). Returns the probability
    mass beyond the normal range, indexed like the test rows of df.
    """
    lag = max(h, 1)
    df = df.copy()
    df["r"] = (df["y"] - df["pred"]) / df["sigma"]
    r_by_day = {d: g["r"].to_numpy() for d, g in df.groupby("target_day")}
    test = df[~df["target_day"].isin(cal_days)].sort_values(["target_day", "station"])
    known = sorted(cal_days.tolist())
    out = pd.Series(np.nan, index=test.index)
    for d, g in test.groupby("target_day", sort=True):
        pool = np.concatenate([r_by_day[k] for k in [k for k in known if k <= d - lag][-window:]])
        dist = g["pred"].to_numpy()[:, None] + g["sigma"].to_numpy()[:, None] * pool[None, :]
        s = g["station"].to_numpy()
        out[g.index] = ((dist > band_hi[s][:, None]) | (dist < band_lo[s][:, None])).mean(axis=1)
        known.append(d)
    return out


# ------------------------------------------------------------------ evaluation

def interval_metrics(y, lo, hi, alpha, event=None, station=None, day=None) -> dict:
    y, lo, hi = map(np.asarray, (y, lo, hi))
    cover = (y >= lo) & (y <= hi)
    width = hi - lo
    winkler = width + (2 / alpha) * ((lo - y) * (y < lo) + (y - hi) * (y > hi))
    out = {"coverage": cover.mean(), "width": width.mean(), "winkler": winkler.mean()}
    if event is not None:
        event = np.asarray(event, bool)
        out["coverage_events"] = cover[event].mean() if event.any() else np.nan
        out["coverage_normal"] = cover[~event].mean()
        out["n_events"] = int(event.sum())
    if station is not None:
        out["worst_station_coverage"] = pd.Series(cover).groupby(np.asarray(station)).mean().min()
    if day is not None:
        daily = pd.Series(cover).groupby(np.asarray(day)).mean().sort_index()
        out["worst_30day_coverage"] = daily.rolling(30).mean().min()
    return out


def excursion_band(cube) -> tuple[np.ndarray, np.ndarray]:
    """Each station's normal range: 2.5 and 97.5 percentiles of its training-period pH."""
    ytr = cube.y[: cube.n_train]
    return np.percentile(ytr, 2.5, axis=0), np.percentile(ytr, 97.5, axis=0)


# ------------------------------------------------------------------ main

def run_task(cube, task: str, p2: dict, alpha: float, window: int, gammas: list[float]):
    h = TASKS[task]
    rows, cols = task_rows(cube, task, p2)
    params = lgb_params(task)
    seeds = p2["seeds"]
    X, y = as_X(rows, cols), rows["y"].to_numpy()
    split, is_val = rows["split"].to_numpy(), rows["is_val"].to_numpy()
    fit, cal, test = (split == "train") & ~is_val, is_val, split == "test"
    days = rows["target_day"].to_numpy()

    pred = fit_predict(X, y, fit, params, seeds)
    q_lo = fit_predict(X, y, fit, params, seeds, objective="quantile", alpha=alpha / 2)
    q_hi = fit_predict(X, y, fit, params, seeds, objective="quantile", alpha=1 - alpha / 2)
    sigma = scale_model(X, y, fit, days, params, seeds[0])

    band_lo, band_hi = excursion_band(cube)
    st = rows["station"].to_numpy()
    event = (y < band_lo[st]) | (y > band_hi[st])

    res = np.abs(y - pred)
    out = pd.DataFrame({"target_day": days[test], "station": st[test], "y": y[test], "pred": pred[test],
                        "sigma": sigma[test], "event": event[test]})
    # QR
    out["QR_lo"], out["QR_hi"] = q_lo[test], q_hi[test]
    # Split
    q = conformal_quantile(res[cal], alpha)
    out["Split_lo"], out["Split_hi"] = pred[test] - q, pred[test] + q
    # Mondrian (per station)
    qs = {s: conformal_quantile(res[cal & (st == s)], alpha) for s in np.unique(st)}
    qv = np.array([qs[s] for s in st[test]])
    out["Mondrian_lo"], out["Mondrian_hi"] = pred[test] - qv, pred[test] + qv
    # LW
    q = conformal_quantile(res[cal] / sigma[cal], alpha)
    out["LW_lo"], out["LW_hi"] = pred[test] - q * sigma[test], pred[test] + q * sigma[test]
    # CQR
    sc = np.maximum(q_lo[cal] - y[cal], y[cal] - q_hi[cal])
    q = conformal_quantile(sc, alpha)
    out["CQR_lo"], out["CQR_hi"] = q_lo[test] - q, q_hi[test] + q
    # online methods
    on = pd.DataFrame({"target_day": days[cal | test], "station": st[cal | test], "y": y[cal | test],
                       "pred": pred[cal | test], "sigma": sigma[cal | test]})
    cal_days = np.unique(days[cal])
    key = out.set_index(["target_day", "station"]).index
    def place(lo, hi):
        idx = pd.MultiIndex.from_arrays([on.loc[lo.index, "target_day"], on.loc[lo.index, "station"]])
        s_lo, s_hi = pd.Series(lo.to_numpy(), index=idx), pd.Series(hi.to_numpy(), index=idx)
        return s_lo.reindex(key).to_numpy(), s_hi.reindex(key).to_numpy()
    out["Rolling-LW_lo"], out["Rolling-LW_hi"] = place(*online_intervals(on, h, alpha, window, None, cal_days))
    p_ev = online_event_probability(on, h, window, cal_days, band_lo, band_hi)
    out["p_event"] = place(p_ev, p_ev)[0]
    gamma_rows = []
    for g in gammas:
        lo, hi = place(*online_intervals(on, h, alpha, window, g, cal_days))
        gamma_rows.append({"task": task, "gamma": g, **interval_metrics(out["y"], lo, hi, alpha, out["event"],
                                                                        out["station"], out["target_day"])})
        if g == p2["conformal"]["gamma"]:
            out["ACI-LW_lo"], out["ACI-LW_hi"] = lo, hi

    rows_m, rows_s = [], []
    for m in METHODS:
        met = interval_metrics(out["y"], out[f"{m}_lo"], out[f"{m}_hi"], alpha, out["event"], out["station"],
                               out["target_day"])
        rows_m.append({"task": task, "method": m, **met})
        cov = ((out["y"] >= out[f"{m}_lo"]) & (out["y"] <= out[f"{m}_hi"])).groupby(out["station"]).mean()
        rows_s += [{"task": task, "method": m, "station": s, "coverage": v} for s, v in cov.items()]
    point_mae = float(np.mean(np.abs(out["y"] - out["pred"])))
    return out, pd.DataFrame(rows_m).assign(point_MAE=point_mae), pd.DataFrame(rows_s), pd.DataFrame(gamma_rows)


def rolling_coverage_figure(df: pd.DataFrame, alpha: float, figdir):
    """Paper Fig. 2: 30-day rolling coverage of 1-day intervals. Drawn at the printed size (one IEEE column,
    3.5 in), so the text prints at 7-8 pt."""
    fig, ax = plt.subplots(figsize=(3.5, 1.55))
    for m in ["Split", "CQR", "LW", "ACI-LW"]:
        cov = ((df["y"] >= df[f"{m}_lo"]) & (df["y"] <= df[f"{m}_hi"])).groupby(df["target_day"]).mean()
        ax.plot(cov.index, cov.rolling(30).mean(), color=COLORS[m], lw=1.0, label=m)
    ax.axhline(1 - alpha, color="#444", ls="--", lw=0.6)
    ax.set_xlabel("test day (dataset day index)", fontsize=7.5)
    ax.set_ylabel("30-day coverage", fontsize=7.5)
    ax.tick_params(labelsize=7, length=2.5)
    ax.legend(fontsize=7, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.98),
              handlelength=1.5, columnspacing=1.2, borderaxespad=0)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(figdir / "D_rolling_coverage.png", dpi=400)
    plt.close(fig)


def plots(summary: pd.DataFrame, intervals: dict, alpha: float, figdir):
    # 1) coverage vs width per task
    tasks = list(TASKS)
    fig, axes = plt.subplots(1, len(tasks), figsize=(13, 3.4), sharey=True)
    for ax, t in zip(axes, tasks):
        s = summary[summary["task"] == t]
        for _, r in s.iterrows():
            ax.scatter(r["width"], r["coverage"], color=COLORS[r["method"]], s=45, zorder=3,
                       label=r["method"])
            ax.scatter(r["width"], r["coverage_events"], color=COLORS[r["method"]], s=45, marker="x", zorder=3)
        ax.axhline(1 - alpha, color="#444", ls="--", lw=0.8)
        ax.set_title({"B_h1": "1 day ahead", "B_h3": "3 days ahead", "B_h7": "7 days ahead",
                      "C_soft": "soft sensor (no pH)"}[t], fontsize=9.5)
        ax.set_xlabel("mean interval width", fontsize=8.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("coverage (o all days, x abnormal-pH days)", fontsize=8.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(METHODS), fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Conformal intervals: coverage vs width (target {100 * (1 - alpha):.0f} %, dashed)",
                 fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(figdir / "D_conformal_coverage_width.png", dpi=200)
    plt.close(fig)

    # 2) rolling 30-day coverage over the test period, 1 day ahead
    rolling_coverage_figure(intervals["B_h1"], alpha, figdir)

    # 3) example station with the most abnormal days
    s = df.groupby("station")["event"].sum().idxmax()
    g = df[df["station"] == s].sort_values("target_day")
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.fill_between(g["target_day"], g["ACI-LW_lo"], g["ACI-LW_hi"], color=COLORS["ACI-LW"], alpha=0.25,
                    label="ACI-LW 90 % interval", lw=0)
    ax.plot(g["target_day"], g["pred"], color=COLORS["ACI-LW"], lw=1, label="forecast")
    ax.scatter(g["target_day"], g["y"], s=6, color="black", label="observed", zorder=3)
    ev = g[g["event"]]
    ax.scatter(ev["target_day"], ev["y"], s=14, color="#B4413C", label="abnormal-pH day", zorder=4)
    ax.set_title(f"Station {s + 1}: 1-day-ahead forecast with 90 % interval", fontsize=10, loc="left")
    ax.set_xlabel("test day (dataset day index)")
    ax.set_ylabel("pH (normalised)")
    ax.legend(fontsize=8, frameon=False, ncol=4)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figdir / "D_example_station.png", dpi=200)
    plt.close(fig)


def main():
    p2 = yaml.safe_load(open(ROOT / "configs" / "phase2.yaml", encoding="utf-8"))
    cp = p2["conformal"]
    out = ROOT / p2["paths"]["out"]
    for d in ("tables", "predictions", "figures"):
        (out / d).mkdir(parents=True, exist_ok=True)
    if "--figure" in sys.argv:   # redraw the paper's Fig. 2 from the saved intervals, without refitting
        iv = pd.read_csv(out / "predictions" / "D_intervals_B_h1.csv.gz")
        rolling_coverage_figure(iv, cp["alpha"], out / "figures")
        return
    cube = load_cube(str(ROOT / p2["paths"]["dataset"]))
    summ, per_st, gam, intervals = [], [], [], {}
    for task in TASKS:
        iv, m, s, g = run_task(cube, task, p2, cp["alpha"], cp["window"], cp["gammas"])
        iv.to_csv(out / "predictions" / f"D_intervals_{task}.csv.gz", index=False, float_format="%.6f")
        intervals[task] = iv
        summ.append(m), per_st.append(s), gam.append(g)
        print(f"\n=== {task}  (point MAE {m['point_MAE'].iloc[0]:.5f}, events in test: {int(iv['event'].sum())})")
        print(m[["method", "coverage", "width", "winkler", "coverage_events", "coverage_normal",
                 "worst_station_coverage", "worst_30day_coverage"]].round(4).to_string(index=False))
    summary = pd.concat(summ)
    summary.to_csv(out / "tables" / "D_conformal.csv", index=False, float_format="%.6f")
    pd.concat(per_st).to_csv(out / "tables" / "D_conformal_by_station.csv", index=False, float_format="%.6f")
    gm = pd.concat(gam)
    gm.to_csv(out / "tables" / "D_conformal_gamma.csv", index=False, float_format="%.6f")
    print("\nACI step size (gamma) sensitivity:")
    print(gm[["task", "gamma", "coverage", "width", "coverage_events", "worst_30day_coverage"]].round(4)
          .to_string(index=False))
    plots(summary, intervals, cp["alpha"], out / "figures")


if __name__ == "__main__":
    main()
