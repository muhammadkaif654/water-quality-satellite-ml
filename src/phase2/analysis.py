"""Phase 2 extra analyses (CPU). Every choice here is fixed in advance or made on validation days only; the 2017
test period and 2018-2026 data are used purely for evaluation.

    1  gwn_external_conformal   ACI-LW and split conformal on Graph WaveNet over 2018-2026, by year
    2  unmonitored_soft_sensor  pH at a station never seen in training (leave-one-station-out), with and without
                                the pH of neighbouring stations in the same basin
    3  where_and_when           skill by river basin and season (2017 test and 2018-2026)
    4  sensor_importance        soft sensor without each sensor group; forecast permutation importance by group
    5  robustness               forecasts and soft sensor when 10-50 % of station-days have no readings, with a
                                plain model and a model trained with simulated gaps
    6  more_history             LightGBM trained on 2010-2017 USGS data instead of 2016-17 only, tested on 2018-2026

Run:  python -m src.phase2.analysis            (all; or name parts, e.g. python -m src.phase2.analysis 2 5)
Out:  results/phase2/tables/F*_*.csv, results/phase2/figures/F*_*.png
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

from src.phase2.data import NON_PH_COLS, Cube, load_cube, make_tabular
from src.phase2.deep import great_circle_km
from src.phase2.evaluation import diebold_mariano, daily_abs_error, metrics, skill
from src.phase2.external import long_cube
from src.phase2.uncertainty import (as_X, conformal_quantile, interval_metrics, lgb_params, online_intervals,
                                    scale_model)
from src.utils import ROOT

P2 = ROOT / "results" / "phase2"
TAB, FIG, PRED = P2 / "tables", P2 / "figures", P2 / "predictions"
CFG = yaml.safe_load(open(ROOT / "configs" / "phase2.yaml", encoding="utf-8"))
SEEDS = CFG["seeds"]
TASKS = {"B_h1": 1, "B_h3": 3, "B_h7": 7, "C_soft": 0}
BEST_GWN = "GraphWaveNet-basin-fixed"          # most robust variant on 2018-2026 (notebook 4)
KEY = ["target_day", "station"]
META = ("origin", "target_day", "station", "group", "y", "persistence", "split", "is_val")


def rows_for(cube: Cube, h: int, val_days: int = 60) -> tuple[pd.DataFrame, list[str]]:
    fc = CFG["forecast"]
    if h > 0:
        rows = make_tabular(cube, h, list(range(11)), lags=fc["lags"], ph_history=True, rolling=fc["rolling"],
                            calendar=True, val_days=val_days)
    else:
        rows = make_tabular(cube, 0, NON_PH_COLS, lags=CFG["soft_sensor"]["lags"], calendar=True, val_days=val_days)
    return rows, ["station"] + [c for c in rows.columns if c not in META]


def fit_predict(X, y, fit, params, seeds=SEEDS, Xpred=None):
    Xpred = X if Xpred is None else Xpred
    return np.mean([LGBMRegressor(**params, random_state=s).fit(X[fit], y[fit]).predict(Xpred) for s in seeds], axis=0)


def season(month: np.ndarray) -> np.ndarray:
    return np.select([np.isin(month, [12, 1, 2]), np.isin(month, [3, 4, 5]), np.isin(month, [6, 7, 8])],
                     ["winter", "spring", "summer"], "autumn")


# ------------------------------------------------------------------ 1
def gwn_external_conformal():
    cube, _ = long_cube()
    ext = pd.read_csv(P2 / "kaggle" / "external" / "ext_predictions.csv.gz")
    ext = ext[ext["model"] == BEST_GWN]
    cp, out = CFG["conformal"], []
    year = pd.Series(cube.dates.year)
    for task, h in TASKS.items():
        rows, cols = rows_for(cube, h)
        train = (rows["split"].to_numpy() == "train") & rows["y"].notna().to_numpy()
        fit = train & ~rows["is_val"].to_numpy()
        sigma = scale_model(as_X(rows, cols), rows["y"].to_numpy(), fit, rows["target_day"].to_numpy(),
                            lgb_params(task), SEEDS[0])
        g = ext[ext["task"] == task].dropna(subset=["y"])
        on = g[KEY + ["y", "pred", "part"]].merge(rows[KEY].assign(sigma=sigma), on=KEY, how="inner", validate="1:1")
        cal_days = np.unique(on.loc[on["part"] == "val", "target_day"])
        on = on.drop(columns="part").reset_index(drop=True)
        te = on[~on["target_day"].isin(cal_days)].sort_values(KEY)
        cal = on[on["target_day"].isin(cal_days)]
        res = np.abs(cal["y"] - cal["pred"]).to_numpy()
        q_s, q_lw = conformal_quantile(res, cp["alpha"]), conformal_quantile(res / cal["sigma"].to_numpy(), cp["alpha"])
        iv = {"Split": (te["pred"] - q_s, te["pred"] + q_s),
              "LW": (te["pred"] - q_lw * te["sigma"], te["pred"] + q_lw * te["sigma"])}
        lo, hi = online_intervals(on, h, cp["alpha"], cp["window"], cp["gamma"], cal_days)
        iv["ACI-LW"] = (lo.loc[te.index], hi.loc[te.index])
        yrs = year.loc[te["target_day"].to_numpy()].to_numpy()
        for name, (lo, hi) in iv.items():
            lo, hi = np.asarray(lo), np.asarray(hi)
            out.append({"task": task, "method": name, "year": "all",
                        **interval_metrics(te["y"], lo, hi, cp["alpha"], station=te["station"], day=te["target_day"])})
            for yr in np.unique(yrs):
                s = yrs == yr
                out.append({"task": task, "method": name, "year": int(yr),
                            **interval_metrics(te["y"].to_numpy()[s], lo[s], hi[s], cp["alpha"])})
    res = pd.DataFrame(out)
    res.to_csv(TAB / "F1_gwn_external_conformal.csv", index=False, float_format="%.5f")
    print("\n[1] Graph WaveNet conformal on 2018-2026")
    print(res[res.year == "all"][["task", "method", "coverage", "width", "worst_station_coverage",
                                  "worst_30day_coverage"]].round(3).to_string(index=False))


# ------------------------------------------------------------------ 2
def unmonitored_soft_sensor():
    """A station with no pH probe: never seen in training. Features: its own non-pH sensors (+ lags, calendar);
    optionally the same-day pH of the other stations in its basin (mean, nearest station and its distance)."""
    cube = load_cube(str(ROOT / "data" / "raw" / "water_dataset.mat"))
    st = pd.read_csv(ROOT / "data" / "station_coords.csv", dtype={"basin": str})
    basin = st["basin"].to_numpy()
    D = great_circle_km(st["lat"].to_numpy(), st["lon"].to_numpy())
    rows, cols = rows_for(cube, 0)
    s, t = rows["station"].to_numpy(), rows["origin"].to_numpy()
    y = cube.y
    nb_mean, nb_near, nb_km = np.full(len(rows), np.nan), np.full(len(rows), np.nan), np.full(len(rows), np.nan)
    for k in range(cube.N):
        same = np.flatnonzero((basin == basin[k]) & (np.arange(cube.N) != k))
        if len(same) == 0:                                   # alone in its basin: use the whole network
            same = np.flatnonzero(np.arange(cube.N) != k)
        near = same[np.argmin(D[k, same])]
        sel = s == k
        nb_mean[sel], nb_near[sel], nb_km[sel] = y[t[sel]][:, same].mean(axis=1), y[t[sel], near], D[k, near]
    rows["nb_mean"], rows["nb_near"], rows["nb_km"] = nb_mean, nb_near, nb_km
    own = [c for c in cols if c != "station"]                # a new station has no learned station identity
    feats = {"own sensors only": own, "own sensors + neighbours' pH": own + ["nb_mean", "nb_near", "nb_km"]}
    train_days = rows["split"].to_numpy() == "train"
    test_days = rows["split"].to_numpy() == "test"
    params = {**lgb_params("C_soft")}
    preds = {k: np.full(len(rows), np.nan) for k in feats}
    for k in range(cube.N):                                  # leave one station out
        fit, te = train_days & (s != k), test_days & (s == k)
        for name, fc in feats.items():
            X = rows[fc]
            preds[name][te] = np.mean([LGBMRegressor(**params, random_state=sd).fit(X[fit], rows["y"][fit]).predict(X[te])
                                       for sd in SEEDS[:2]], axis=0)
    df = rows.loc[test_days, KEY + ["y", "nb_mean", "nb_near"]].copy()
    for name in feats:
        df[name] = preds[name][test_days]
    known = pd.read_csv(PRED / "C_soft_sensor.csv.gz")[KEY + ["LightGBM (lags)", "Station mean"]]
    df = df.merge(known, on=KEY, how="left").rename(columns={"LightGBM (lags)": "soft sensor at a known station",
                                                              "Station mean": "station mean (known station)",
                                                              "nb_mean": "copy basin-mean pH",
                                                              "nb_near": "copy nearest station's pH"})
    models = ["copy nearest station's pH", "copy basin-mean pH", "own sensors only", "own sensors + neighbours' pH",
              "station mean (known station)", "soft sensor at a known station"]
    out = [{"model": m, **metrics(df["y"], df[m]), "MAE_pH": metrics(df["y"], df[m])["MAE"] * 10.8} for m in models]
    res = pd.DataFrame(out)
    res.to_csv(TAB / "F2_unmonitored_station.csv", index=False, float_format="%.5f")
    df.to_csv(PRED / "F2_unmonitored_station.csv.gz", index=False, float_format="%.6f")
    print("\n[2] pH at a station never seen in training (leave-one-station-out, 2017 test days)")
    print(res.round(4).to_string(index=False))


# ------------------------------------------------------------------ 3
def where_and_when():
    st = pd.read_csv(ROOT / "data" / "station_coords.csv", dtype={"basin": str})
    basin_of = st["basin_name"].fillna("other").str.split(" ").str[0].to_numpy()
    cube = load_cube(str(ROOT / "data" / "raw" / "water_dataset.mat"))
    lcube, _ = long_cube()
    deep = pd.read_csv(P2 / "kaggle" / "deep_basin" / "deep_predictions.csv.gz")
    deep = deep[(deep["model"] == BEST_GWN) & (deep["part"] == "test")].groupby(["task"] + KEY, as_index=False)["pred"].mean()
    ext = pd.read_csv(P2 / "kaggle" / "external" / "ext_predictions.csv.gz")
    ext = ext[(ext["model"] == BEST_GWN) & (ext["part"] == "test")]
    out = []
    for task, h in TASKS.items():
        if h == 0:
            continue
        a = pd.read_csv(PRED / f"B_h{h}.csv.gz")[KEY + ["y", "Persistence", "LightGBM (lags)"]]
        a = a.merge(deep[deep["task"] == task][KEY + ["pred"]].rename(columns={"pred": "Graph WaveNet"}), on=KEY)
        a["month"] = cube.dates[a["target_day"].to_numpy()].month
        b = pd.read_csv(PRED / f"E_{task}.csv.gz")[KEY + ["y", "Persistence", "LightGBM (lags)"]]
        b = b.merge(ext[ext["task"] == task][KEY + ["pred"]].rename(columns={"pred": "Graph WaveNet"}), on=KEY)
        b["month"] = lcube.dates[b["target_day"].to_numpy()].month
        for period, df in [("2017 test", a), ("2018-2026", b)]:
            df = df.assign(basin=basin_of[df["station"].to_numpy()], season=season(df["month"].to_numpy()))
            for by in ("basin", "season"):
                for grp, g in df.groupby(by):
                    p = np.mean(np.abs(g["y"] - g["Persistence"]))
                    out.append({"task": task, "period": period, "by": by, "group": grp, "n": len(g), "persistence_MAE": p,
                                **{f"{m} skill_pct": skill(np.mean(np.abs(g["y"] - g[m])), p)
                                   for m in ("LightGBM (lags)", "Graph WaveNet")}})
    res = pd.DataFrame(out)
    res.to_csv(TAB / "F3_where_and_when.csv", index=False, float_format="%.4f")
    print("\n[3] skill (% better than persistence) by basin and season")
    with pd.option_context("display.width", 200):
        print(res.round(1).to_string(index=False))


# ------------------------------------------------------------------ 4
GROUPS = {"temperature": "temp_", "dissolved oxygen": "DO_", "conductance": "cond_"}


def sensor_importance():
    cube = load_cube(str(ROOT / "data" / "raw" / "water_dataset.mat"))
    out = []
    rows, cols = rows_for(cube, 0)
    tr, te = rows["split"].to_numpy() == "train", rows["split"].to_numpy() == "test"
    X, y = as_X(rows, cols), rows["y"].to_numpy()
    base = metrics(y[te], fit_predict(X, y, tr, lgb_params("C_soft"), Xpred=X[te]))["MAE"]
    out.append({"task": "C_soft", "experiment": "all sensors", "MAE": base, "change_pct": 0.0})
    for gname, pre in GROUPS.items():
        keep = [c for c in cols if not c.startswith(pre)]
        m = metrics(y[te], fit_predict(as_X(rows, keep), y, tr, lgb_params("C_soft"), Xpred=as_X(rows, keep)[te]))["MAE"]
        out.append({"task": "C_soft", "experiment": f"without {gname}", "MAE": m, "change_pct": 100 * (m / base - 1)})
        only = ["station"] + [c for c in cols if c.startswith(pre) or c.startswith("doy")]
        m = metrics(y[te], fit_predict(as_X(rows, only), y, tr, lgb_params("C_soft"), Xpred=as_X(rows, only)[te]))["MAE"]
        out.append({"task": "C_soft", "experiment": f"only {gname}", "MAE": m, "change_pct": 100 * (m / base - 1)})
    # forecast permutation importance by group (1 day ahead), 5 shuffles of whole test days
    rows, cols = rows_for(cube, 1)
    tr, te = rows["split"].to_numpy() == "train", rows["split"].to_numpy() == "test"
    X, y = as_X(rows, cols), rows["y"].to_numpy()
    models = [LGBMRegressor(**lgb_params("B_h1"), random_state=s).fit(X[tr], y[tr]) for s in SEEDS]
    Xte = X[te].reset_index(drop=True)
    pred = lambda Z: np.mean([m.predict(Z) for m in models], axis=0)
    base = metrics(y[te], pred(Xte))["MAE"]
    fgroups = {"past pH (max) and its averages": [c for c in cols if c.startswith("pH_l") or c.startswith("pH_roll")
                                                  or c.startswith("pH_dev") or c == "pH_d1"],
               "pH min and median columns": [c for c in cols if c.startswith(("pH_min", "pH_median"))],
               **{g: [c for c in cols if c.startswith(p)] for g, p in GROUPS.items()},
               "season (day of year)": [c for c in cols if c.startswith("doy")], "station identity": ["station"]}
    rng = np.random.default_rng(0)
    for g, cs in fgroups.items():
        deltas = []
        for _ in range(5):
            Z = Xte.copy()
            perm = rng.permutation(len(Z))
            Z[cs] = Z[cs].iloc[perm].to_numpy() if g != "station identity" else Z[cs].iloc[perm].reset_index(drop=True)
            deltas.append(metrics(y[te], pred(Z))["MAE"] / base - 1)
        out.append({"task": "B_h1", "experiment": f"shuffle {g}", "MAE": base * (1 + np.mean(deltas)),
                    "change_pct": 100 * np.mean(deltas), "change_sd": 100 * np.std(deltas)})
    res = pd.DataFrame(out)
    res.to_csv(TAB / "F4_sensor_importance.csv", index=False, float_format="%.5f")
    print("\n[4] which sensors matter (MAE change in %)")
    print(res.round(3).to_string(index=False))


# ------------------------------------------------------------------ 5
def masked_cube(cube: Cube, frac: float, seed: int, days: slice) -> tuple[Cube, np.ndarray]:
    """Blank a random `frac` of station-days (all sensors and the pH probe) within `days`."""
    rng = np.random.default_rng(seed)
    M = np.zeros((cube.T, cube.N), bool)
    idx = np.arange(cube.T)[days]
    M[idx] = rng.random((len(idx), cube.N)) < frac
    X, y = cube.X.copy(), cube.y.copy()
    X[M], y[M] = np.nan, np.nan
    return Cube(X, y, cube.station_ids, cube.groups, cube.dates, n_train=cube.n_train), M


def robustness():
    cube = load_cube(str(ROOT / "data" / "raw" / "water_dataset.mat"))
    T0, out = cube.n_train, []
    for task, h in [("B_h1", 1), ("C_soft", 0)]:
        clean, cols = rows_for(cube, h)
        tr, te = clean["split"].to_numpy() == "train", clean["split"].to_numpy() == "test"
        y_true = clean["y"].to_numpy()
        params = lgb_params(task)
        plain = [LGBMRegressor(**params, random_state=s).fit(as_X(clean, cols)[tr], y_true[tr]) for s in SEEDS]
        # gap-trained model: training rows from 3 copies of the training period with 0/20/40 % random gaps
        Xs, ys = [as_X(clean, cols)[tr]], [y_true[tr]]
        for k, f in enumerate((0.2, 0.4)):
            mc, _ = masked_cube(cube, f, 100 + k, slice(0, T0))
            r, _ = rows_for(mc, h)
            Xs.append(as_X(r, cols)[tr]), ys.append(y_true[tr])
        Xa, ya = pd.concat(Xs), np.concatenate(ys)
        Xa["station"] = Xa["station"].astype("category")
        robust = [LGBMRegressor(**params, random_state=s).fit(Xa, ya) for s in SEEDS]
        for frac in (0.0, 0.1, 0.3, 0.5):
            for rep in range(2):
                mc, M = masked_cube(cube, frac, rep, slice(T0, cube.T))
                r, _ = rows_for(mc, h)
                Xte = as_X(r, cols)[te]
                yt = y_true[te]
                hit = M[r["target_day"].to_numpy()[te], r["station"].to_numpy()[te]] if h == 0 else \
                    M[r["origin"].to_numpy()[te], r["station"].to_numpy()[te]]
                row = {"task": task, "missing_frac": frac, "repeat": rep, "share_rows_hit": hit.mean()}
                for name, ms in [("plain model", plain), ("gap-trained model", robust)]:
                    row[name] = metrics(yt, np.mean([m.predict(Xte) for m in ms], axis=0))["MAE"]
                if h > 0:                                    # persistence with the last pH actually observed
                    last = pd.DataFrame(mc.y).ffill().to_numpy()
                    row["persistence (last observed)"] = metrics(yt, last[r["origin"].to_numpy()[te], r["station"].to_numpy()[te]])["MAE"]
                out.append(row)
                if frac == 0.0:
                    break
    res = pd.DataFrame(out).groupby(["task", "missing_frac"], as_index=False).mean(numeric_only=True).drop(columns="repeat")
    res.to_csv(TAB / "F5_robustness.csv", index=False, float_format="%.5f")
    print("\n[5] robustness when station-days are missing (MAE)")
    print(res.round(5).to_string(index=False))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, task in zip(axes, ["B_h1", "C_soft"]):
        g = res[res.task == task]
        for col, c in [("plain model", "#E15759"), ("gap-trained model", "#1F3A5F"), ("persistence (last observed)", "#9E9E9E")]:
            if col in g and g[col].notna().any():
                ax.plot(g["missing_frac"] * 100, g[col] * 10.8, marker="o", color=c, label=col)
        ax.set_title({"B_h1": "1-day forecast", "C_soft": "soft sensor"}[task], fontsize=10, loc="left")
        ax.set_xlabel("% of station-days with no readings")
        ax.set_ylabel("MAE (pH units)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "F5_robustness.png", dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ 6
GWN_HIST = P2 / "kaggle" / "history" / "ext_predictions.csv.gz"


def more_history():
    cube, _ = long_cube(start="2010-01-01")
    offset = cube.n_train - 705                              # extra days before 2016-01-28
    lc, _ = long_cube()
    out, yrs = [], []
    for task, h in TASKS.items():
        rows, cols = rows_for(cube, h)
        train = (rows["split"].to_numpy() == "train") & rows["y"].notna().to_numpy()
        te = rows["split"].to_numpy() == "test"
        X, y = as_X(rows, cols), rows["y"].to_numpy()
        p = fit_predict(X, y, train, lgb_params(task), Xpred=X[te])
        new = rows.loc[te, KEY].assign(**{"LightGBM 2010-2017": p})
        new["target_day"] -= offset
        e = pd.read_csv(PRED / f"E_{task}.csv.gz").merge(new, on=KEY, how="left")
        ref = "Station mean" if h == 0 else "Persistence"
        assert e["LightGBM 2010-2017"].notna().all()
        n_train_rows = int(train.sum())
        for m in [ref, "LightGBM (lags)", "LightGBM 2010-2017"]:
            mm = metrics(e["y"], e[m])
            out.append({"task": task, "model": m if m != "LightGBM (lags)" else "LightGBM 2016-2017", **mm,
                        "skill_pct": skill(mm["MAE"], metrics(e["y"], e[ref])["MAE"]),
                        "train_rows": n_train_rows if m == "LightGBM 2010-2017" else None})
        dm, pv, _ = diebold_mariano(daily_abs_error(e, "LightGBM 2010-2017").to_numpy() -
                                    daily_abs_error(e, "LightGBM (lags)").to_numpy())
        out[-1]["DM_p_vs_2016_2017"] = pv
        if GWN_HIST.exists():                                # Kaggle notebook 6: same training years, same rows
            g = pd.read_csv(GWN_HIST)
            g = g[g["task"] == task]
            if "part" in g:
                g = g[g["part"] == "test"]
            g = g.groupby(KEY, as_index=False)["pred"].mean().rename(columns={"pred": "Graph WaveNet 2010-2017"})
            e = e.merge(g, on=KEY, how="left", validate="1:1")
            assert e["Graph WaveNet 2010-2017"].notna().all()
            mm = metrics(e["y"], e["Graph WaveNet 2010-2017"])
            _, pv, _ = diebold_mariano(daily_abs_error(e, "Graph WaveNet 2010-2017").to_numpy() -
                                       daily_abs_error(e, "LightGBM 2010-2017").to_numpy())
            out.append({"task": task, "model": "Graph WaveNet 2010-2017", **mm,
                        "skill_pct": skill(mm["MAE"], metrics(e["y"], e[ref])["MAE"]),
                        "DM_p_vs_LightGBM_2010_2017": pv})
        e["year"] = lc.dates[e["target_day"].to_numpy()].year
        for yr, g in e.groupby("year"):
            r = metrics(g["y"], g[ref])["MAE"]
            yrs.append({"task": task, "year": yr,
                        "skill 2016-2017": skill(metrics(g["y"], g["LightGBM (lags)"])["MAE"], r),
                        "skill 2010-2017": skill(metrics(g["y"], g["LightGBM 2010-2017"])["MAE"], r)})
    res, by_year = pd.DataFrame(out), pd.DataFrame(yrs)
    res.to_csv(TAB / "F6_more_history.csv", index=False, float_format="%.5f")
    by_year.to_csv(TAB / "F6_more_history_by_year.csv", index=False, float_format="%.3f")
    print("\n[6] more training history (tested on 2018-2026)")
    print(res.round(5).to_string(index=False))
    print(by_year.pivot(index="year", columns="task").round(1).to_string())


PARTS = {"1": gwn_external_conformal, "2": unmonitored_soft_sensor, "3": where_and_when, "4": sensor_importance,
         "5": robustness, "6": more_history}

if __name__ == "__main__":
    for k in (sys.argv[1:] or list(PARTS)):
        PARTS[k]()
