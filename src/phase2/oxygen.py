"""G. Does the method carry over to a second water-quality variable? Dissolved oxygen (DO) instead of pH.

Same stations, same days, same honest protocol as the pH study, only the target changes:
    target      daily MEAN dissolved oxygen (file column 6, verified against USGS), 0-1 scaled like the file
    forecast    DO at t + h (h = 1, 3, 7) from everything observed up to day t: all sensors (incl. both pH
                columns and the daily maximum pH), past DO, rolling DO means; same lags as the pH study
    soft sensor DO on day t with NO oxygen input of any kind (no DO min / mean / max, no past DO), from
                conductance, temperature and pH; same lags as the pH soft sensor
    models      Persistence, Station mean, Ridge (lags), LightGBM (lags) tuned on validation days (same grid)
    intervals   split conformal and ACI-LW, 90 %, LightGBM fit on days 0..362, calibrated on 363..422
    external    trained on the 705 UCI days only, tested on converted USGS 2018-2026 (python -m src.phase2.external)
No setting is chosen on test days.

Run:  python -m src.phase2.oxygen        (about 5-10 minutes on a laptop CPU)
Out:  results/phase2/tables/G_oxygen.csv, G_oxygen_external.csv, G_oxygen_external_by_year.csv,
      G_oxygen_intervals.csv, results/phase2/predictions/G_oxygen_*.csv.gz
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import yaml

from src.phase2.baselines import lightgbm, ridge
from src.phase2.data import Cube, load_cube, make_tabular
from src.phase2.evaluation import block_bootstrap_mae, daily_abs_error, diebold_mariano, metrics, skill
from src.phase2.external import long_cube
from src.phase2.uncertainty import as_X, conformal_quantile, interval_metrics, online_intervals, scale_model
from src.utils import ROOT

P2 = ROOT / "results" / "phase2"
TAB, PRED = P2 / "tables", P2 / "predictions"
CFG = yaml.safe_load(open(ROOT / "configs" / "phase2.yaml", encoding="utf-8"))
DO_COLS = [4, 6, 7]                       # DO max, DO mean, DO min (corrected labels)
DO_TARGET = 6
TASKS = {"B_h1": 1, "B_h3": 3, "B_h7": 7, "C_soft": 0}
META = ("origin", "target_day", "station", "group", "y", "persistence", "split", "is_val")
HIST = re.compile(r"^pH_(l\d+|d1|roll\d+|dev\d+)$")      # make_tabular names target history "pH_*"


def do_cube(cube: Cube) -> Cube:
    """Target = DO mean; inputs = the 11 file columns plus the daily maximum pH (the pH study's target)."""
    X = np.concatenate([cube.X, cube.y[:, :, None]], axis=2)
    return Cube(X, cube.X[:, :, DO_TARGET].copy(), cube.station_ids, cube.groups, cube.dates, n_train=cube.n_train,
                names=list(cube.names) + ["pH_max"])


def rows_for(cube: Cube, h: int) -> tuple[pd.DataFrame, list[str]]:
    fc, val = CFG["forecast"], CFG["data"]["val_days"]
    if h > 0:
        rows = make_tabular(cube, h, list(range(cube.X.shape[2])), lags=fc["lags"], ph_history=True,
                            rolling=fc["rolling"], calendar=True, val_days=val)
        rows = rows.rename(columns=lambda c: "DO_" + c[3:] if HIST.match(c) else c)
    else:
        no_do = [c for c in range(cube.X.shape[2]) if c not in DO_COLS]
        rows = make_tabular(cube, 0, no_do, lags=CFG["soft_sensor"]["lags"], calendar=True, val_days=val)
        assert not any(c.startswith("DO") for c in rows.columns), "oxygen input leaked into the soft sensor"
    return rows, ["station"] + [c for c in rows.columns if c not in META]


def score(df: pd.DataFrame, models: list[str], ref: str, ci: bool = True) -> list[dict]:
    ref_daily, ref_mae = daily_abs_error(df, ref).to_numpy(), metrics(df["y"], df[ref])["MAE"]
    out = []
    for m in models:
        r = {"model": m, **metrics(df["y"], df[m]), "n": len(df)}
        r["skill_pct"] = skill(r["MAE"], ref_mae)
        if ci:
            r["MAE_CI_low"], r["MAE_CI_high"] = block_bootstrap_mae(daily_abs_error(df, m).to_numpy())
        if m != ref:
            r["DM"], r["DM_p"], _ = diebold_mariano(daily_abs_error(df, m).to_numpy() - ref_daily)
        out.append(r)
    return out


def chosen_params(tuning_log: list) -> dict:
    lg = CFG["lightgbm"]
    r = [t for t in tuning_log if t.get("chosen")][-1]
    return dict(num_leaves=int(r["num_leaves"]), min_child_samples=int(r["min_child_samples"]),
                objective=r["objective"], n_estimators=int(r["best_iteration"]), learning_rate=lg["learning_rate"],
                subsample=lg["subsample"], subsample_freq=lg["subsample_freq"],
                colsample_bytree=lg["colsample_bytree"], n_jobs=-1, verbose=-1)


def fit_predict(rows, cols, params, fit, seeds) -> np.ndarray:
    from lightgbm import LGBMRegressor
    X, y = as_X(rows, cols), rows["y"].to_numpy()
    return np.mean([LGBMRegressor(**params, random_state=s).fit(X[fit], y[fit]).predict(X) for s in seeds], axis=0)


def intervals(rows, cols, params, h, seeds, test_mask) -> dict:
    """Split conformal and ACI-LW on the rows in test_mask (point model fit before the validation days)."""
    alpha, cc = CFG["conformal"]["alpha"], CFG["conformal"]
    y, days = rows["y"].to_numpy(), rows["target_day"].to_numpy()
    train = (rows["split"].to_numpy() == "train") & ~np.isnan(y)
    fit, cal = train & ~rows["is_val"].to_numpy(), rows["is_val"].to_numpy() & ~np.isnan(y)
    pred = fit_predict(rows, cols, params, fit, seeds)
    sigma = scale_model(as_X(rows, cols), y, fit, days, params, seeds[0])
    keep = (cal | test_mask) & ~np.isnan(y)
    on = pd.DataFrame({"target_day": days[keep], "station": rows["station"].to_numpy()[keep], "y": y[keep],
                       "pred": pred[keep], "sigma": sigma[keep]})
    cal_days = np.unique(days[cal])
    te = on[~on["target_day"].isin(cal_days)].sort_values(["target_day", "station"])
    q = conformal_quantile(np.abs(y[cal] - pred[cal]), alpha)
    lo, hi = online_intervals(on, h, alpha, cc["window"], cc["gamma"], cal_days)
    return {"Split": interval_metrics(te["y"], te["pred"] - q, te["pred"] + q, alpha, station=te["station"]),
            "ACI-LW": interval_metrics(te["y"], lo.loc[te.index], hi.loc[te.index], alpha, station=te["station"])}


def main():
    seeds, lg = CFG["seeds"], CFG["lightgbm"]
    cube = do_cube(load_cube(str(ROOT / CFG["paths"]["dataset"])))
    lcube_raw, _ = long_cube()
    lcube = do_cube(lcube_raw)
    year = pd.Series(lcube.dates.year, index=np.arange(lcube.T))
    res, ext, ext_year, cover = [], [], [], []
    for task, h in TASKS.items():
        ref = "Persistence" if h else "Station mean"
        # ------------------------------------------------ 2017 test period (UCI only)
        rows, cols = rows_for(cube, h)
        tr, te = rows["split"].to_numpy() == "train", rows["split"].to_numpy() == "test"
        test = rows.loc[te, ["origin", "target_day", "station", "y"]].copy()
        if h:
            test["Persistence"] = rows.loc[te, "persistence"].to_numpy()
        test["Station mean"] = test["station"].map(rows[tr].groupby("station")["y"].mean())
        test["Ridge (lags)"] = ridge(rows, [c for c in cols if c != "station"])
        log: list = []
        test["LightGBM (lags)"], seed_mae = lightgbm(rows, cols, lg, seeds, f"G {task}", log)
        params = chosen_params(log)
        models = (["Persistence"] if h else []) + ["Station mean", "Ridge (lags)", "LightGBM (lags)"]
        res += [{"task": task, **r, **({"MAE_seed_sd": np.std(seed_mae, ddof=1)} if r["model"] == "LightGBM (lags)"
                                       else {})} for r in score(test, models, ref)]
        test.to_csv(PRED / f"G_oxygen_{task}.csv.gz", index=False, float_format="%.6f")
        for name, m in intervals(rows, cols, params, h, seeds, te).items():
            cover.append({"task": task, "period": "2017 test", "method": name, **m})

        # ------------------------------------------------ 2018-2026 (trained on the 705 UCI days only)
        rows, cols = rows_for(lcube, h)
        y = rows["y"].to_numpy()
        tr = (rows["split"].to_numpy() == "train") & ~np.isnan(y)
        te = rows["split"].to_numpy() == "test"
        pred = fit_predict(rows, cols, params, tr, seeds)
        df = rows.loc[te, ["origin", "target_day", "station", "y"]].copy()
        df["LightGBM (lags)"] = pred[te]
        if h:
            df["Persistence"] = rows.loc[te, "persistence"].to_numpy()
        df["Station mean"] = df["station"].map(rows[tr].groupby("station")["y"].mean())
        df = df.dropna(subset=["y", ref])
        models = ([ref, "LightGBM (lags)"])
        ext += [{"task": task, **r} for r in score(df, models, ref, ci=False)]
        df["year"] = year.loc[df["target_day"].to_numpy()].to_numpy()
        for yr, g in df.groupby("year"):
            ext_year += [{"task": task, "year": yr, **r} for r in score(g, models, ref, ci=False)]
        df.to_csv(PRED / f"G_oxygen_external_{task}.csv.gz", index=False, float_format="%.6f")
        for name, m in intervals(rows, cols, params, h, seeds, te).items():
            cover.append({"task": task, "period": "2018-2026", "method": name, **m})
        print(f"\n=== {task} (DO mean)")
        print(pd.DataFrame([r for r in res if r["task"] == task])[["model", "MAE", "R2", "skill_pct", "DM_p"]]
              .round(5).to_string(index=False))
        print("2018-2026:", pd.DataFrame([r for r in ext if r["task"] == task])[["model", "MAE", "R2", "skill_pct", "n"]]
              .round(5).to_string(index=False), sep="\n")
        print(pd.DataFrame([c for c in cover if c["task"] == task])[["period", "method", "coverage",
                                                                     "worst_station_coverage"]].round(3)
              .to_string(index=False))

    pd.DataFrame(res).to_csv(TAB / "G_oxygen.csv", index=False, float_format="%.6f")
    pd.DataFrame(ext).to_csv(TAB / "G_oxygen_external.csv", index=False, float_format="%.6f")
    pd.DataFrame(ext_year).to_csv(TAB / "G_oxygen_external_by_year.csv", index=False, float_format="%.6f")
    pd.DataFrame(cover).to_csv(TAB / "G_oxygen_intervals.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
