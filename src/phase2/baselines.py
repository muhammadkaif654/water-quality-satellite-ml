"""Tasks B and C: honest baselines that every Phase 2 deep / graph model must beat.

Task B, forecasting pH h = 1, 3, 7 days ahead from information up to day t:
    Persistence         pH(t+h) = pH(t)
    Station mean        training-period mean pH of the station
    Chen ensemble       the base paper's SVR + GPR + RF ensemble on day-t sensors (no history)
    Ridge (lags)        linear model on lagged sensors, lagged pH and rolling pH means
    LightGBM (lags)     same features, station as a categorical feature, tuned on validation days
    LightGBM (lags + network)   adds the past pH of the other stations in the same water system

Task C, pH soft sensor (no pH input of any kind, target = pH of the same day):
    Station mean, Chen ensemble (day-t sensors), Ridge (lags), LightGBM (day t), LightGBM (lags)

Every model is evaluated on the same test target days 423..704 (the dataset's test period).
Statistics: skill against the reference model, Diebold-Mariano test on daily MAE against the
reference, and 95 % block-bootstrap intervals of the MAE.

Run:  python -m src.phase2.baselines         (about 15-25 minutes on a laptop CPU)
Out:  results/phase2/tables/B_forecast_baselines.csv, C_soft_sensor_baselines.csv,
      results/phase2/predictions/B_h{1,3,7}.csv.gz, C_soft_sensor.csv.gz,
      results/phase2/tables/B_C_lightgbm_tuning.csv
"""
from __future__ import annotations

import itertools
import time

import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMRegressor, early_stopping
from sklearn.base import clone
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import Standardizer
from src.ensemble import combine, cross_validate, inverse_mae_weights
from src.models import build_models
from src.phase2.data import NON_PH_COLS, load_cube, make_tabular
from src.phase2.evaluation import block_bootstrap_mae, daily_abs_error, diebold_mariano, metrics, skill
from src.utils import ROOT, load_config


def chen_ensemble(rows: pd.DataFrame, cols: list[str], p1cfg: dict, seed: int) -> np.ndarray:
    """Base-paper ensemble trained on training rows, predicted on test rows (pH scale)."""
    tr, te = rows["split"].to_numpy() == "train", rows["split"].to_numpy() == "test"
    X, y, days = rows[cols].to_numpy(), rows["y"].to_numpy(), rows["target_day"].to_numpy()
    base = build_models(dict(p1cfg, seed=seed), len(cols))
    fold_mae, _ = cross_validate(base, X[tr], y[tr], days[tr], p1cfg["ensemble"]["cv_folds"],
                                 "contiguous_days", seed, log=lambda m: None)
    w = inverse_mae_weights({n: float(np.mean(v)) for n, v in fold_mae.items()})
    sc = Standardizer().fit(X[tr], y[tr])
    Xtr, ytr = sc.transform(X[tr], y[tr])
    preds = {n: sc.inverse_target(clone(m).fit(Xtr, ytr).predict(sc.transform(X[te]))) for n, m in base.items()}
    return combine(preds, w)


def ridge(rows: pd.DataFrame, cols: list[str]) -> np.ndarray:
    tr, te = rows["split"].to_numpy() == "train", rows["split"].to_numpy() == "test"
    m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
    return m.fit(rows.loc[tr, cols], rows.loc[tr, "y"]).predict(rows.loc[te, cols])


def lightgbm(rows: pd.DataFrame, cols: list[str], cfg: dict, seeds: list[int], tag: str,
             tuning_log: list) -> tuple[np.ndarray, list[float]]:
    """Tune on the validation days (early stopping), refit on all training days, average seeds.

    Returns the seed-averaged test prediction and the test MAE of each seed.
    """
    split, is_val = rows["split"].to_numpy(), rows["is_val"].to_numpy()
    fit_rows, val_rows = (split == "train") & ~is_val, is_val
    tr, te = split == "train", split == "test"
    X = rows[cols].copy()
    X["station"] = X["station"].astype("category")
    y = rows["y"].to_numpy()
    base = dict(learning_rate=cfg["learning_rate"], subsample=cfg["subsample"],
                subsample_freq=cfg["subsample_freq"], colsample_bytree=cfg["colsample_bytree"],
                n_jobs=-1, verbose=-1)
    best = None
    grid = cfg["grid"]
    for nl, mcs, obj in itertools.product(grid["num_leaves"], grid["min_child_samples"], ["l2", "l1"]):
        m = LGBMRegressor(**base, num_leaves=nl, min_child_samples=mcs, objective=obj,
                          n_estimators=cfg["max_rounds"], random_state=seeds[0])
        m.fit(X[fit_rows], y[fit_rows], eval_set=[(X[val_rows], y[val_rows])], eval_metric="l1",
              callbacks=[early_stopping(cfg["early_stopping"], verbose=False)])
        val_mae = float(np.mean(np.abs(m.predict(X[val_rows]) - y[val_rows])))
        tuning_log.append({"model": tag, "num_leaves": nl, "min_child_samples": mcs, "objective": obj,
                           "best_iteration": m.best_iteration_, "val_MAE": val_mae})
        if best is None or val_mae < best[0]:
            best = (val_mae, nl, mcs, obj, m.best_iteration_)
    _, nl, mcs, obj, it = best
    n_rounds = max(50, int(round(it * 1.1)))          # a little more data -> a few more rounds
    preds, seed_mae = [], []
    for s in seeds:
        m = LGBMRegressor(**base, num_leaves=nl, min_child_samples=mcs, objective=obj,
                          n_estimators=n_rounds, random_state=s)
        p = m.fit(X[tr], y[tr]).predict(X[te])
        preds.append(p)
        seed_mae.append(float(np.mean(np.abs(p - y[te]))))
    tuning_log.append({"model": tag, "num_leaves": nl, "min_child_samples": mcs, "objective": obj,
                       "best_iteration": n_rounds, "val_MAE": best[0], "chosen": True})
    return np.mean(preds, axis=0), seed_mae


def evaluate(test: pd.DataFrame, models: list[str], reference: str, seed_mae: dict) -> pd.DataFrame:
    ref_daily = daily_abs_error(test, reference)
    ref_mae = metrics(test["y"], test[reference])["MAE"]
    out = []
    for name in models:
        m = metrics(test["y"], test[name])
        daily = daily_abs_error(test, name)
        lo, hi = block_bootstrap_mae(daily.to_numpy())
        row = {"model": name, **m, "MAE_CI_low": lo, "MAE_CI_high": hi,
               f"skill_vs_{reference}_pct": skill(m["MAE"], ref_mae)}
        if name != reference:
            dm, p, _ = diebold_mariano(daily.to_numpy() - ref_daily.to_numpy())
            row.update({"DM_vs_reference": dm, "DM_p": p})
        if name in seed_mae:
            row.update({"seed_MAE_mean": np.mean(seed_mae[name]), "seed_MAE_sd": np.std(seed_mae[name], ddof=1)})
        out.append(row)
    return pd.DataFrame(out)


def station_mean(rows: pd.DataFrame) -> np.ndarray:
    tr = rows["split"] == "train"
    means = rows[tr].groupby("station")["y"].mean()
    return rows.loc[rows["split"] == "test", "station"].map(means).to_numpy()


def main():
    p2 = yaml.safe_load(open(ROOT / "configs" / "phase2.yaml", encoding="utf-8"))
    p1 = load_config()
    out = ROOT / p2["paths"]["out"]
    for d in ("tables", "predictions"):
        (out / d).mkdir(parents=True, exist_ok=True)
    cube = load_cube(str(ROOT / p2["paths"]["dataset"]))
    seeds, fc, lg = p2["seeds"], p2["forecast"], p2["lightgbm"]
    tuning_log: list = []

    # ---------------------------------------------------------------- Task B
    tables = []
    for h in fc["horizons"]:
        t0 = time.time()
        rows = make_tabular(cube, h, list(range(11)), lags=fc["lags"], ph_history=True,
                            rolling=fc["rolling"], spatial=True, calendar=True, val_days=p2["data"]["val_days"])
        test = rows[rows["split"] == "test"][["origin", "target_day", "station", "y", "persistence"]].copy()
        test = test.rename(columns={"persistence": "Persistence"})
        local = [c for c in rows.columns if c not in
                 ("origin", "target_day", "group", "y", "persistence", "split", "is_val")
                 and not c.startswith(("pH_group", "pH_net"))]
        network = local + [c for c in rows.columns if c.startswith(("pH_group", "pH_net"))]
        day_t = [f"{n}_l0" for n in cube.names]
        seed_mae = {}
        test["Station mean"] = station_mean(rows)
        test["Chen ensemble"] = chen_ensemble(rows, day_t, p1, p2["seed"])
        test["Ridge (lags)"] = ridge(rows, [c for c in local if c != "station"])
        test["LightGBM (lags)"], seed_mae["LightGBM (lags)"] = lightgbm(
            rows, local, lg, seeds, f"B_h{h} LightGBM (lags)", tuning_log)
        test["LightGBM (lags + network)"], seed_mae["LightGBM (lags + network)"] = lightgbm(
            rows, network, lg, seeds, f"B_h{h} LightGBM (lags + network)", tuning_log)
        names = ["Persistence", "Station mean", "Chen ensemble", "Ridge (lags)", "LightGBM (lags)",
                 "LightGBM (lags + network)"]
        tab = evaluate(test, names, "Persistence", seed_mae)
        tab.insert(0, "horizon", h)
        tables.append(tab)
        test.to_csv(out / "predictions" / f"B_h{h}.csv.gz", index=False, float_format="%.6f")
        print(f"\n=== Task B, horizon {h} day(s)  ({time.time() - t0:.0f}s, {len(local)} local features)")
        print(tab[["model", "MAE", "RMSE", "R2", "skill_vs_Persistence_pct", "DM_p"]].round(5).to_string(index=False))
    pd.concat(tables).to_csv(out / "tables" / "B_forecast_baselines.csv", index=False, float_format="%.6f")

    # ---------------------------------------------------------------- Task C
    t0 = time.time()
    sc = p2["soft_sensor"]
    rows = make_tabular(cube, 0, NON_PH_COLS, lags=sc["lags"], calendar=True, val_days=p2["data"]["val_days"])
    test = rows[rows["split"] == "test"][["origin", "target_day", "station", "y"]].copy()
    lag_cols = ["station"] + [c for c in rows.columns if c.endswith(tuple(f"_l{k}" for k in sc["lags"]))
                              or c.startswith("doy")]
    day_cols = ["station"] + [f"{cube.names[c]}_l0" for c in NON_PH_COLS] + ["doy_sin", "doy_cos"]
    seed_mae = {}
    test["Station mean"] = station_mean(rows)
    test["Chen ensemble"] = chen_ensemble(rows, [f"{cube.names[c]}_l0" for c in NON_PH_COLS], p1, p2["seed"])
    test["Ridge (lags)"] = ridge(rows, [c for c in lag_cols if c != "station"])
    test["LightGBM (day t)"], seed_mae["LightGBM (day t)"] = lightgbm(rows, day_cols, lg, seeds,
                                                                      "C LightGBM (day t)", tuning_log)
    test["LightGBM (lags)"], seed_mae["LightGBM (lags)"] = lightgbm(rows, lag_cols, lg, seeds,
                                                                    "C LightGBM (lags)", tuning_log)
    names = ["Station mean", "Chen ensemble", "Ridge (lags)", "LightGBM (day t)", "LightGBM (lags)"]
    tab = evaluate(test, names, "Station mean", seed_mae)
    tab.to_csv(out / "tables" / "C_soft_sensor_baselines.csv", index=False, float_format="%.6f")
    test.to_csv(out / "predictions" / "C_soft_sensor.csv.gz", index=False, float_format="%.6f")
    print(f"\n=== Task C, soft sensor  ({time.time() - t0:.0f}s)")
    print(tab[["model", "MAE", "RMSE", "R2", "skill_vs_Station mean_pct", "DM_p"]].round(5).to_string(index=False))
    pd.DataFrame(tuning_log).to_csv(out / "tables" / "B_C_lightgbm_tuning.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
