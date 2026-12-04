"""Does river discharge improve pH forecasts? (UCI 733 has no flow; USGS records it at 32 of the 37 stations.)

Discharge (USGS 00060, daily mean, src/phase2/discharge.py) is added as five features per row, all known at the
end of the origin day t: log1p(Q) at lags 0, 1, 2; the one-day change of log1p(Q); and log1p(Q) minus its mean over
the past 7 days (a storm-pulse indicator). Stations without a gauge keep NaN, which LightGBM handles natively.

Protocol (same as src/phase2/baselines.py and src/phase2/external.py, no test data used for any choice):
    2017 test     LightGBM (lags) and LightGBM (lags + discharge), each tuned on the 60 validation days by the same
                  grid and early stopping, refit on all training days, three seeds averaged.
    2018-2026     both models trained on the 705 UCI days with the hyperparameters chosen above, applied unchanged.
Scoring: MAE, skill vs persistence (station mean for the soft sensor), DM test of + discharge vs lags,
and MAE on high-flow days (origin-day discharge above the station's 90th percentile of training days).

Run:  python -m src.phase2.hydro       (needs data/external/usgs/discharge_daily.csv.gz)
Out:  results/phase2/tables/H_discharge.csv, H_discharge_tuning.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import yaml

from src.phase2.baselines import lightgbm
from src.phase2.data import NON_PH_COLS, Cube, load_cube, make_tabular, usgs_site_number
from src.phase2.evaluation import block_bootstrap_mae, daily_abs_error, diebold_mariano, metrics, skill
from src.phase2.external import long_cube, lgbm_fit_predict
from src.utils import ROOT

TAB = ROOT / "results" / "phase2" / "tables"
Q_COLS = ["logQ_l0", "logQ_l1", "logQ_l2", "logQ_d1", "logQ_dev7"]
META = ("origin", "target_day", "group", "y", "persistence", "split", "is_val")


def discharge_matrix(cube: Cube) -> np.ndarray:
    """log1p(discharge) as (days, stations), aligned to cube.dates and station order; NaN where missing."""
    wide = pd.read_csv(ROOT / "data" / "external" / "usgs" / "discharge_daily.csv.gz", index_col="date",
                       parse_dates=["date"])
    sites = [usgs_site_number(i) for i in cube.station_ids]
    Q = wide.reindex(index=cube.dates, columns=sites).to_numpy(dtype=float)
    Q[Q < 0] = np.nan
    return np.log1p(Q)


def add_discharge(rows: pd.DataFrame, LQ: np.ndarray) -> pd.DataFrame:
    t, s = rows["origin"].to_numpy(), rows["station"].to_numpy()

    def at(lag):
        tt = t - lag
        out = np.full(len(t), np.nan)
        ok = tt >= 0
        out[ok] = LQ[tt[ok], s[ok]]
        return out

    rows = rows.copy()
    for k in (0, 1, 2):
        rows[f"logQ_l{k}"] = at(k)
    rows["logQ_d1"] = rows["logQ_l0"] - rows["logQ_l1"]
    past7 = np.nanmean(np.stack([at(k) for k in range(7)]), axis=0) if len(t) else np.array([])
    rows["logQ_dev7"] = rows["logQ_l0"] - past7
    return rows


def high_flow_mask(rows: pd.DataFrame, LQ: np.ndarray, n_train: int) -> np.ndarray:
    """Origin-day discharge above the station's 90th percentile over training days."""
    p90 = np.nanpercentile(LQ[:n_train], 90, axis=0)
    return rows["logQ_l0"].to_numpy() > p90[rows["station"].to_numpy()]


def compare(df: pd.DataFrame, ref: str, setting: str, task: str, hf: np.ndarray, gauged: np.ndarray) -> list[dict]:
    out = []
    base = daily_abs_error(df, "LightGBM (lags)").to_numpy()
    ref_mae = metrics(df["y"], df[ref])["MAE"]
    for m in (ref, "LightGBM (lags)", "LightGBM (lags + discharge)"):
        r = {"setting": setting, "task": task, "model": m, **metrics(df["y"], df[m]),
             "skill_pct": skill(metrics(df["y"], df[m])["MAE"], ref_mae), "n": len(df)}
        lo, hi = block_bootstrap_mae(daily_abs_error(df, m).to_numpy())
        r.update({"MAE_CI_low": lo, "MAE_CI_high": hi})
        for name, mask in (("gauged", gauged), ("high_flow", hf)):
            g = df[mask]
            r[f"MAE_{name}"] = metrics(g["y"], g[m])["MAE"] if len(g) else np.nan
            r[f"n_{name}"] = int(mask.sum())
        if m == "LightGBM (lags + discharge)":
            _, p, _ = diebold_mariano(daily_abs_error(df, m).to_numpy() - base)
            r["vs_lags_pct"] = 100 * (r["MAE"] / metrics(df["y"], df["LightGBM (lags)"])["MAE"] - 1)
            r["DM_vs_lags_p"] = p
            gq = df[hf]
            _, p_hf, _ = diebold_mariano(daily_abs_error(gq, m).to_numpy() - daily_abs_error(gq, "LightGBM (lags)").to_numpy())
            r["vs_lags_high_flow_pct"] = 100 * (r["MAE_high_flow"] / metrics(gq["y"], gq["LightGBM (lags)"])["MAE"] - 1)
            r["DM_vs_lags_high_flow_p"] = p_hf
        out.append(r)
    return out


def build_rows(cube: Cube, task: str, p2: dict) -> tuple[pd.DataFrame, list[str], str]:
    fc, sc = p2["forecast"], p2["soft_sensor"]
    if task == "C_soft":
        rows = make_tabular(cube, 0, NON_PH_COLS, lags=sc["lags"], calendar=True, val_days=p2["data"]["val_days"])
        cols = ["station"] + [c for c in rows.columns if c.endswith(tuple(f"_l{k}" for k in sc["lags"]))
                              or c.startswith("doy")]
        return rows, cols, "Station mean"
    h = int(task.split("h")[1])
    rows = make_tabular(cube, h, list(range(11)), lags=fc["lags"], ph_history=True, rolling=fc["rolling"],
                        calendar=True, val_days=p2["data"]["val_days"])
    cols = [c for c in rows.columns if c not in META]
    return rows, cols, "Persistence"


def main():
    p2 = yaml.safe_load(open(ROOT / "configs" / "phase2.yaml", encoding="utf-8"))
    seeds, lg = p2["seeds"], p2["lightgbm"]
    tasks = ["B_h1", "B_h3", "B_h7", "C_soft"]
    res, log = [], []

    # ---------------- 2017 benchmark test (UCI split), each model tuned on the validation days
    cube = load_cube(str(ROOT / p2["paths"]["dataset"]))
    LQ = discharge_matrix(cube)
    gauged_st = np.isfinite(LQ).any(axis=0)
    print(f"stations with discharge: {gauged_st.sum()} of {cube.N}; "
          f"coverage of station-days {np.isfinite(LQ).mean():.1%}")
    chosen = {}
    for task in tasks:
        rows, cols, ref = build_rows(cube, task, p2)
        rows = add_discharge(rows, LQ)
        te = rows["split"].to_numpy() == "test"
        df = rows.loc[te, ["origin", "target_day", "station", "y"]].copy()
        if ref == "Persistence":
            df[ref] = rows.loc[te, "persistence"].to_numpy()
        else:
            tr = rows["split"] == "train"
            df[ref] = df["station"].map(rows[tr].groupby("station")["y"].mean())
        for name, c in (("LightGBM (lags)", cols), ("LightGBM (lags + discharge)", cols + Q_COLS)):
            df[name], _ = lightgbm(rows, c, lg, seeds, f"{task} {name}", log)
            chosen[(task, name)] = log[-1]
        hf = high_flow_mask(rows.loc[te], LQ, cube.n_train)
        gauged = gauged_st[df["station"].to_numpy()]
        res += compare(df, ref, "2017 test", task, hf, gauged)
        print(pd.DataFrame([r for r in res if r["task"] == task and r["setting"] == "2017 test"])
              [["task", "model", "MAE", "skill_pct", "MAE_high_flow"]].round(4).to_string(index=False))

    # ---------------- 2018-2026, trained on the 705 UCI days, hyperparameters from above
    cube, _ = long_cube()
    LQ = discharge_matrix(cube)
    for task in tasks:
        rows, cols, ref = build_rows(cube, task, p2)
        rows = add_discharge(rows, LQ)
        train = (rows["split"].to_numpy() == "train") & rows["y"].notna().to_numpy()
        te = rows["split"].to_numpy() == "test"
        df = rows.loc[te, ["origin", "target_day", "station", "y"]].copy()
        if ref == "Persistence":
            df[ref] = rows.loc[te, "persistence"].to_numpy()
        else:
            df[ref] = df["station"].map(rows[train].groupby("station")["y"].mean())
        for name, c in (("LightGBM (lags)", cols), ("LightGBM (lags + discharge)", cols + Q_COLS)):
            ch = chosen[(task, name)]
            params = dict(num_leaves=int(ch["num_leaves"]), min_child_samples=int(ch["min_child_samples"]),
                          objective=ch["objective"], n_estimators=int(ch["best_iteration"]),
                          learning_rate=lg["learning_rate"], subsample=lg["subsample"],
                          subsample_freq=lg["subsample_freq"], colsample_bytree=lg["colsample_bytree"],
                          n_jobs=-1, verbose=-1)
            df[name] = lgbm_fit_predict(rows, c, params, train, seeds)[te]
        keep = df[["y", ref]].notna().all(axis=1).to_numpy()
        hf = high_flow_mask(rows.loc[te], LQ, cube.n_train)[keep]
        df = df[keep]
        gauged = gauged_st[df["station"].to_numpy()]
        res += compare(df, ref, "2018-2026", task, hf, gauged)
        print(pd.DataFrame([r for r in res if r["task"] == task and r["setting"] == "2018-2026"])
              [["task", "model", "MAE", "skill_pct", "MAE_high_flow", "n"]].round(4).to_string(index=False))

    out = pd.DataFrame(res)
    out.to_csv(TAB / "H_discharge.csv", index=False, float_format="%.6f")
    pd.DataFrame(log).to_csv(TAB / "H_discharge_tuning.csv", index=False, float_format="%.6f")
    with pd.option_context("display.width", 220):
        print(out[out["model"] == "LightGBM (lags + discharge)"][
            ["setting", "task", "MAE", "vs_lags_pct", "DM_vs_lags_p", "vs_lags_high_flow_pct",
             "DM_vs_lags_high_flow_p", "n_high_flow"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
