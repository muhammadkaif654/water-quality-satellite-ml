"""External validation: do models trained on UCI 733 (2016-2017) still work on 2018-2026?

UCI 733 ends on 2018-01-01 and the USGS records of the same 37 stations continue the next day. Each UCI column
is the USGS daily series divided by a fixed constant (verified: r = 0.988-0.99999), so we convert the
2018-2026 USGS data into the exact UCI scale and append it: one continuous record of 2016-01-28 .. 2026-11-24.

Models are trained only on the 705 UCI days and tested, unchanged, on every later day with an observed target
(about 116,000 station-days, 11 times the original test set). Missing USGS values stay missing: LightGBM handles
them natively; every model is scored on the same rows (where persistence is also available).

Experiments
    forecasting 1/3/7 days ahead: persistence, LightGBM with lags (hyperparameters from src/phase2/baselines.py)
    soft sensor (no pH input): station mean, LightGBM with lags
    conformal intervals over 8 years: point model fit on UCI days 0..644, calibrated on 645..704; static split
    conformal, locally weighted (LW), rolling LW and ACI-LW (src/phase2/uncertainty.py)

Run:  python -m src.phase2.external          (needs data/external/usgs/daily_long.csv.gz)
      python -m src.phase2.external --export (writes data/processed/uci733_usgs_2016_2026.npz for Kaggle notebook 4)
Out:  results/phase2/tables/E_scaling.csv, E_forecast.csv, E_forecast_by_year.csv, E_conformal_by_year.csv,
      E_sanity.csv; results/phase2/predictions/E_<task>.csv.gz (rows used for scoring)
      results/phase2/figures/E_external_by_year.png
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMRegressor

from src.phase2.data import NON_PH_COLS, Cube, load_cube, make_tabular, usgs_site_number
from src.phase2.evaluation import daily_abs_error, diebold_mariano, metrics, skill
from src.phase2.uncertainty import (as_X, conformal_quantile, interval_metrics, lgb_params, online_intervals,
                                    scale_model)
from src.utils import ROOT

TAB, FIG = ROOT / "results" / "phase2" / "tables", ROOT / "results" / "phase2" / "figures"
# USGS series behind each UCI column (src/phase2/verify_labels.py), then the target
SERIES = [("specific_conductance", "max"), ("pH", "min"), ("specific_conductance", "min"),
          ("specific_conductance", "mean"), ("dissolved_oxygen", "max"), ("pH", "median"),
          ("dissolved_oxygen", "mean"), ("dissolved_oxygen", "min"), ("temperature", "mean"),
          ("temperature", "min"), ("temperature", "max")]
TARGET = ("pH", "max")
END = "2026-11-24"


def long_cube(usgs_overlap: bool = False, start: str | None = None) -> tuple[Cube, pd.DataFrame]:
    """UCI days followed by the converted USGS days, as one Cube (n_train = number of UCI days).

    usgs_overlap=True replaces the UCI test days (423..704) by the converted USGS values of the same days: a
    sanity check that models trained on UCI behave the same on converted USGS inputs.
    start="2010-01-01" also prepends the converted USGS days from `start` to 2016-01-27 (more history);
    n_train then counts every day before 2018-01-02.
    """
    cube = load_cube(str(ROOT / "data" / "raw" / "water_dataset.mat"))
    sites = [usgs_site_number(i) for i in cube.station_ids]
    d = pd.read_csv(ROOT / "data" / "external" / "usgs" / "daily_long.csv.gz",
                    dtype={"site": str, "qualifier": str}, parse_dates=["date"])
    piv = {k: g.pivot_table(index="date", columns="site", values="value") for k, g in d.groupby(["parameter", "statistic"])}
    new_dates = pd.date_range(cube.dates[-1] + pd.Timedelta(days=1), END, freq="D")
    pre_dates = (pd.date_range(start, cube.dates[0] - pd.Timedelta(days=1), freq="D") if start
                 else pd.DatetimeIndex([]))
    rows, Xn = [], np.full((len(new_dates), cube.N, 11), np.nan)
    Xp, yp = np.full((len(pre_dates), cube.N, 11), np.nan), np.full((len(pre_dates), cube.N), np.nan)
    for j, key in enumerate(SERIES + [TARGET]):
        U = piv[key].reindex(index=cube.dates, columns=sites).to_numpy()
        V = cube.X[:, :, j] if j < 11 else cube.y
        ok = ~np.isnan(U) & (U != 0) & (V != 0)
        div = float(np.median(U[ok] / V[ok]))                       # UCI value = USGS value / div
        if key[0] == "pH":
            # pH columns were divided by round numbers (min 7.8, median 8.2, max 10.8; exact at e.g. stations 1
            # and 18). The median ratio is slightly off (7.84, 8.22) and that small bias breaks forecasts.
            div = round(div, 1)
        exact = float(np.mean(np.abs(V[ok] - U[ok] / div) < 1e-3))
        rows.append({"column": f"col{j}" if j < 11 else "target", "usgs": f"{key[0]} {key[1]}", "divisor": div,
                     "r": float(np.corrcoef(U[ok], V[ok])[0, 1]), "share_exact": exact})
        new = piv[key].reindex(index=new_dates, columns=sites).to_numpy() / div
        pre = piv[key].reindex(index=pre_dates, columns=sites).to_numpy() / div
        if j < 11:
            Xn[:, :, j], Xp[:, :, j] = new, pre
        else:
            yn, yp = new, pre
        if usgs_overlap:
            conv = U[cube.n_train:] / div
            if j < 11:
                cube.X[cube.n_train:, :, j] = conv
            else:
                cube.y[cube.n_train:] = conv
    scaling = pd.DataFrame(rows)
    X = np.concatenate([Xp, cube.X, Xn]).astype(float)
    y = np.concatenate([yp, cube.y, yn]).astype(float)
    dates = pre_dates.append(cube.dates).append(new_dates)
    return Cube(X, y, cube.station_ids, cube.groups, dates, n_train=len(pre_dates) + cube.T), scaling


def lgbm_fit_predict(rows, cols, params, fit_mask, seeds):
    X = as_X(rows, cols)
    y = rows["y"].to_numpy()
    preds = [LGBMRegressor(**params, random_state=s).fit(X[fit_mask], y[fit_mask]).predict(X) for s in seeds]
    return np.mean(preds, axis=0)


def score(df: pd.DataFrame, models: list[str], ref: str) -> list[dict]:
    out, ref_daily = [], daily_abs_error(df, ref).to_numpy()
    ref_mae = metrics(df["y"], df[ref])["MAE"]
    for m in models:
        r = {"model": m, **metrics(df["y"], df[m]), "skill_pct": skill(metrics(df["y"], df[m])["MAE"], ref_mae),
             "n": len(df)}
        if m != ref:
            r["DM"], r["DM_p"], _ = diebold_mariano(daily_abs_error(df, m).to_numpy() - ref_daily)
        out.append(r)
    return out


def sanity_check(p2: dict) -> pd.DataFrame:
    """Train on UCI training days, then score the UCI test days with (a) the original UCI inputs and (b) the
    converted USGS inputs of the same days. Similar skill = the conversion reproduces the dataset."""
    out = []
    for label, overlap in [("original UCI inputs", False), ("converted USGS inputs", True)]:
        cube, _ = long_cube(usgs_overlap=overlap)
        fc = p2["forecast"]
        rows = make_tabular(cube, 1, list(range(11)), lags=fc["lags"], ph_history=True, rolling=fc["rolling"],
                            calendar=True)
        cols = ["station"] + [c for c in rows.columns if c not in
                              ("origin", "target_day", "station", "group", "y", "persistence", "split", "is_val")]
        td, y, per = rows["target_day"].to_numpy(), rows["y"].to_numpy(), rows["persistence"].to_numpy()
        p = lgbm_fit_predict(rows, cols, lgb_params("B_h1"), td < 423, p2["seeds"])
        s = (td >= 423) & (td < 705) & ~np.isnan(y) & ~np.isnan(per)
        mae, pmae = float(np.mean(np.abs(y[s] - p[s]))), float(np.mean(np.abs(y[s] - per[s])))
        out.append({"inputs": label, "LightGBM_MAE": mae, "persistence_MAE": pmae, "skill_pct": skill(mae, pmae)})
    return pd.DataFrame(out)


EXPORT = ROOT / "data" / "processed" / "uci733_usgs_2016_2026.npz"


EXPORT_HISTORY = ROOT / "data" / "processed" / "usgs_2010_2026.npz"


def export_npz(start: str | None = None, path=EXPORT):
    """Write the record in UCI scale (NaN = missing) for the Kaggle notebooks: 2016-2026 for notebook 4, or from
    `start` (e.g. 2010) for notebook 6. day_offset = number of days before 2016-01-28 (UCI day 0)."""
    cube, _ = long_cube(start=start)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, X=cube.X.astype(np.float32), y=cube.y.astype(np.float32),
                        station_ids=cube.station_ids, groups=cube.groups, n_train=cube.n_train,
                        day_offset=cube.n_train - 705, dates=np.array([d.strftime("%Y-%m-%d") for d in cube.dates]))
    print(f"written {path} ({path.stat().st_size / 1e6:.1f} MB): {cube.T} days "
          f"({cube.dates[0].date()} .. {cube.dates[-1].date()}), training days {cube.n_train}, "
          f"measured training targets {np.isfinite(cube.y[:cube.n_train]).sum()}")


def merge_kaggle():
    """Compare Kaggle notebook 4 (Graph WaveNet) with LightGBM on identical 2018-2026 rows, overall and by year."""
    # notebook 4 (external/), notebook 5 part 2 (flow/) and notebook 6 (history/), whichever have been run
    kg = pd.concat([pd.read_csv(f) for f in sorted((ROOT / "results" / "phase2" / "kaggle").glob("*/ext_predictions.csv.gz"))])
    kg = kg[kg["part"] == "test"]
    cube, _ = long_cube()
    rows, yrs = [], []
    for task in ("B_h1", "B_h3", "B_h7", "C_soft"):
        base = pd.read_csv(ROOT / "results" / "phase2" / "predictions" / f"E_{task}.csv.gz")
        ref = "Station mean" if task == "C_soft" else "Persistence"
        df = base[["target_day", "station", "y", ref, "LightGBM (lags)"]].copy()
        models = [ref, "LightGBM (lags)"]
        for m, g in kg[kg["task"] == task].groupby("model"):
            df = df.merge(g[["target_day", "station", "pred"]].rename(columns={"pred": m}), on=["target_day", "station"],
                          how="left", validate="1:1")
            models.append(m)
        assert not df[models].isna().any().any(), f"{task}: rows do not match"
        df["year"] = cube.dates[df["target_day"].to_numpy()].year
        lgb_daily = daily_abs_error(df, "LightGBM (lags)").to_numpy()
        for r in score(df, models, ref):
            if r["model"] not in (ref, "LightGBM (lags)"):
                dm, p, _ = diebold_mariano(daily_abs_error(df, r["model"]).to_numpy() - lgb_daily)
                r.update({"vs_LightGBM_pct": 100 * (r["MAE"] / metrics(df["y"], df["LightGBM (lags)"])["MAE"] - 1),
                          "DM_vs_LightGBM_p": p})
            rows.append({"task": task, **r})
        for yr, g in df.groupby("year"):
            yrs += [{"task": task, "year": yr, **r} for r in score(g, models, ref)]
    res, by_year = pd.DataFrame(rows), pd.DataFrame(yrs)
    res.to_csv(TAB / "E_gwn_vs_lgbm.csv", index=False, float_format="%.6f")
    by_year.to_csv(TAB / "E_gwn_vs_lgbm_by_year.csv", index=False, float_format="%.6f")
    with pd.option_context("display.width", 200):
        print(res[["task", "model", "MAE", "R2", "skill_pct", "vs_LightGBM_pct", "DM_vs_LightGBM_p", "n"]]
              .round(5).to_string(index=False))
        print(by_year.pivot_table(index="year", columns=["task", "model"], values="skill_pct").round(1).to_string())


def main():
    import sys
    if "--export" in sys.argv:
        export_npz()
        return
    if "--export-history" in sys.argv:
        export_npz(start="2010-01-01", path=EXPORT_HISTORY)
        return
    if "--merge" in sys.argv:
        merge_kaggle()
        return
    p2 = yaml.safe_load(open(ROOT / "configs" / "phase2.yaml", encoding="utf-8"))
    sc = sanity_check(p2)
    sc.to_csv(TAB / "E_sanity.csv", index=False, float_format="%.6f")
    print("sanity check (UCI test days, 1 day ahead):\n" + sc.round(5).to_string(index=False))
    cube, scaling = long_cube()
    scaling.to_csv(TAB / "E_scaling.csv", index=False, float_format="%.6f")
    print(scaling.round(4).to_string(index=False))
    T0 = cube.n_train
    year = pd.Series(cube.dates.year, index=np.arange(cube.T))
    seeds, fc = p2["seeds"], p2["forecast"]
    res, res_year, cover_year = [], [], []

    tasks = {"B_h1": 1, "B_h3": 3, "B_h7": 7, "C_soft": 0}
    for task, h in tasks.items():
        if h > 0:
            rows = make_tabular(cube, h, list(range(11)), lags=fc["lags"], ph_history=True, rolling=fc["rolling"],
                                calendar=True, val_days=60)
            ref = "Persistence"
        else:
            rows = make_tabular(cube, 0, NON_PH_COLS, lags=p2["soft_sensor"]["lags"], calendar=True, val_days=60)
            ref = "Station mean"
        cols = ["station"] + [c for c in rows.columns if c not in
                              ("origin", "target_day", "station", "group", "y", "persistence", "split", "is_val")]
        params = lgb_params(task)
        train, test = rows["split"].to_numpy() == "train", rows["split"].to_numpy() == "test"
        train &= rows["y"].notna().to_numpy()
        pred_all = lgbm_fit_predict(rows, cols, params, train, seeds)
        df = rows.loc[test, ["origin", "target_day", "station", "y"]].copy()
        df["LightGBM (lags)"] = pred_all[test]
        if h > 0:
            df["Persistence"] = rows.loc[test, "persistence"].to_numpy()
        means = rows[train].groupby("station")["y"].mean()
        df["Station mean"] = df["station"].map(means)
        df = df.dropna(subset=["y", ref])
        df.to_csv(ROOT / "results" / "phase2" / "predictions" / f"E_{task}.csv.gz", index=False, float_format="%.6f")
        models = ["Persistence", "LightGBM (lags)"] if h > 0 else ["Station mean", "LightGBM (lags)"]
        res += [{"task": task, **r} for r in score(df, models, ref)]
        df["year"] = year.loc[df["target_day"].to_numpy()].to_numpy()
        for yr, g in df.groupby("year"):
            res_year += [{"task": task, "year": yr, **r} for r in score(g, models, ref)]
        print(f"\n=== {task}: {len(df)} external station-days")
        print(pd.DataFrame([r for r in res if r["task"] == task])[["model", "MAE", "RMSE", "R2", "skill_pct", "n"]]
              .round(5).to_string(index=False))

        # ---- conformal intervals over 2018-2026 (point model fit on UCI days 0..644, calibrated on 645..704)
        fit = train & ~rows["is_val"].to_numpy()
        cal = rows["is_val"].to_numpy() & rows["y"].notna().to_numpy()
        pred = lgbm_fit_predict(rows, cols, params, fit, seeds)
        sigma = scale_model(as_X(rows, cols), rows["y"].to_numpy(), fit, rows["target_day"].to_numpy(), params, seeds[0])
        keep = (cal | test) & rows["y"].notna().to_numpy()
        on = pd.DataFrame({"target_day": rows["target_day"].to_numpy()[keep], "station": rows["station"].to_numpy()[keep],
                           "y": rows["y"].to_numpy()[keep], "pred": pred[keep], "sigma": sigma[keep]})
        cal_days = np.unique(rows["target_day"].to_numpy()[cal])
        alpha = p2["conformal"]["alpha"]
        res_cal = np.abs(rows["y"].to_numpy()[cal] - pred[cal])
        q_split = conformal_quantile(res_cal, alpha)
        q_lw = conformal_quantile(res_cal / sigma[cal], alpha)
        te = on[~on["target_day"].isin(cal_days)].sort_values(["target_day", "station"])
        iv = {"Split": (te["pred"] - q_split, te["pred"] + q_split),
              "LW": (te["pred"] - q_lw * te["sigma"], te["pred"] + q_lw * te["sigma"])}
        for name, g in [("Rolling-LW", None), ("ACI-LW", p2["conformal"]["gamma"])]:
            lo, hi = online_intervals(on, h, alpha, p2["conformal"]["window"], g, cal_days)
            iv[name] = (lo.loc[te.index], hi.loc[te.index])
        te_year = year.loc[te["target_day"].to_numpy()].to_numpy()
        for name, (lo, hi) in iv.items():
            m_all = interval_metrics(te["y"], lo, hi, alpha, station=te["station"], day=te["target_day"])
            cover_year.append({"task": task, "method": name, "year": "all", **m_all})
            for yr in np.unique(te_year):
                sel = te_year == yr
                cover_year.append({"task": task, "method": name, "year": int(yr),
                                   **interval_metrics(te["y"][sel], np.asarray(lo)[sel], np.asarray(hi)[sel], alpha)})
        cy = pd.DataFrame([c for c in cover_year if c["task"] == task and c["year"] == "all"])
        print(cy[["method", "coverage", "width", "worst_station_coverage", "worst_30day_coverage"]].round(3)
              .to_string(index=False))

    pd.DataFrame(res).to_csv(TAB / "E_forecast.csv", index=False, float_format="%.6f")
    ry = pd.DataFrame(res_year)
    ry.to_csv(TAB / "E_forecast_by_year.csv", index=False, float_format="%.6f")
    cyr = pd.DataFrame(cover_year)
    cyr.to_csv(TAB / "E_conformal_by_year.csv", index=False, float_format="%.6f")

    # ---- figure: skill per year and coverage per year
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    colors = {"B_h1": "#1F3A5F", "B_h3": "#4E79A7", "B_h7": "#9CC3E6", "C_soft": "#E15759"}
    names = {"B_h1": "1 day ahead", "B_h3": "3 days ahead", "B_h7": "7 days ahead", "C_soft": "soft sensor"}
    for task in tasks:
        g = ry[(ry.task == task) & (ry.model == "LightGBM (lags)")]
        axes[0].plot(g["year"], g["skill_pct"], marker="o", color=colors[task], label=names[task])
        c = cyr[(cyr.task == task) & (cyr.method == "ACI-LW") & (cyr.year != "all")]
        axes[1].plot(c["year"].astype(int), c["coverage"], marker="o", color=colors[task], label=f"ACI-LW, {names[task]}")
        s = cyr[(cyr.task == task) & (cyr.method == "Split") & (cyr.year != "all")]
        axes[1].plot(s["year"].astype(int), s["coverage"], ls="--", color=colors[task], alpha=.6)
    axes[0].axhline(0, color="#444", lw=.8)
    axes[0].set_title("LightGBM trained on 2016-17: skill vs reference, by year", fontsize=10, loc="left")
    axes[0].set_ylabel("% better than persistence / station mean")
    axes[1].axhline(1 - p2["conformal"]["alpha"], color="#444", lw=.8, ls=":")
    axes[1].set_title("90 % interval coverage by year (solid ACI-LW, dashed split)", fontsize=10, loc="left")
    axes[1].set_ylabel("coverage")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "E_external_by_year.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
