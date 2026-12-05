"""Export real Phase 2 data and model outputs for the 3D frontend (frontend/index.html).

Writes frontend/data/app_data.js (window.APP_DATA = {...}), so the page also works when opened directly
from disk. Everything shown is real: station locations (USGS), observed pH, sensor readings and the test-period
predictions of our models. pH is converted to real units: the dataset's target equals pH / 10.8 (checked against
the USGS daily maximum pH, e.g. station 1: pH = 0.000 + 10.800 * y).

Also exported: the physical basin graph used by Graph WaveNet (graph_edges.csv), ACI-LW and split conformal
intervals with abnormal-pH probabilities for LightGBM and Graph WaveNet, and the paper's summary result tables
(results/phase2/tables) for the dashboard's model, uncertainty, warning and external-validation sections.

Run:  python -m src.phase2.export_frontend
"""
from __future__ import annotations

import json
from collections import deque

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import minimum_spanning_tree

from src.phase2.data import load_cube, usgs_site_number
from src.phase2.deep import great_circle_km
from src.utils import ROOT

PH_SCALE = 10.8
HIST = 30                       # days of observed history before the test period
OUT = ROOT / "frontend" / "data" / "app_data.js"
P2 = ROOT / "results" / "phase2"
KEY = ["target_day", "station"]


def river_network(st: pd.DataFrame) -> list[dict]:
    """Schematic river network: minimum spanning tree of each basin's stations, oriented towards the outlet
    (largest drainage area; for tidal stations without drainage area, the southernmost station)."""
    edges = []
    for _, g in st.groupby("basin"):
        idx = g.index.to_numpy()
        if len(idx) < 2:
            continue
        D = great_circle_km(g["lat"].to_numpy(), g["lon"].to_numpy())
        T = minimum_spanning_tree(D).toarray()
        adj = {i: set() for i in range(len(idx))}
        for a, b in zip(*np.nonzero(T)):
            adj[a].add(b), adj[b].add(a)
        da = g["drainage_area_sqmi"].to_numpy()
        root = int(np.nanargmax(da)) if np.isfinite(da).any() else int(np.argmin(g["lat"].to_numpy()))
        seen, q = {root}, deque([root])
        while q:
            p = q.popleft()
            for ch in adj[p]:
                if ch not in seen:
                    seen.add(ch), q.append(ch)
                    edges.append({"from": int(idx[ch]), "to": int(idx[p]), "km": round(float(D[ch, p]), 2)})
    return edges


def project(st: pd.DataFrame) -> pd.DataFrame:
    """Local flat projection per region (Atlanta area / Georgia coast), about 180 scene units across."""
    st = st.copy()
    st["region"] = np.where(st["lat"] > 33, "atlanta", "coast")
    for reg, g in st.groupby("region"):
        lat0, lon0 = g["lat"].mean(), g["lon"].mean()
        x = (g["lon"] - lon0) * np.cos(np.radians(lat0)) * 111.32
        z = -(g["lat"] - lat0) * 110.57
        k = 180.0 / max(x.max() - x.min(), z.max() - z.min())
        st.loc[g.index, "x"], st.loc[g.index, "z"] = x * k, z * k
    return st


def grid(df: pd.DataFrame, col: str, T0: int, nT: int, N: int) -> np.ndarray:
    a = np.full((nT, N), np.nan)
    a[df["target_day"].to_numpy() - T0, df["station"].to_numpy()] = df[col].to_numpy()
    return a


def enc(a: np.ndarray, scale: float = 100.0) -> list:
    """Flat list of integers (value * scale), None for missing: compact JSON."""
    return [None if np.isnan(v) else int(round(v * scale)) for v in a.ravel()]


def results_tables() -> dict:
    """Summary result tables of the paper (results/phase2/tables), passed through unchanged except rounding.
    Errors stay on the dataset's 0-1 scale here; the frontend multiplies by PH_SCALE for pH units."""
    T = P2 / "tables"
    files = {"main": "main_results.csv", "audit": "A_leakage_audit.csv", "columns": "verify_columns.csv",
             "conformal": "D_conformal_gwn.csv", "conformalAll": "D_conformal.csv",
             "byStation": "D_conformal_by_station.csv", "warning": "D_warning.csv",
             "ext": "E_gwn_vs_lgbm.csv", "extYear": "E_gwn_vs_lgbm_by_year.csv",
             "extConfYear": "E_conformal_by_year.csv", "gwnExtConf": "F1_gwn_external_conformal.csv",
             "history": "F6_more_history.csv", "historyYear": "F6_more_history_by_year.csv",
             "unmonitored": "F2_unmonitored_station.csv", "importance": "F4_sensor_importance.csv",
             "oxygen": "G_oxygen.csv", "oxygenExt": "G_oxygen_external.csv", "oxygenIv": "G_oxygen_intervals.csv"}
    out = {}
    for k, f in files.items():
        df = pd.read_csv(T / f)
        num = df.select_dtypes("number").columns
        df[num] = df[num].round(6)
        out[k] = json.loads(df.to_json(orient="records"))
    return out


def main():
    cube = load_cube(str(ROOT / "data" / "raw" / "water_dataset.mat"))
    T0, T, N = cube.n_train, cube.T, cube.N
    nT = T - T0
    st = pd.read_csv(ROOT / "data" / "station_coords.csv", dtype={"site": str, "basin": str})
    st = project(st)

    # observed pH (real units) and sensors (USGS daily means, real units) for history + test
    d0 = T0 - HIST
    obs = cube.y[d0:] * PH_SCALE
    usgs = pd.read_csv(ROOT / "data" / "external" / "usgs" / "daily_long.csv.gz",
                       dtype={"site": str, "qualifier": str}, parse_dates=["date"])
    sites = [usgs_site_number(i) for i in cube.station_ids]
    dates = cube.dates[d0:]
    sensors = {}
    for name, param in [("temp", "temperature"), ("do", "dissolved_oxygen"), ("cond", "specific_conductance")]:
        P = usgs[(usgs.parameter == param) & (usgs.statistic == "mean")].pivot_table(
            index="date", columns="site", values="value").reindex(index=dates, columns=sites)
        sensors[name] = enc(P.to_numpy(), 10.0)

    band_lo = np.percentile(cube.y[:T0], 2.5, axis=0) * PH_SCALE
    band_hi = np.percentile(cube.y[:T0], 97.5, axis=0) * PH_SCALE

    deep = pd.concat([pd.read_csv(f) for f in sorted((P2 / "kaggle").glob("deep*/deep_predictions.csv.gz"))])
    deep = deep[deep["part"] == "test"]
    chron = pd.read_csv(P2 / "kaggle" / "chronos" / "chronos_predictions.csv.gz")
    tasks = {"h1": ("B_h1", "B_h1.csv.gz"), "h3": ("B_h3", "B_h3.csv.gz"), "h7": ("B_h7", "B_h7.csv.gz"),
             "h0": ("C_soft", "C_soft_sensor.csv.gz")}
    gwn_main = "GraphWaveNet-basin-fixed"      # the paper's main model (fixed physical basin graph)
    gwn_adapt = "GraphWaveNet-adaptive-only"   # the GWN variant whose ACI-LW intervals and warnings were computed
    preds, ranges, mae = {}, {}, {}
    for key, (task, fname) in tasks.items():
        base = pd.read_csv(P2 / "predictions" / fname)
        iv = pd.read_csv(P2 / "predictions" / f"D_intervals_{task}.csv.gz")
        ivg = pd.read_csv(P2 / "predictions" / f"D_intervals_gwn_{task}.csv.gz")
        gm = lambda name: deep[(deep["task"] == task) & (deep["model"] == name)].groupby(KEY, as_index=False)["pred"].mean()
        models = {"gwn": gm(gwn_main).rename(columns={"pred": "v"}),
                  "gwnA": gm(gwn_adapt).rename(columns={"pred": "v"}),
                  "lgbm": iv[KEY + ["pred"]].rename(columns={"pred": "v"}),
                  "chen": base[KEY + ["Chen ensemble"]].rename(columns={"Chen ensemble": "v"})}
        if key != "h0":
            models["persist"] = base[KEY + ["Persistence"]].rename(columns={"Persistence": "v"})
            c = chron[(chron["task"] == task) & (chron["model"] == "chronos-bolt-small")]
            models["chronos"] = c[KEY + ["pred"]].rename(columns={"pred": "v"})
        y = grid(base.rename(columns={"y": "v"}), "v", T0, nT, N) * PH_SCALE
        preds[key], mae[key] = {}, {}
        for m, df in models.items():
            a = grid(df, "v", T0, nT, N) * PH_SCALE
            preds[key][m] = enc(a)
            mae[key][m] = round(float(np.nanmean(np.abs(a - y))), 4)
        # intervals (pH units) and abnormal-pH probabilities: LightGBM and Graph WaveNet (adaptive graph)
        ranges[key] = {}
        for m, df in (("lgbm", iv), ("gwnA", ivg)):
            ranges[key][m] = {"lo": enc(grid(df, "ACI-LW_lo", T0, nT, N) * PH_SCALE),
                              "hi": enc(grid(df, "ACI-LW_hi", T0, nT, N) * PH_SCALE),
                              "slo": enc(grid(df, "Split_lo", T0, nT, N) * PH_SCALE),
                              "shi": enc(grid(df, "Split_hi", T0, nT, N) * PH_SCALE),
                              "p_event": enc(grid(df, "p_event", T0, nT, N), 100.0)}

    st_mean = np.nanmean(cube.y[:T0], axis=0) * PH_SCALE
    ge = pd.read_csv(P2 / "tables" / "graph_edges.csv")
    data = {
        "meta": {"phScale": PH_SCALE, "T0": T0, "histStart": d0, "nDays": len(dates), "nTest": nT, "N": N,
                 "dates": [d.strftime("%Y-%m-%d") for d in dates],
                 "exported": pd.Timestamp.now().strftime("%Y-%m-%d"),
                 "note": "Real USGS stations and observed pH; predictions are Phase 2 model outputs on the "
                         "test period (26 Mar 2017 - 1 Jan 2018)."},
        "stations": [{"i": int(r.station_index) - 1, "site": r.site, "name": r.name.title(), "lat": r.lat,
                      "lon": r.lon, "basin": r.basin_name, "basinKey": r.basin_name.split(" ")[0],
                      "region": r.region, "x": round(r.x, 2),
                      "z": round(r.z, 2), "area": None if pd.isna(r.drainage_area_sqmi) else r.drainage_area_sqmi,
                      "bandLo": round(float(band_lo[k]), 2), "bandHi": round(float(band_hi[k]), 2),
                      "mean": round(float(st_mean[k]), 3)}
                     for k, r in enumerate(st.itertuples())],
        "edges": river_network(st),
        # the physical basin graph used by Graph WaveNet: 5 nearest stations in the same basin, Gaussian weights
        "graph": [{"a": int(r.a) - 1, "b": int(r.b) - 1, "km": round(float(r.km), 2), "w": round(float(r.weight), 4)}
                  for r in ge.itertuples()],
        "obs": enc(obs),
        "sensors": sensors,
        "preds": preds,
        "ranges": ranges,
        "mae": mae,
        "models": {"gwn": "Graph WaveNet, basin graph (main model)", "gwnA": "Graph WaveNet, adaptive graph",
                   "lgbm": "LightGBM + adaptive conformal range",
                   "chen": "Base-paper ensemble (Chen 2026)", "persist": "Persistence (tomorrow = today)",
                   "chronos": "Chronos (zero-shot)"},
        "results": results_tables(),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("window.APP_DATA = " + json.dumps(data, separators=(",", ":")) + ";\n", encoding="utf-8")
    print(f"written {OUT} ({OUT.stat().st_size / 1e6:.2f} MB); edges {len(data['edges'])}; MAE (pH units) {mae}")


if __name__ == "__main__":
    main()
