"""Station table and the basin-aware distance graph used by Graph WaveNet.

Reads the USGS station metadata (data/external/usgs/sites.csv, from `python -m src.phase2.usgs`) and writes
    data/station_coords.csv             37 stations: coordinates, USGS hydrologic unit (HUC-8), river basin
                                         (HUC-6), drainage area, name. USGS data, public domain.
    results/phase2/tables/graph_edges.csv
    results/phase2/figures/graph_stations.png   map of the stations, basins and graph edges

Run:  python -m src.phase2.graph
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.phase2.data import load_cube
from src.phase2.deep import distance_adjacency, great_circle_km, group_adjacency
from src.utils import ROOT

BASIN_NAMES = {"030601": "Savannah", "030602": "Ogeechee", "030701": "Altamaha (South River, Ocmulgee)",
               "031300": "Apalachicola (Chattahoochee, Flint)"}
K = 5


def station_table() -> pd.DataFrame:
    """Stations in DATA-ROW order: the USGS site numbers in text order (see src/phase2/data.load_cube)."""
    s = pd.read_csv(ROOT / "data" / "external" / "usgs" / "sites.csv", dtype={"site": str, "huc": str})
    s = s.sort_values("site").reset_index(drop=True)
    s["station_index"] = np.arange(1, len(s) + 1)
    cube = load_cube(str(ROOT / "data" / "raw" / "water_dataset.mat"))
    assert (s["station_id"].to_numpy() == cube.station_ids).all() and (s["group"].to_numpy() == cube.groups).all()
    s["basin"] = s["huc"].str[:6]
    s["basin_name"] = s["basin"].map(BASIN_NAMES)
    return s[["station_index", "station_id", "site", "group", "lat", "lon", "huc", "basin", "basin_name",
              "drainage_area_sqmi", "name"]]


def main():
    s = station_table()
    s.to_csv(ROOT / "data" / "station_coords.csv", index=False)
    W = distance_adjacency(s["lat"].to_numpy(), s["lon"].to_numpy(), s["basin"].to_numpy(), k=K)
    G = group_adjacency(s["group"].to_numpy())
    D = great_circle_km(s["lat"].to_numpy(), s["lon"].to_numpy())
    i, j = np.nonzero(np.triu(W))
    edges = pd.DataFrame({"a": i + 1, "b": j + 1, "km": D[i, j], "weight": W[i, j]})
    edges.to_csv(ROOT / "results" / "phase2" / "tables" / "graph_edges.csv", index=False, float_format="%.4f")
    cross = int(np.triu(G * (s["basin"].to_numpy()[:, None] != s["basin"].to_numpy()[None, :])).sum())
    print(f"basin graph: {len(edges)} edges, median length {edges['km'].median():.1f} km, "
          f"isolated stations: {[k + 1 for k in np.flatnonzero(W.sum(1) == 0)]}")
    print(f"water-system group graph: {int(np.triu(G).sum())} edges, of which {cross} join different river basins")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})
    colors = {"030601": "#4E79A7", "030602": "#9C755F", "030701": "#E15759", "031300": "#59A14F"}
    for ax, (lo, hi, title) in zip(axes, [((-84.8, -83.7), (33.3, 33.95), "Atlanta area"),
                                         ((-81.45, -81.0), (31.4, 32.3), "Georgia coast")]):
        for _, e in edges.iterrows():
            a, b = s.iloc[int(e["a"]) - 1], s.iloc[int(e["b"]) - 1]
            ax.plot([a["lon"], b["lon"]], [a["lat"], b["lat"]], color="#888", lw=0.5 + 2 * e["weight"], zorder=1)
        for bsn, g in s.groupby("basin"):
            ax.scatter(g["lon"], g["lat"], s=36, color=colors[bsn], edgecolor="white", lw=0.6, zorder=3,
                       label=BASIN_NAMES[bsn])
            for _, r in g.iterrows():
                if lo[0] <= r["lon"] <= lo[1] and hi[0] <= r["lat"] <= hi[1]:
                    ax.annotate(str(r["station_index"]), (r["lon"], r["lat"]), fontsize=6.5,
                                xytext=(3, 3), textcoords="offset points")
        ax.set_xlim(*lo)
        ax.set_ylim(*hi)
        ax.set_aspect(1 / np.cos(np.radians(np.mean(hi))))
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("longitude", fontsize=8)
        ax.tick_params(labelsize=7.5)
    axes[0].set_ylabel("latitude", fontsize=8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle(f"Basin-aware station graph: {K} nearest stations within the same river basin "
                 f"(line width = edge weight)", fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(ROOT / "results" / "phase2" / "figures" / "graph_stations.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
