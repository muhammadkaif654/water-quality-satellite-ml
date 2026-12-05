# River Intelligence: 3D frontend

AI-powered river water-quality forecasting and early-warning dashboard for our Phase 2 project (AI 3002, Group 31,
FAST-NUCES Islamabad). It is built on the earlier RiverSense pH dashboard: the same Three.js river diorama of the
37 USGS stations, now inside a multi-section research platform.

## Open it

Serve the folder (recommended):

```
python -m http.server 8765 --directory frontend
```

then open <http://localhost:8765>. Double-clicking `frontend/index.html` also works. An internet connection is
needed the first time (Three.js, ECharts and fonts load from a CDN). No build step and no npm install.

## Sections

| # | Section | What it shows |
|---|---|---|
| 01 | Overview | Cinematic 3D hero, KPIs, key findings, network-wide abnormal-pH snapshot |
| 02 | River Network | 3D GIS: terrain, 2D map, physical basin graph and flow graph views; basin filter; station panel |
| 03 | Forecasting | Observed vs forecast pH for any station and horizon, 90 % bands, trajectory, persistence baseline |
| 04 | Model Laboratory | 16 models on identical test cases, DM significance, graph-variant comparison, sortable table |
| 05 | Uncertainty | ACI-LW vs split conformal: by method, by station, by year, live interval demo |
| 06 | Early Warnings | Severity beacon, station timeline, all-station heatmap, warning-rule comparison |
| 07 | Soft Sensor | Simulated pH-probe failure; pH estimated from the nine non-pH sensor columns |
| 08 | External Validation | 2018-2026 (about 116,000 station-days, no retraining), year by year; dissolved oxygen |
| 09 | Research & Methods | "Why honest forecasting matters" story, data timeline, model diagram, column verification |

## Data (all real, nothing invented)

`frontend/data/app_data.js` is written by `python -m src.phase2.export_frontend` from `results/phase2/`:

- Station positions, names and basins from USGS (`data/station_coords.csv`); the basin graph is
  `results/phase2/tables/graph_edges.csv`; flow direction follows drainage area, as in the paper.
- Observed daily maximum pH and sensor readings (USGS daily means).
- Model outputs on the 2017 test period (26 Mar 2017 - 1 Jan 2018): Graph WaveNet with the basin graph (main
  model), Graph WaveNet with the adaptive graph, LightGBM, Chronos, the base-paper ensemble and persistence.
- ACI-LW and split conformal intervals and abnormal-pH probabilities for LightGBM and Graph WaveNet (adaptive graph).
- The paper's summary tables (model comparison, conformal coverage, warnings, external validation, dissolved oxygen).
- pH in real units: dataset value x 10.8 (checked against USGS).

Severity levels come from the conformal abnormal-pH probability: Healthy < 0.10, Watch 0.10-0.25,
Warning 0.25-0.50, Critical >= 0.50; the paper raises an alarm at 0.25. The river lines in the 3D terrain view are a
schematic network drawn for display. The dashboard replays saved outputs; it is not a live feed. A live version
would call the trained models through an API that returns the same fields.

## Code layout

- `index.html`: app shell and the Three.js scene (inline module)
- `css/app.css`: design system
- `js/core.js`: data access, state, severity, colours, shared widgets
- `js/charts.js`: ECharts theme and helpers
- `js/main.js`: router, top bar, notifications
- `js/views/*.js`: one file per section, built the first time it is opened

## Controls

Drag to orbit, scroll to zoom, click a station to select it. In River Network and Forecasting, the left and right
arrow keys change the day; space plays through time in River Network. Chart cards expand with the corner button.
