"""Build the Phase 2 paper's LaTeX tables and figures from the result tables, and pack the Overleaf zip.

Every number in the tables comes from results/phase2/tables/*.csv, so the paper can be rebuilt as results change.
The text itself is in report/phase2/paper/main.tex (hand-written) and references.bib.

Run:  python -m src.phase2.make_paper
Out:  report/phase2/paper/tables/*.tex, report/phase2/paper/figures/*.png, report/phase2/phase2_overleaf.zip
"""
from __future__ import annotations

import shutil
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils import ROOT

TAB = ROOT / "results" / "phase2" / "tables"
FIG = ROOT / "results" / "phase2" / "figures"
PAPER = ROOT / "report" / "phase2" / "paper"
OUT_T, OUT_F = PAPER / "tables", PAPER / "figures"
TASKS = ["B_h1", "B_h3", "B_h7", "C_soft"]


def write(name: str, body: str):
    (OUT_T / f"{name}.tex").write_text(body.strip() + "\n", encoding="utf-8")


def tabular(cols: str, head: list[str], rows: list[list[str]], mid: dict[int, str] | None = None) -> str:
    """booktabs tabular; mid maps a row index to a line inserted before it (e.g. a \\midrule or group header)."""
    mid = mid or {}
    lines = [f"\\begin{{tabular}}{{{cols}}}", "\\toprule", " & ".join(head) + " \\\\", "\\midrule"]
    for i, r in enumerate(rows):
        if i in mid:
            lines.append(mid[i])
        lines.append(" & ".join(r) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def bold_min(values: list[float | None], fmt) -> list[str]:
    """Format values and bold every one that equals the minimum after rounding (ties are all bold)."""
    ok = [v for v in values if v is not None and not np.isnan(v)]
    best = fmt(min(ok)) if ok else None
    return ["--" if v is None or np.isnan(v) else (f"\\textbf{{{fmt(v)}}}" if fmt(v) == best else fmt(v))
            for v in values]


def bold_max(values: list[float | None], fmt) -> list[str]:
    return bold_min([None if v is None or np.isnan(v) else -v for v in values], lambda x: fmt(-x))


def pct(x: float, plus=True) -> str:
    if abs(x) < 0.05:
        return "0.0"
    return f"{'+' if plus and x > 0 else ''}{x:.1f}".replace("-", "$-$")


# ------------------------------------------------------------------ tables

def audit_table():
    a = pd.read_csv(TAB / "A_leakage_audit.csv")
    labels = {"A1": "Published: same-day pH inputs, time split", "A2": "A1 with a random split",
              "A3": "``No pH'' by file labels, random split", "A4": "``No pH'' by file labels, time split",
              "A5": "No pH input at all (honest soft sensor)", "A6": "Next-day forecast from day-$t$ inputs"}
    rows = []
    for p, lab in labels.items():
        e = a[(a.protocol == p) & (a.model == "Ensemble")].iloc[0]
        rows.append([p, lab, f"{1e3 * e.MAE_mean:.2f}", f"{e.R2_mean:.3f}", pct(e.MAE_vs_A1_pct)])
    per = a[a.model == "Persistence"].iloc[0]
    rows.append(["", "Persistence, $\\hat y_{t+1}=y_t$", f"{1e3 * per.MAE_mean:.2f}", "--", pct(per.MAE_vs_A1_pct)])
    write("audit", tabular("@{}llccr@{}", ["", "Evaluation protocol", "MAE$\\times10^3$", "$R^2$", "$\\Delta$\\%"],
                           rows, {6: "\\midrule"}))


MAIN_ROWS = [
    ("Persistence / station mean$^a$", {"B": "Persistence", "C": "Station mean"}),
    ("Chen ensemble~\\cite{chen2026ensemble}", "Chen ensemble"),
    ("Ridge (lags)", "Ridge (lags)"),
    ("LightGBM (lags)", "LightGBM (lags)"),
    ("LightGBM (lags + group pH)", "LightGBM (lags + network)"),
    ("Chronos-Bolt small, zero-shot", "Chronos (chronos-bolt-small)"),
    ("Chronos-Bolt base, zero-shot", "Chronos (chronos-bolt-base)"),
    ("LSTM", "LSTM"),
    ("TCN", "TCN"),
    ("DLinear", "DLinear"),
    ("PatchTST", "PatchTST"),
    ("iTransformer", "iTransformer"),
    ("AGCRN (learned graph)", "AGCRN"),
    ("GWN, no graph", "GraphWaveNet-no-graph"),
    ("GWN, learned graph only", "GraphWaveNet-adaptive-only"),
    ("GWN, file groups + learned", "GraphWaveNet"),
    ("GWN, basin graph (fixed)", "GraphWaveNet-basin-fixed"),
    ("GWN, basin + learned", "GraphWaveNet-basin"),
    ("GWN, flow graph (fixed)", "GraphWaveNet-flow-fixed"),
    ("GWN, flow + learned", "GraphWaveNet-flow"),
]


def main_table():
    r = pd.read_csv(TAB / "main_results.csv")

    def get(task, model):
        g = r[(r.task == task) & (r.model == model)]
        return float(g.MAE.iloc[0]) if len(g) else None

    cols = {t: [] for t in TASKS}
    for _, m in MAIN_ROWS:
        for t in TASKS:
            name = m if isinstance(m, str) else m[t[0]]
            cols[t].append(get(t, name))
    fmt = {t: bold_min(cols[t], lambda v: f"{1e3 * v:.2f}") for t in TASKS}
    rows = [[lab] + [fmt[t][i] for t in TASKS] for i, (lab, _) in enumerate(MAIN_ROWS)]
    ref = {t: cols[t][0] for t in TASKS}
    best = {t: min(v for v in cols[t] if v is not None) for t in TASKS}
    rows.append(["\\emph{Best skill over reference (\\%)}"] + [pct(100 * (1 - best[t] / ref[t])) for t in TASKS])
    write("main_results", tabular("@{}lcccc@{}", ["Model", "1 day", "3 days", "7 days", "Soft sensor"], rows,
                                  {1: "\\midrule", 7: "\\midrule", 13: "\\midrule", 20: "\\midrule"}))


def pairwise_table():
    t = pd.read_csv(TAB / "B_pairwise_tests.csv")
    pairs = [("GraphWaveNet-basin", "LightGBM (lags)", "GWN basin+learned vs LightGBM"),
             ("GraphWaveNet-basin-fixed", "GraphWaveNet-no-graph", "GWN basin graph vs no graph"),
             ("GraphWaveNet-basin", "GraphWaveNet-no-graph", "GWN basin+learned vs no graph"),
             ("GraphWaveNet-basin", "GraphWaveNet", "basin vs file-group graph"),
             ("GraphWaveNet-flow-fixed", "GraphWaveNet-basin-fixed", "flow vs basin graph (fixed)"),
             ("GraphWaveNet-flow", "GraphWaveNet-basin", "flow vs basin (+learned)")]
    rows = []
    for a, b, lab in pairs:
        cells = [lab]
        for task in TASKS:
            g = t[(t.task == task) & (t.A == a) & (t.B == b)]
            if not len(g):
                cells.append("--")
                continue
            d, p = float(g.diff_pct.iloc[0]), float(g.p_holm.iloc[0])
            star = "$^{*}$" if p < 0.05 else ""
            cells.append(f"{pct(d)}{star}")
        rows.append(cells)
    write("pairwise", tabular("@{}lcccc@{}", ["Comparison (A vs B)", "1 d", "3 d", "7 d", "Soft"], rows))


def conformal_table():
    c = pd.read_csv(TAB / "D_conformal.csv")
    h = pd.read_csv(TAB / "H_conformal_plus.csv")           # NexCP-LW and QT-LW (src/phase2/conformal_plus.py)
    c = pd.concat([c, h[(h.setting == "2017 test") & h.method.isin(["NexCP-LW", "QT-LW"])]])
    methods = ["QR", "Split", "Mondrian", "LW", "CQR", "Rolling-LW", "NexCP-LW", "QT-LW", "ACI-LW"]
    rows = []
    for m in methods:
        cells = [m if m != "ACI-LW" else "\\textbf{ACI-LW}"]
        for t in TASKS:
            g = c[(c.task == t) & (c.method == m)].iloc[0]
            cells.append(f"{g.coverage:.2f} / {g.worst_station_coverage:.2f} / {g.coverage_events:.2f}")
        rows.append(cells)
    # sharpness: mean width and Winkler (interval) score, both in pH units (x10.8); lowest Winkler per task in bold
    head = len(rows)
    wink = {t: bold_min([float(c[(c.task == t) & (c.method == m)].winkler.iloc[0]) for m in methods],
                        lambda v: f"{10.8 * v:.3f}") for t in TASKS}
    for i, m in enumerate(methods):
        cells = [m]
        for t in TASKS:
            g = c[(c.task == t) & (c.method == m)].iloc[0]
            cells.append(f"{10.8 * g.width:.2f} ({wink[t][i]})")
        rows.append(cells)
    write("conformal", tabular("@{}lcccc@{}", ["Method", "1 day", "3 days", "7 days", "Soft sensor"], rows,
                               {head: "\\midrule\n\\multicolumn{5}{@{}l}{\\emph{Mean width, pH (Winkler score, pH; "
                                      "lower is better)}} \\\\"}))


def warning_table():
    w = pd.read_csv(TAB / "D_warning.csv")
    w = w[w.task == "B_h1"]
    rules = [("Today already abnormal", "Today abnormal"), ("LightGBM point forecast", "LightGBM point forecast"),
             ("LightGBM ACI-LW interval", "LightGBM interval (ACI-LW)"),
             ("LightGBM conformal prob.\\ $\\geq0.25$", "LightGBM probability"),
             ("LightGBM classifier", "Classifier"), ("GWN point forecast", "Graph WaveNet point forecast"),
             ("GWN ACI-LW interval", "Graph WaveNet interval (ACI-LW)"),
             ("GWN conformal prob.\\ $\\geq0.25$", "Graph WaveNet probability")]
    sel = [w[w.rule == r].iloc[0] for _, r in rules]
    cols = {"PR_AUC": bold_max([s.PR_AUC for s in sel], lambda v: f"{v:.2f}"),
            "recall": [f"{s.recall:.2f}" for s in sel],
            "recall_onsets": [f"{s.recall_onsets:.2f}" for s in sel],
            "precision": [f"{s.precision:.2f}" for s in sel],
            "fa": [f"{s.false_alarms_per_station_30d:.1f}" for s in sel]}
    rows = [[lab] + [cols[k][i] for k in cols] for i, (lab, _) in enumerate(rules)]
    write("warning", tabular("@{}lccccc@{}", ["Rule (1 day ahead)", "PR-AUC", "Rec.", "Rec.\\ new", "Prec.",
                                              "FA/30d"], rows, {5: "\\midrule"}))


def discharge_table():
    d = pd.read_csv(TAB / "H_discharge.csv")
    r = pd.read_csv(TAB / "main_results.csv")             # GWN on 2017 (collect.py)
    e = pd.read_csv(TAB / "E_gwn_vs_lgbm.csv")            # GWN on 2018-2026 (external.py --merge)
    nm = pd.read_csv(TAB / "H_new_models.csv")            # GWN + discharge vs GWN, DM tests (new_models.py)
    star = lambda p: "$^{*}$" if p < 0.05 else ""
    q = "LightGBM (lags + discharge)"

    def lgb(setting, model, t):
        return d[(d.setting == setting) & (d.model == model) & (d.task == t)].iloc[0]

    def gwn(setting, model, t):
        src = r if setting == "2017 test" else e
        return float(src[(src.task == t) & (src.model == model)].skill_pct.iloc[0])

    def arrow(a, b):
        return f"{pct(a)} $\\to$ {pct(b)}"

    rows = []
    for setting, lab in [("2017 test", "2017"), ("2018-2026", "2018--26")]:
        rows.append([f"LightGBM ({lab})"] + [arrow(lgb(setting, "LightGBM (lags)", t).skill_pct,
                                                   lgb(setting, q, t).skill_pct) for t in TASKS])
        rows.append([f"GWN, basin ({lab})"] + [arrow(gwn(setting, "GraphWaveNet-basin-fixed", t),
                                                     gwn(setting, "GraphWaveNet-basin-fixed+Q", t)) for t in TASKS])
    for col, p, lab in [("vs_lags_pct", "DM_vs_lags_p", "LightGBM, all days"),
                        ("vs_lags_high_flow_pct", "DM_vs_lags_high_flow_p", "LightGBM, high-flow days")]:
        rows.append([lab] + [" / ".join(pct(lgb(s_, q, t)[col]) + star(lgb(s_, q, t)[p])
                                        for s_ in ("2017 test", "2018-2026")) for t in TASKS])
    cells = []
    for t in TASKS:
        g = [nm[(nm.setting == s_) & (nm.task == t) & (nm.A == "GraphWaveNet-basin-fixed+Q")].iloc[0]
             for s_ in ("2017 test", "2018-2026")]
        cells.append(" / ".join(pct(x.diff_pct) + star(x.p) for x in g))
    rows.append(["GWN, all days"] + cells)
    write("discharge", tabular("@{}lcccc@{}", ["Skill (\\%): without $\\to$ with", "1 day", "3 days", "7 days",
                                               "Soft"], rows,
                               {4: "\\midrule\n\\multicolumn{5}{@{}l}{\\emph{Error change with discharge (\\%), "
                                   "2017 / 2018--26}} \\\\"}))


def epa_table():
    w = pd.read_csv(TAB / "H_epa_warning.csv")
    rules = [("Today exceeds", "Today exceeds"), ("Point forecast", "LightGBM point forecast"),
             ("Conformal prob.\\ $\\geq0.25$", "LightGBM probability"),
             ("ACI-LW interval", "LightGBM interval (ACI-LW)")]
    rows, mid = [], {}
    for k, (t, lab) in enumerate([("B_h1", "1 day"), ("B_h3", "3 days"), ("B_h7", "7 days")]):
        mid[len(rows)] = (("" if k == 0 else "\\midrule\n") +
                          f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{lab} ahead}}}} \\\\")
        for name, r in rules:
            cells = [name]
            for s_ in ("2017 test", "2018-2026"):
                g = w[(w.setting == s_) & (w.task == t) & (w.rule == r)].iloc[0]
                cells += [f"{g.recall:.2f} / {g.recall_onsets:.2f}", f"{g.false_alarms_per_station_30d:.2f}"]
            rows.append(cells)
    write("epa", tabular("@{}lcccc@{}", ["Rule", "Rec.\\ / new (2017)", "FA/30d", "Rec.\\ / new (18--26)", "FA/30d"],
                         rows, mid))


def external_table():
    e = pd.read_csv(TAB / "E_gwn_vs_lgbm.csv")
    f6 = pd.read_csv(TAB / "F6_more_history.csv")
    cy = pd.read_csv(TAB / "E_conformal_by_year.csv")
    f1 = pd.read_csv(TAB / "F1_gwn_external_conformal.csv")

    def ext(task, model):
        return float(e[(e.task == task) & (e.model == model)].skill_pct.iloc[0])

    def hist(task, model):
        return float(f6[(f6.task == task) & (f6.model == model)].skill_pct.iloc[0])

    spec = [("\\emph{Trained on 2016--17 (705 UCI days)}", None),
            ("LightGBM (lags)", lambda t: ext(t, "LightGBM (lags)")),
            ("DLinear", lambda t: ext(t, "DLinear")),
            ("PatchTST", lambda t: ext(t, "PatchTST")),
            ("iTransformer", lambda t: ext(t, "iTransformer")),
            ("AGCRN (learned graph)", lambda t: ext(t, "AGCRN")),
            ("GWN, no graph", lambda t: ext(t, "GraphWaveNet-no-graph")),
            ("GWN, basin graph (fixed)", lambda t: ext(t, "GraphWaveNet-basin-fixed")),
            ("GWN, basin + learned", lambda t: ext(t, "GraphWaveNet-basin")),
            ("GWN, flow graph (fixed)", lambda t: ext(t, "GraphWaveNet-flow-fixed")),
            ("GWN, flow + learned", lambda t: ext(t, "GraphWaveNet-flow")),
            ("\\emph{Trained on 2010--17 USGS records}", None),
            ("LightGBM (lags)", lambda t: hist(t, "LightGBM 2010-2017")),
            ("GWN, basin graph (fixed)", lambda t: hist(t, "Graph WaveNet 2010-2017"))]
    vals = {t: [fn(t) if fn else None for _, fn in spec] for t in TASKS}
    fmt = {t: bold_max([v if v is not None else np.nan for v in vals[t]], pct) for t in TASKS}
    rows = []
    for i, (lab, fn) in enumerate(spec):
        rows.append([f"\\multicolumn{{5}}{{@{{}}l}}{{{lab}}}"] if fn is None else [lab] + [fmt[t][i] for t in TASKS])

    def cov(df, method):
        g = df[(df.method == method) & (df.year == "all")]
        return [f"{g[g.task == t].coverage.iloc[0]:.2f}" for t in TASKS]

    rows.append(["\\multicolumn{5}{@{}l}{\\emph{90\\,\\% interval coverage, 2018--2026 (target 0.90)}}"])
    rows.append(["Split conformal, LightGBM"] + cov(cy, "Split"))
    rows.append(["ACI-LW, LightGBM"] + cov(cy, "ACI-LW"))
    rows.append(["ACI-LW, GWN (basin)"] + cov(f1, "ACI-LW"))
    write("external", tabular("@{}lcccc@{}", ["Model", "1 day", "3 days", "7 days", "Soft sensor"], rows,
                              {11: "\\midrule", 14: "\\midrule"}))


def extra_tables():
    f2 = pd.read_csv(TAB / "F2_unmonitored_station.csv")
    labels = {"copy nearest station's pH": "Copy nearest station's pH",
              "copy basin-mean pH": "Copy basin-mean pH",
              "own sensors only": "Unseen station, own sensors",
              "own sensors + neighbors' pH": "Unseen station, + neighbors' pH",
              "own sensors + neighbours' pH": "Unseen station, + neighbors' pH",
              "station mean (known station)": "Known station, its mean pH",
              "soft sensor at a known station": "Known station, soft sensor"}
    rows = []
    for _, g in f2.iterrows():
        rows.append([labels.get(g.model, g.model), f"{g.MAE_pH:.3f}", f"{g.R2:.2f}".replace("-", "$-$")])
    write("unmonitored", tabular("@{}lcc@{}", ["Approach (2017 test)", "MAE (pH)", "$R^2$"], rows))

    f5 = pd.read_csv(TAB / "F5_robustness.csv")
    g = f5[f5.task == "B_h1"]
    rows = [[f"{100 * r.missing_frac:.0f}\\,\\%", f"{1e3 * r['plain model']:.2f}", f"{1e3 * r['gap-trained model']:.2f}",
             f"{1e3 * r['persistence (last observed)']:.2f}"] for _, r in g.iterrows()]
    write("robustness", tabular("@{}cccc@{}", ["Missing", "Plain", "Gap-trained", "Persistence"], rows))

    o = pd.read_csv(TAB / "G_oxygen.csv")
    oe = pd.read_csv(TAB / "G_oxygen_external.csv")
    oi = pd.read_csv(TAB / "G_oxygen_intervals.csv")

    def sk(df, t):
        return float(df[(df.task == t) & (df.model == "LightGBM (lags)")].skill_pct.iloc[0])

    def p(df, t):
        v = float(df[(df.task == t) & (df.model == "LightGBM (lags)")].DM_p.iloc[0])
        return "$^{*}$" if v < 0.05 else ""

    def ci(period, method):
        g = oi[(oi.period == period) & (oi.method == method)]
        return [f"{g[g.task == t].coverage.iloc[0]:.2f} ({g[g.task == t].worst_station_coverage.iloc[0]:.2f})"
                for t in TASKS]

    rows = [["LightGBM skill, 2017 test"] + [pct(sk(o, t)) + p(o, t) for t in TASKS],
            ["LightGBM skill, 2018--2026"] + [pct(sk(oe, t)) + p(oe, t) for t in TASKS],
            ["MAE 2018--26 (mg/L)"] + [f"{13.2 * float(oe[(oe.task == t) & (oe.model == 'LightGBM (lags)')].MAE.iloc[0]):.2f}"
                                       for t in TASKS],
            ["Split cov.\\ (worst st.)"] + ci("2018-2026", "Split"),
            ["ACI-LW cov.\\ (worst st.)"] + ci("2018-2026", "ACI-LW")]
    write("oxygen", tabular("@{}lcccc@{}", ["Dissolved oxygen", "1 day", "3 days", "7 days", "Soft"], rows,
                            {3: "\\midrule"}))


# ------------------------------------------------------------------ figures

def external_figure():
    y = pd.read_csv(TAB / "E_gwn_vs_lgbm_by_year.csv")
    f6 = pd.read_csv(TAB / "F6_more_history_by_year.csv")
    cy = pd.read_csv(TAB / "E_conformal_by_year.csv")
    f1 = pd.read_csv(TAB / "F1_gwn_external_conformal.csv")
    # drawn at the printed size (IEEE text width, 7.16 in), so the text prints at 7-8 pt
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.3))
    series = [("LightGBM, trained 2016–17", lambda t: y[(y.task == t) & (y.model == "LightGBM (lags)")]
               .set_index("year").skill_pct, "#C9A227", "--"),
              ("LightGBM, trained 2010–17", lambda t: f6[f6.task == t].set_index("year")["skill 2010-2017"],
               "#C9A227", "-"),
              ("GWN basin, trained 2016–17", lambda t: y[(y.task == t) & (y.model == "GraphWaveNet-basin-fixed")]
               .set_index("year").skill_pct, "#1F3A5F", "--"),
              ("GWN basin, trained 2010–17", lambda t: y[(y.task == t) & (y.model == "GraphWaveNet-basin-fixed 2010-2017")]
               .set_index("year").skill_pct, "#1F3A5F", "-")]
    for k, (task, title) in enumerate([("B_h1", "(a) 1 day ahead"), ("B_h7", "(b) 7 days ahead")]):
        for lab, fn, col, ls in series:
            s = fn(task)
            ax[k].plot(s.index, s.values, ls=ls, marker="o", ms=2.2, lw=1.0, color=col, label=lab)
        ax[k].axhline(0, color="#555", lw=0.5)
        ax[k].set_title(title, fontsize=8, loc="left")
        ax[k].set_ylabel("skill vs persistence (%)", fontsize=7.5)
    h, lab = ax[0].get_legend_handles_labels()
    for name, df, col in [("Split, LightGBM", cy, "#C9A227"), ("ACI-LW, LightGBM", cy, "#7F7F7F"),
                          ("ACI-LW, GWN", f1, "#1F3A5F")]:
        meth = name.split(",")[0]
        g = df[(df.task == "B_h1") & (df.method == meth) & (df.year != "all")]
        ax[2].plot(g.year.astype(int), g.coverage, marker="o", ms=2.2, lw=1.0, color=col, label=name,
                   ls="--" if meth == "Split" else "-")
    ax[2].axhline(0.9, color="#555", lw=0.5, ls=":")
    ax[2].set_title("(c) 90 % interval coverage, 1 day", fontsize=8, loc="left")
    ax[2].legend(fontsize=6.8, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.40), handlelength=2.2,
                 borderaxespad=0.2)
    for a in ax:
        a.tick_params(labelsize=7, length=2.5)
        a.set_xticks(range(2018, 2027, 2))
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=6.8, frameon=False, handlelength=2.2,
               columnspacing=1.2, borderaxespad=0.1)
    fig.tight_layout(rect=(0, 0.08, 1, 1), pad=0.3)
    fig.savefig(OUT_F / "external_years.png", dpi=400)
    plt.close(fig)


def main():
    for d in (OUT_T, OUT_F):
        d.mkdir(parents=True, exist_ok=True)
    audit_table()
    main_table()
    pairwise_table()
    conformal_table()
    warning_table()
    discharge_table()
    epa_table()
    external_table()
    extra_tables()
    external_figure()
    for f in ["graph_stations.png", "D_rolling_coverage.png", "D_warning_pr.png"]:
        shutil.copy(FIG / f, OUT_F / f)
    zpath = ROOT / "report" / "phase2" / "phase2_overleaf.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(PAPER.rglob("*")):
            if p.is_file() and p.suffix in {".tex", ".bib", ".png"}:
                z.write(p, p.relative_to(PAPER).as_posix())
    print("tables:", sorted(x.name for x in OUT_T.iterdir()))
    print("zip:", zpath)


if __name__ == "__main__":
    main()
