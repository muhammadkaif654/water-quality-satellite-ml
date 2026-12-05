/* =====================================================================
   09 Research & Methodology: "Why honest forecasting matters", a six-stage scroll story, plus the method.
   Sources: A_leakage_audit.csv, verify_columns.csv, main_results.csv, D_*, E_*, F6.
   ===================================================================== */
(function () {
  const RI = window.RI, { $, $$ } = RI;
  let el, charts = [];
  const NORM = { cond: "specific_conductance", pH: "pH", DO: "dissolved_oxygen", temp: "temperature" };

  function fileLabel(l) {                       // "cond_max" -> "specific_conductance max"; "pH (median)" -> "pH median"
    const m = l.match(/^(cond|pH|DO|temp)[_ (]+(max|min|mean|median)\)?$/);
    return m ? `${NORM[m[1]]} ${m[2]}` : l;
  }

  function init(root) {
    el = root;
    const A = (p, m) => RI.one("audit", r => r.protocol === p && r.model === m);
    const a1 = A("A1", "Ensemble"), a2 = A("A2", "Ensemble"), a6 = A("A6", "Ensemble"), per = A("A6", "Persistence");
    const worse = a6 && per ? (a6.MAE_mean / per.MAE_mean - 1) * 100 : null;
    const cols = RI.rows("columns"), wrong = cols.filter(c => fileLabel(c.file_label) !== c.usgs_match);
    const g1 = RI.one("main", r => r.task === "B_h1" && r.model === "GraphWaveNet-basin-fixed");
    const aci = RI.one("gwnExtConf", r => r.task === "B_h1" && r.method === "ACI-LW" && r.year === "all");
    const w = RI.one("warning", r => r.task === "B_h1" && r.rule === "Graph WaveNet probability");
    const e1 = RI.one("ext", r => r.task === "B_h1" && r.model === "GraphWaveNet-basin-fixed"), e2 = RI.one("ext", r => r.task === "B_h1" && r.model === "GraphWaveNet-basin-fixed 2010-2017");
    const l1 = RI.one("ext", r => r.task === "B_h1" && r.model === "LightGBM (lags)");

    el.innerHTML = `<div class="page">
      <div class="ph"><div><div class="k">09 · Research & Methodology</div><h2>WHY HONEST FORECASTING MATTERS</h2>
        <p>High reported accuracy can be misleading when information from the answer leaks into the inputs. This is the path from a published R² of 0.85 to forecasts that hold up for nine unseen years.</p></div></div>
      <div class="story">
        ${stage(1, "Published benchmark", "R² ≈ 0.85", "var(--text)",
          `Chen et al. (2026) combine SVR, Gaussian process regression and random forest and report a test R² of 0.85 on the UCI river-pH benchmark. Our reproduction gets ${a1 ? a1.R2_mean.toFixed(3) : "–"} with a time split and ${a2 ? a2.R2_mean.toFixed(3) : "–"} with the random split.`, "rA")}
        ${stage(2, "Leakage discovery", `${wrong.length} of ${cols.length}`, "var(--crit)",
          `columns are not what their labels say. Checked against the original USGS records, same-day pH columns sat among the inputs used to predict same-day pH. Station identifiers were also wrong: the rows follow USGS site numbers sorted as text, and 34 of the 37 identifiers in the file point to the wrong station.`, "rB")}
        ${stage(3, "Honest evaluation", worse != null ? `${worse.toFixed(1)}% worse` : "–", "var(--crit)",
          `Used as a real next-day forecaster, with only today's measurements as inputs, the published ensemble has a larger error than simply repeating today's pH (persistence). Its accuracy came from the task, not from the learning method.`, "rC")}
        ${stage(4, "Our solution", "1 · 3 · 7 days", "var(--cyan)",
          `Honest tasks: pH forecasts 1, 3 and 7 days ahead and a soft sensor with no pH input. The main model is Graph WaveNet on a physical river-basin graph built from verified USGS coordinates. It predicts the change from today, so it starts from persistence and learns corrections from neighbouring stations.`.replace("neighbouring", "neighboring"), "rD")}
        ${stage(5, "Reliable forecasting", aci ? `${(aci.coverage * 100).toFixed(1)}% coverage` : "–", "var(--ok)",
          `Adaptive locally weighted conformal intervals (ACI-LW) keep 90 % ranges valid at every station (worst ${aci ? (aci.worst_station_coverage * 100).toFixed(1) : "–"} %), and conformal probabilities warn of ${w ? Math.round(w.recall * 100) : "–"} % of abnormal-pH days one day ahead at ${w ? w.false_alarms_per_station_30d.toFixed(1) : "–"} false alarms per station per month.`, "rE")}
        ${stage(6, "External validation", e1 ? RI.pct(e1.skill_pct) : "–", "var(--cyan)",
          `On nine further years of USGS data (2018–2026), tested without retraining, Graph WaveNet beats persistence by ${e1 ? e1.skill_pct.toFixed(1) : "–"} % one day ahead (LightGBM: ${l1 ? l1.skill_pct.toFixed(1) : "–"} %), and by ${e2 ? e2.skill_pct.toFixed(1) : "–"} % when trained on 2010–2017. On the 2017 test it was ${g1 ? g1.skill_pct.toFixed(1) : "–"} %.`, "rF")}
      </div>

      <div class="ph mt2"><div><div class="k">Methodology</div><h2>How the study was run</h2></div></div>
      <div class="card"><h3>Data timeline</h3><div class="cs">Splits are by target day, so no test day is ever used for training or tuning.</div><div id="rTime"></div></div>
      <div class="grid g2 mt">
        <div class="card"><h3>Graph WaveNet with a river-basin graph</h3><div class="cs">Diffusion convolutions mix information along the fixed basin graph; dilated temporal convolutions read the last 14–30 days.</div><div id="rArch"></div></div>
        <div class="card"><h3>Column verification against USGS</h3><div class="cs">Each file column matched to the USGS daily statistic it correlates with best (median r across stations).</div>
          <div style="overflow-x:auto"><table class="t" id="rCols"></table></div></div>
      </div>
      <div class="grid g3 mt">
        <div class="card"><h3>Evaluation protocol</h3><div class="cs" style="line-height:1.7">• Same test cases for every model (37 stations, 282 days)<br>• Hyperparameters tuned on a 60-day validation window only<br>• Diebold–Mariano tests with Newey–West variance, Holm correction<br>• Circular block bootstrap confidence intervals<br>• Deep models: mean of 3 seeds</div></div>
        <div class="card"><h3>Uncertainty and warnings</h3><div class="cs" style="line-height:1.7">• Conformal methods: split, Mondrian, LW, CQR, rolling LW, ACI-LW<br>• ACI-LW: γ = 0.005, 60-day window, α = 0.1<br>• Abnormal day: outside the station's 2.5–97.5 % training band<br>• Alarm when the conformal probability ≥ 0.25</div></div>
        <div class="card"><h3>Limitations</h3><div class="cs" style="line-height:1.7">• All stations lie in one US state<br>• Daily data; flow direction may matter at finer time steps<br>• Abnormal pH 3–7 days ahead remains hard to predict<br>• Models were not retrained during 2018–2026<br>• This dashboard replays saved outputs; it is not a live feed</div></div>
      </div>
      <div class="src">Sources: <code>results/phase2/tables/A_leakage_audit.csv</code>, <code>verify_columns.csv</code>, <code>main_results.csv</code>, <code>D_warning.csv</code>, <code>E_gwn_vs_lgbm.csv</code>, <code>F1_gwn_external_conformal.csv</code>. Paper: Group 31, Phase 2 report.</div>
    </div>${RI.footerHTML()}`;

    // stage visuals
    const mk = id => { const c = RI.charts.make($("#" + id)); if (c) charts.push(c); return c; };
    const cA = mk("rA"), cC = mk("rC"), cE = mk("rE"), cF = mk("rF");
    const models = ["SVR", "GPR", "RF", "Ensemble"];
    cA && cA.setOption({ grid: { left: 40, right: 10, top: 34, bottom: 24 }, legend: { top: 0 }, tooltip: { trigger: "axis", valueFormatter: v => v.toFixed(3) },
      xAxis: { type: "category", data: models }, yAxis: { type: "value", min: .8, max: .9, name: "R²" },
      series: [["A1", "Time split (published inputs)", "#f9a8d4"], ["A2", "Random split (published inputs)", "#fb7185"]].map(([p, n, c]) => ({ name: n, type: "bar", barMaxWidth: 20, itemStyle: { color: c, borderRadius: [4, 4, 0, 0] },
        data: models.map(m => { const r = A(p, m); return r ? +r.R2_mean.toFixed(3) : null; }) })) });
    cC && cC.setOption({ grid: { left: 8, right: 60, top: 10, bottom: 20, containLabel: true }, tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, valueFormatter: v => v.toFixed(4) + " pH" },
      xAxis: { type: "value", name: "MAE (pH)", nameLocation: "middle", nameGap: 26 },
      yAxis: { type: "category", data: ["Published task (same-day pH)", "Persistence, next day", "Published ensemble, next day"] },
      series: [{ type: "bar", barMaxWidth: 20, data: [a1, per, a6].map((r, i) => ({ value: r ? +(r.MAE_mean * RI.PH).toFixed(4) : null, itemStyle: { color: ["#64748b", "#94a3b8", "#f87171"][i], borderRadius: [0, 4, 4, 0] } })),
        label: { show: true, position: "right", color: "#c4d3e2", fontSize: 11, formatter: p => p.value.toFixed(3) } }] });
    if (cE) { const rows = ["Split", "LW", "Rolling-LW", "ACI-LW"].map(m => RI.one("gwnExtConf", r => r.task === "B_h1" && r.method === m && r.year === "all"));
      cE.setOption({ grid: { left: 44, right: 10, top: 30, bottom: 24 }, legend: { top: 0 }, tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, valueFormatter: v => v == null ? "–" : v.toFixed(1) + "%" },
        xAxis: { type: "category", data: ["Split", "LW", "Rolling-LW", "ACI-LW"] }, yAxis: { type: "value", min: 40, max: 100, axisLabel: { formatter: v => v + "%" } },
        series: [{ name: "Overall", type: "bar", barMaxWidth: 20, itemStyle: { color: "#22d3ee", borderRadius: [4, 4, 0, 0] }, data: rows.map(r => r ? +(r.coverage * 100).toFixed(1) : null) },
          { name: "Worst station", type: "bar", barMaxWidth: 20, itemStyle: { color: "#f87171", borderRadius: [4, 4, 0, 0] }, data: rows.map(r => r && r.worst_station_coverage != null ? +(r.worst_station_coverage * 100).toFixed(1) : null),
            markLine: { symbol: "none", silent: true, lineStyle: { color: "#e6eef6", type: "dashed" }, label: { formatter: "90 %", color: "#c4d3e2" }, data: [{ yAxis: 90 }] } }] }); }
    if (cF) { const yrs = ["2018", "2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026"];
      const by = m => yrs.map(y => { const r = RI.one("extYear", x => x.task === "B_h1" && x.model === m && String(x.year) === y); return r ? +r.skill_pct.toFixed(1) : null; });
      cF.setOption({ grid: { left: 40, right: 10, top: 30, bottom: 24 }, legend: { top: 0 }, tooltip: { trigger: "axis", valueFormatter: v => v == null ? "–" : RI.pct(v) },
        xAxis: { type: "category", data: yrs, boundaryGap: false }, yAxis: { type: "value", axisLabel: { formatter: v => v + "%" } },
        series: [{ name: "Graph WaveNet basin", type: "line", data: by("GraphWaveNet-basin-fixed"), lineStyle: { color: "#22d3ee", width: 2.6 }, itemStyle: { color: "#22d3ee" }, areaStyle: { color: "rgba(34,211,238,.1)" } },
          { name: "LightGBM", type: "line", data: by("LightGBM (lags)"), lineStyle: { color: "#a78bfa", width: 1.8 }, itemStyle: { color: "#a78bfa" } }] }); }
    // stage 2: mislabelled columns
    $("#rB").innerHTML = `<table class="t"><thead><tr><th>Column</th><th>File label</th><th>Actually (USGS)</th><th class="n">r</th></tr></thead><tbody>` +
      wrong.map(c => `<tr><td>${c.column}</td><td style="color:var(--crit)">${c.file_label}</td><td style="color:var(--ok)">${c.usgs_match}</td><td class="n">${c.median_r.toFixed(3)}</td></tr>`).join("") + "</tbody></table>";
    $("#rB").style.height = "auto";
    // stage 4: architecture
    $("#rD").innerHTML = arch(true); $("#rD").style.height = "auto";
    $("#rArch").innerHTML = arch(false);
    $("#rCols").innerHTML = `<thead><tr><th>Column</th><th>File label</th><th>USGS match</th><th class="n">median r</th><th></th></tr></thead><tbody>` +
      cols.map(c => { const ok = fileLabel(c.file_label) === c.usgs_match; return `<tr><td>${c.column}</td><td>${c.file_label}</td><td>${c.usgs_match}</td><td class="n">${c.median_r.toFixed(3)}</td><td>${ok ? '<span class="tag ok">ok</span>' : '<span class="tag r">wrong</span>'}</td></tr>`; }).join("") + "</tbody>";
    timeline();

    const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { e.target.classList.add("in"); setTimeout(RI.charts.resizeAll, 50); } }), { root: el, threshold: .15 });
    $$(".stage", el).forEach(s => io.observe(s));
  }

  const stage = (n, title, big, color, text, vis) => `<div class="stage"><div class="no">${n}</div><div class="card">
    <div><div class="tag g">Stage ${n}</div><h3 style="margin-top:10px">${title}</h3><div class="big" style="color:${color}">${big}</div><p>${text}</p></div>
    <div class="chart sm" id="${vis}"></div></div></div>`;

  function arch(small) {
    const W = 560, H = small ? 220 : 250;
    const box = (x, y, w, h, t, s, c = "#22d3ee") => `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="10" fill="rgba(34,211,238,.06)" stroke="${c}" stroke-opacity=".55"/>
      <text x="${x + w / 2}" y="${y + h / 2 - (s ? 3 : -4)}" text-anchor="middle" fill="#e6eef6" font-size="12" font-weight="600" font-family="Space Grotesk">${t}</text>
      ${s ? `<text x="${x + w / 2}" y="${y + h / 2 + 13}" text-anchor="middle" fill="#8ea3b8" font-size="10">${s}</text>` : ""}`;
    const arrow = (x1, y1, x2, y2) => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#5f748a" stroke-width="1.5" marker-end="url(#ah)"/>`;
    const nodes = [[30, 40], [60, 18], [80, 52], [44, 74], [96, 28]].map(([x, y]) => `<circle cx="${x}" cy="${y + (small ? 70 : 85)}" r="6" fill="#22d3ee"/>`).join("");
    return `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto">
      <defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="#5f748a"/></marker></defs>
      <g stroke="#2dd4bf" stroke-opacity=".6"><line x1="30" y1="${40 + (small ? 70 : 85)}" x2="60" y2="${18 + (small ? 70 : 85)}"/><line x1="60" y1="${18 + (small ? 70 : 85)}" x2="80" y2="${52 + (small ? 70 : 85)}"/><line x1="30" y1="${40 + (small ? 70 : 85)}" x2="44" y2="${74 + (small ? 70 : 85)}"/><line x1="80" y1="${52 + (small ? 70 : 85)}" x2="96" y2="${28 + (small ? 70 : 85)}"/><line x1="44" y1="${74 + (small ? 70 : 85)}" x2="80" y2="${52 + (small ? 70 : 85)}"/></g>
      ${nodes}
      <text x="63" y="${small ? 180 : 200}" text-anchor="middle" fill="#8ea3b8" font-size="10">37 stations</text>
      <text x="63" y="${small ? 194 : 214}" text-anchor="middle" fill="#8ea3b8" font-size="10">× 14–30 days × 11 inputs</text>
      ${arrow(118, H / 2, 140, H / 2)}
      ${box(142, H / 2 - 64, 120, 54, "Temporal conv.", "dilated, gated")}
      ${box(142, H / 2 + 10, 120, 54, "Graph diffusion", "basin graph (fixed)", "#2dd4bf")}
      ${arrow(262, H / 2, 290, H / 2)}
      ${box(292, H / 2 - 30, 110, 60, "Skip + output", "predicts ΔpH")}
      ${arrow(402, H / 2, 428, H / 2)}
      ${box(430, H / 2 - 30, 112, 60, "pH(t + h)", "= pH(t) + ΔpH", "#34d399")}
      <text x="${W / 2 + 60}" y="${H - 8}" text-anchor="middle" fill="#5f748a" font-size="10">AdamW · masked L1 loss · 3 seeds · tuned on validation only</text></svg>`;
  }

  function timeline() {
    const seg = (l, w, c, t, s) => `<div style="flex:${w};min-width:0"><div style="height:34px;border-radius:8px;background:${c};display:flex;align-items:center;padding:0 10px;font-size:12px;font-weight:600;color:#03121c;white-space:nowrap;overflow:hidden">${t}</div>
      <div style="font-size:11px;color:var(--muted);margin-top:6px;line-height:1.4">${l}<br><span style="color:var(--faint)">${s}</span></div></div>`;
    $("#rTime").innerHTML = `<div style="display:flex;gap:6px;margin-top:6px">
      ${seg("2010-01-01 – 2016-01-27", 6, "rgba(148,197,233,.35)", "Extra history (USGS)", "≈ 79k training targets for the 2010–17 models")}
      ${seg("2016-01-28 – 2017-03-25", 1.4, "#a78bfa", "Train", "days 0–422; last 60 days = validation")}
      ${seg("2017-03-26 – 2018-01-01", .8, "#22d3ee", "Test", "282 days · 37 stations")}
      ${seg("2018-01-02 – 2026-11-24", 9, "#2dd4bf", "External validation (no retraining)", "≈ 116k station-days")}</div>`;
  }

  RI.views.research = { title: "Research & Methods", crumb: "Why honest forecasting matters · methodology", scene: false, init };
})();
