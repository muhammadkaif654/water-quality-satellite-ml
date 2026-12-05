/* =====================================================================
   08 External Validation 2018-2026: models trained once (2016-17 or 2010-17), tested unchanged on nine
   unseen years of converted USGS data. Sources: E_gwn_vs_lgbm*.csv, F6_more_history*.csv, F1, G_oxygen*.csv
   ===================================================================== */
(function () {
  const RI = window.RI, { $, $$ } = RI;
  let el, task = "B_h1", cYear, cGap, cCov;
  const YRS = ["2018", "2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026"];
  const TN = { B_h1: "1 day", B_h3: "3 days", B_h7: "7 days", C_soft: "soft sensor" };

  function init(root) {
    el = root;
    const n = (RI.one("ext", r => r.task === "B_h1" && r.model === "Persistence") || {}).n;
    el.innerHTML = `<div class="page">
      <div class="ph"><div><div class="k">08 · External Validation 2018–2026</div><h2>Nine years the models never saw</h2>
        <p>We downloaded approximately ${n ? Math.round(n / 1000) : 116},000 station-days of USGS data from 2018–2026, converted them to the benchmark's scale and evaluated the models without retraining. A random train/test split lets a model peek at neighboring days; testing on later years asks the only question that matters in operation: does it still work next year?</p></div>
        <div class="right"><div id="eTask"></div></div></div>
      <div class="grid g3">
        <div class="card span2 hl"><h3>Headline results <span class="tag o tagx" id="eTag"></span></h3>
          <div class="cs">Skill = error reduction against the reference on all 2018–2026 station-days. Diebold–Mariano p-value compares Graph WaveNet with LightGBM trained on the same years.</div>
          <table class="t" id="eTable"></table></div>
        <div class="card"><h3>Why testing on future years matters</h3>
          <div class="step mt"><div class="n">RANDOM SPLIT</div><h4>Neighboring days leak</h4><p>Test days sit between training days, so a model can interpolate. The published setup scores R² ≈ ${(() => { const r = RI.one("audit", x => x.protocol === "A2" && x.model === "Ensemble"); return r ? r.R2_mean.toFixed(2) : "0.88"; })()} this way.</p></div>
          <div class="step mt"><div class="n">ONE TIME SPLIT</div><h4>A single season</h4><p>The 2017 test covers nine months of one year: a fair test, but a narrow one.</p></div>
          <div class="step mt" style="border-color:rgba(34,211,238,.35)"><div class="n">NINE FUTURE YEARS</div><h4>Real deployment</h4><p>Train once, then forecast 2018–2026 as an agency would: drought years, floods and sensor changes included.</p></div></div>
      </div>
      <div class="card mt" id="eYearCard"><h3>Year-by-year skill <span class="tag g tagx" id="eYearTag"></span></h3>
        <div class="cs">Skill over persistence (soft sensor: over the station mean) in each unseen year. Graph WaveNet stays ahead every year; more training history (2010–17) lifts both models.</div>
        <div class="chart lg" id="eYear"></div></div>
      <div class="grid g2 mt">
        <div class="card" id="eGapCard"><h3>2017 test vs 2018–2026</h3><div class="cs">Skill on the original test period and on the nine later years, by horizon. Small gaps mean the result generalizes.</div><div class="chart" id="eGap"></div></div>
        <div class="card" id="eCovCard"><h3>Interval coverage every year</h3><div class="cs">90 % intervals of Graph WaveNet (basin graph) in each year: ACI-LW vs static split conformal.</div><div class="chart" id="eCov"></div></div>
      </div>
      <div class="card mt"><h3>A second variable: dissolved oxygen</h3>
        <div class="cs">The full protocol repeated with daily mean dissolved oxygen as the target (LightGBM). Coverage of 90 % intervals; worst station in brackets.</div>
        <div style="overflow-x:auto"><table class="t" id="eDo"></table></div></div>
      <div class="src">Sources: <code>results/phase2/tables/E_gwn_vs_lgbm.csv</code>, <code>E_gwn_vs_lgbm_by_year.csv</code>, <code>F6_more_history*.csv</code>, <code>F1_gwn_external_conformal.csv</code>, <code>G_oxygen_intervals.csv</code>.</div>
    </div>${RI.footerHTML()}`;
    RI.seg($("#eTask", el), Object.entries(TN), task, t => { task = t; draw(); });
    cYear = RI.charts.make($("#eYear")); cGap = RI.charts.make($("#eGap")); cCov = RI.charts.make($("#eCov"));
    [["#eYearCard", cYear], ["#eGapCard", cGap], ["#eCovCard", cCov]].forEach(([id, c]) => RI.makeExpandable($(id), () => [c]));
    drawGap(); doTable(); draw();
  }

  function draw() {
    $("#eTag").textContent = TN[task]; $("#eYearTag").textContent = TN[task];
    const ext = m => RI.one("ext", r => r.task === task && r.model === m), hist = m => RI.one("history", r => r.task === task && r.model === m);
    const g1 = ext("GraphWaveNet-basin-fixed"), l1 = ext("LightGBM (lags)"), g2 = ext("GraphWaveNet-basin-fixed 2010-2017"), l2 = hist("LightGBM 2010-2017"), h2 = hist("Graph WaveNet 2010-2017");
    const p = v => v == null ? "–" : v < .001 ? "< 0.001" : v.toFixed(3);
    const gb = (g, l) => g && l ? (g.skill_pct > l.skill_pct ? "Graph WaveNet" : "LightGBM") : "";
    $("#eTable").innerHTML = `<thead><tr><th>Training data</th><th class="n">Graph WaveNet</th><th class="n">LightGBM</th><th class="n">GWN error</th><th class="n">DM p</th><th>Better</th></tr></thead><tbody>
      <tr class="hl"><td>${TN[task]}, trained 2016–17</td><td class="n" style="color:var(--cyan)">${g1 ? RI.pct(g1.skill_pct) : "–"}</td><td class="n">${l1 ? RI.pct(l1.skill_pct) : "–"}</td>
        <td class="n">${g1 ? (g1.MAE * RI.PH).toFixed(4) + " pH" : "–"}</td><td class="n">${p(g1 && g1.DM_vs_LightGBM_p)}</td><td>${gb(g1, l1)}</td></tr>
      <tr class="hl"><td>${TN[task]}, trained 2010–17</td><td class="n" style="color:var(--cyan)">${g2 ? RI.pct(g2.skill_pct) : "–"}</td><td class="n">${l2 ? RI.pct(l2.skill_pct) : "–"}</td>
        <td class="n">${g2 ? (g2.MAE * RI.PH).toFixed(4) + " pH" : "–"}</td><td class="n">${p(h2 && h2.DM_p_vs_LightGBM_2010_2017)}</td><td>${gb(g2, l2)}</td></tr></tbody>`;
    if (!cYear) return;
    const by = (m) => YRS.map(y => { const r = RI.one("extYear", x => x.task === task && x.model === m && String(x.year) === y); return r ? +r.skill_pct.toFixed(2) : null; });
    const lgh = YRS.map(y => { const r = RI.one("historyYear", x => x.task === task && String(x.year) === y); return r ? +r["skill 2010-2017"].toFixed(2) : null; });
    const s = (name, data, color, w = 2.2, dash) => ({ name, type: "line", data, symbolSize: 7, lineStyle: { width: w, color, type: dash ? "dashed" : "solid" }, itemStyle: { color } });
    cYear.setOption({
      grid: { left: 50, right: 20, top: 40, bottom: 30 }, legend: { top: 0 },
      tooltip: { trigger: "axis", valueFormatter: v => v == null ? "–" : RI.pct(v) },
      xAxis: { type: "category", data: YRS, boundaryGap: false },
      yAxis: { type: "value", axisLabel: { formatter: v => v + "%" }, name: "skill", nameLocation: "middle", nameGap: 38 },
      series: [s("Graph WaveNet basin · trained 2010–17", by("GraphWaveNet-basin-fixed 2010-2017"), "#2dd4bf", 3),
        s("Graph WaveNet basin · trained 2016–17", by("GraphWaveNet-basin-fixed"), "#22d3ee", 2.4),
        s("LightGBM · trained 2010–17", lgh, "#c4b5fd", 1.8, true), s("LightGBM · trained 2016–17", by("LightGBM (lags)"), "#a78bfa", 1.8),
        { name: task === "C_soft" ? "Station mean (reference)" : "Persistence (reference)", type: "line", data: YRS.map(() => 0), symbol: "none", lineStyle: { color: "#94a3b8", type: "dashed", width: 1.2 }, itemStyle: { color: "#94a3b8" } }],
    }, true);
    drawCov();
  }

  function drawGap() {
    if (!cGap) return;
    const T = ["B_h1", "B_h3", "B_h7", "C_soft"];
    const val = (tbl, t, m) => { const r = RI.one(tbl, x => x.task === t && x.model === m); return r ? +r.skill_pct.toFixed(2) : null; };
    cGap.setOption({
      grid: { left: 46, right: 12, top: 40, bottom: 26 }, legend: { top: 0, textStyle: { fontSize: 10.5 } },
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, valueFormatter: v => v == null ? "–" : RI.pct(v) },
      xAxis: { type: "category", data: T.map(t => TN[t]) },
      yAxis: { type: "value", axisLabel: { formatter: v => v + "%" } },
      series: [
        { name: "GWN · 2017 test", type: "bar", barMaxWidth: 18, itemStyle: { color: "rgba(34,211,238,.45)", borderRadius: [4, 4, 0, 0] }, data: T.map(t => val("main", t, "GraphWaveNet-basin-fixed")) },
        { name: "GWN · 2018–26", type: "bar", barMaxWidth: 18, itemStyle: { color: "#22d3ee", borderRadius: [4, 4, 0, 0] }, data: T.map(t => val("ext", t, "GraphWaveNet-basin-fixed")) },
        { name: "LightGBM · 2017 test", type: "bar", barMaxWidth: 18, itemStyle: { color: "rgba(167,139,250,.45)", borderRadius: [4, 4, 0, 0] }, data: T.map(t => val("main", t, "LightGBM (lags)")) },
        { name: "LightGBM · 2018–26", type: "bar", barMaxWidth: 18, itemStyle: { color: "#a78bfa", borderRadius: [4, 4, 0, 0] }, data: T.map(t => val("ext", t, "LightGBM (lags)")) },
      ],
    });
  }
  function drawCov() {
    if (!cCov) return;
    const c = m => YRS.map(y => { const r = RI.one("gwnExtConf", x => x.task === task && x.method === m && String(x.year) === y); return r ? +(r.coverage * 100).toFixed(2) : null; });
    cCov.setOption({
      grid: { left: 46, right: 12, top: 40, bottom: 26 }, legend: { top: 0 },
      tooltip: { trigger: "axis", valueFormatter: v => v == null ? "–" : v.toFixed(1) + "%" },
      xAxis: { type: "category", data: YRS },
      yAxis: { type: "value", min: v => Math.min(80, Math.floor(v.min - 1)), max: 95, axisLabel: { formatter: v => v + "%" } },
      series: [{ name: "ACI-LW", type: "bar", barMaxWidth: 14, itemStyle: { color: "#22d3ee", borderRadius: [3, 3, 0, 0] }, data: c("ACI-LW") },
        { name: "Split conformal", type: "bar", barMaxWidth: 14, itemStyle: { color: "#f87171", borderRadius: [3, 3, 0, 0] }, data: c("Split"),
          markLine: { symbol: "none", silent: true, lineStyle: { color: "#e6eef6", type: "dashed" }, label: { formatter: "90 %", color: "#c4d3e2" }, data: [{ yAxis: 90 }] } }],
    }, true);
  }
  function doTable() {
    const cell = r => r ? `${(r.coverage * 100).toFixed(1)}% <span style="color:var(--faint)">(${(r.worst_station_coverage * 100).toFixed(1)}%)</span>` : "–";
    const f = (t, per, m) => RI.one("oxygenIv", r => r.task === t && r.period === per && r.method === m);
    $("#eDo").innerHTML = `<thead><tr><th>Task</th><th class="n">ACI-LW · 2017</th><th class="n">Split · 2017</th><th class="n">ACI-LW · 2018–26</th><th class="n">Split · 2018–26</th></tr></thead><tbody>` +
      ["B_h1", "B_h3", "B_h7", "C_soft"].map(t => `<tr><td>${TN[t]}</td><td class="n">${cell(f(t, "2017 test", "ACI-LW"))}</td><td class="n">${cell(f(t, "2017 test", "Split"))}</td>
        <td class="n" style="color:var(--cyan)">${cell(f(t, "2018-2026", "ACI-LW"))}</td><td class="n">${cell(f(t, "2018-2026", "Split"))}</td></tr>`).join("") + "</tbody>";
  }

  RI.views.external = { title: "External Validation", crumb: "2018–2026 · ≈116,000 station-days · no retraining", scene: false, init };
})();
