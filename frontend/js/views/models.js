/* =====================================================================
   04 Model Comparison Laboratory: all models on identical test cases (results/phase2/tables/main_results.csv),
   graph-variant comparison on 2017 and 2018-2026 (E_gwn_vs_lgbm.csv).
   ===================================================================== */
(function () {
  const RI = window.RI, { $, $$, state } = RI;
  const NAMES = {
    "Persistence": ["Persistence (tomorrow = today)", "Baseline"], "Station mean": ["Station mean", "Baseline"],
    "Chen ensemble": ["Chen SVR–GPR–RF ensemble", "Base paper"], "Ridge (lags)": ["Ridge regression (lags)", "Classical ML"],
    "LightGBM (day t)": ["LightGBM (same day)", "Classical ML"], "LightGBM (lags)": ["LightGBM (lags)", "Classical ML"],
    "LightGBM (lags + network)": ["LightGBM + group pH", "Classical ML"], "LSTM": ["LSTM", "Deep sequence"], "TCN": ["Temporal Conv. Network (TCN)", "Deep sequence"],
    "Chronos (chronos-bolt-base)": ["Chronos-Bolt base (zero-shot)", "Foundation"], "Chronos (chronos-bolt-small)": ["Chronos-Bolt small (zero-shot)", "Foundation"],
    "GraphWaveNet": ["GWN · file groups + learned", "Graph WaveNet"], "GraphWaveNet-adaptive-only": ["GWN · adaptive graph only", "Graph WaveNet"],
    "GraphWaveNet-basin": ["GWN · basin + learned", "Graph WaveNet"], "GraphWaveNet-basin-fixed": ["GWN · basin graph (fixed)", "Graph WaveNet"],
    "GraphWaveNet-flow": ["GWN · flow + learned", "Graph WaveNet"], "GraphWaveNet-flow-fixed": ["GWN · flow graph (fixed)", "Graph WaveNet"],
    "GraphWaveNet-no-graph": ["GWN · no graph", "Graph WaveNet"],
  };
  const FAM = { "Baseline": "#94a3b8", "Base paper": "#f9a8d4", "Classical ML": "#a78bfa", "Deep sequence": "#fbbf24", "Foundation": "#93c5fd", "Graph WaveNet": "#22d3ee" };
  const MAIN = "GraphWaveNet-basin-fixed";
  let el, task = "B_h1", cBar, cSc, cHz, cGr, sortKey = "MAE", sortDir = 1;

  function init(root) {
    el = root;
    const nModels = new Set(RI.rows("main").map(r => r.model)).size - 1;
    el.innerHTML = `<div class="page">
      <div class="ph"><div><div class="k">04 · Model Comparison Laboratory</div><h2>${nModels} models, one honest test</h2>
        <p>Every model was trained on the same days, tuned on the same 60-day validation window and scored on the same test cases (26 Mar 2017 – 1 Jan 2018, all 37 stations). Skill is the error reduction against the reference: persistence for forecasts, the station's training mean for the soft sensor. Diebold–Mariano tests check that differences are not luck.</p></div>
        <div class="right"><div id="mTask"></div></div></div>
      <div class="grid g3">
        <div class="card span2" id="mBarCard"><h3>Skill over the reference <span class="tag o tagx" id="mTag"></span></h3>
          <div class="cs">Bars: % lower mean absolute error than the reference. ★ = significantly different from the reference (DM test, p < 0.05). Colour = model family.</div>
          <div class="chart lg" id="mBar"></div></div>
        <div class="card" id="mScCard"><h3>Error vs explained variance</h3><div class="cs">Each dot is a model. Lower-right is better: small error (pH units), high R².</div>
          <div class="chart lg" id="mSc"></div></div>
      </div>
      <div class="grid g2 mt">
        <div class="card" id="mHzCard"><h3>Skill by forecast horizon</h3><div class="cs">How each model family holds up from 1 to 7 days ahead (2017 test).</div><div class="chart" id="mHz"></div></div>
        <div class="card hl" id="mGrCard"><h3>Which graph? Graph WaveNet variants</h3>
          <div class="cs">Skill over persistence on the 2017 test and on nine unseen years (2018–2026). The fixed physical basin graph generalizes most reliably; flow direction adds nothing measurable; a learned graph fits 2017 well but is less stable later.</div>
          <div class="chart" id="mGr"></div></div>
      </div>
      <div class="card mt"><h3>Full results table <span class="tag g tagx">click a column to sort</span></h3>
        <div class="cs">Errors in pH units (dataset MAE × ${RI.PH}). 95 % confidence interval from a circular block bootstrap. Deep models are the mean of 3 seeds.</div>
        <div style="overflow-x:auto"><table class="t" id="mTable"></table></div>
        <div class="src">Source: <code>results/phase2/tables/main_results.csv</code>, <code>E_gwn_vs_lgbm.csv</code></div></div>
    </div>${RI.footerHTML()}`;
    RI.seg($("#mTask", el), [["B_h1", "1 day"], ["B_h3", "3 days"], ["B_h7", "7 days"], ["C_soft", "Soft sensor"]], task, t => { task = t; draw(); });
    cBar = RI.charts.make($("#mBar")); cSc = RI.charts.make($("#mSc")); cHz = RI.charts.make($("#mHz")); cGr = RI.charts.make($("#mGr"));
    [["#mBarCard", cBar], ["#mScCard", cSc], ["#mHzCard", cHz], ["#mGrCard", cGr]].forEach(([id, c]) => RI.makeExpandable($(id), () => [c]));
    draw(); drawHz();
  }

  const nm = m => (NAMES[m] || [m])[0], fam = m => (NAMES[m] || [m, "Other"])[1];
  function draw() {
    const rows = RI.rows("main", r => r.task === task && r.skill_pct !== 0).sort((a, b) => a.skill_pct - b.skill_pct);
    $("#mTag").textContent = { B_h1: "1 day ahead · vs persistence", B_h3: "3 days ahead · vs persistence", B_h7: "7 days ahead · vs persistence", C_soft: "soft sensor · vs station mean" }[task];
    if (cBar) cBar.setOption({
      grid: { left: 8, right: 60, top: 6, bottom: 24, containLabel: true },
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, formatter: ps => { const r = rows[ps[0].dataIndex];
        return `<b>${nm(r.model)}</b><br>${fam(r.model)}<br>` + RI.charts.tipRow(FAM[fam(r.model)], "Skill", RI.pct(r.skill_pct)) +
          RI.charts.tipRow("#8ea3b8", "MAE", (r.MAE * RI.PH).toFixed(4) + " pH") + RI.charts.tipRow("#8ea3b8", "R²", r.R2.toFixed(3)) +
          RI.charts.tipRow("#8ea3b8", "DM p-value", r.DM_p == null ? "–" : r.DM_p < .001 ? "< 0.001" : r.DM_p.toFixed(3)); } },
      xAxis: { type: "value", axisLabel: { formatter: v => v + "%" } },
      yAxis: { type: "category", data: rows.map(r => nm(r.model)), axisLabel: { fontSize: 11, color: "#c4d3e2", formatter: (v, i) => rows[i] && rows[i].model === MAIN ? `{b|${v}}` : v, rich: { b: { color: "#22d3ee", fontWeight: 700 } } } },
      series: [{ type: "bar", barMaxWidth: 16, data: rows.map(r => ({ value: +r.skill_pct.toFixed(2), itemStyle: { color: FAM[fam(r.model)], opacity: r.model === MAIN ? 1 : .72, borderRadius: r.skill_pct >= 0 ? [0, 4, 4, 0] : [4, 0, 0, 4],
          shadowBlur: r.model === MAIN ? 14 : 0, shadowColor: "rgba(34,211,238,.6)" } })),
        label: { show: true, position: "right", fontSize: 10.5, color: "#c4d3e2", formatter: p => { const r = rows[p.dataIndex]; return RI.pct(r.skill_pct) + (r.DM_p != null && r.DM_p < .05 ? " ★" : ""); } },
        markLine: { symbol: "none", silent: true, lineStyle: { color: "rgba(148,197,233,.4)" }, label: { show: false }, data: [{ xAxis: 0 }] } }],
    }, true);
    if (cSc) cSc.setOption({
      grid: { left: 54, right: 18, top: 18, bottom: 44 },
      tooltip: { formatter: p => `<b>${p.data.name}</b><br>MAE ${p.data.value[0].toFixed(4)} pH<br>R² ${p.data.value[1].toFixed(3)}` },
      xAxis: { type: "value", name: "MAE (pH)", nameLocation: "middle", nameGap: 28, scale: true, inverse: true },
      yAxis: { type: "value", name: "R²", nameLocation: "middle", nameGap: 38, scale: true },
      series: Object.keys(FAM).map(f => ({ name: f, type: "scatter", data: RI.rows("main", r => r.task === task && fam(r.model) === f).map(r => ({ name: nm(r.model), value: [r.MAE * RI.PH, r.R2],
        symbolSize: r.model === MAIN ? 18 : 11, itemStyle: { color: FAM[f], borderColor: r.model === MAIN ? "#fff" : "transparent", borderWidth: 2, shadowBlur: r.model === MAIN ? 12 : 0, shadowColor: FAM[f] } })) })),
      legend: { show: false },
    }, true);
    table(); drawGraphs();
  }

  function table() {
    const rows = RI.rows("main", r => r.task === task).map(r => ({ ...r, name: nm(r.model), family: fam(r.model) }));
    rows.sort((a, b) => { const x = a[sortKey], y = b[sortKey]; return (x == null) - (y == null) || (typeof x === "string" ? x.localeCompare(y) : x - y) * sortDir; });
    const cols = [["name", "Model"], ["family", "Family"], ["MAE", "MAE (pH)", 1], ["MAE_CI_low", "95 % CI", 1], ["RMSE", "RMSE (pH)", 1], ["R2", "R²", 1], ["skill_pct", "Skill", 1], ["DM_p", "DM p", 1]];
    $("#mTable").innerHTML = `<thead><tr>${cols.map(([k, l, n]) => `<th class="sort ${n ? "n" : ""}" data-k="${k}">${l}${sortKey === k ? (sortDir > 0 ? " ▲" : " ▼") : ""}</th>`).join("")}</tr></thead><tbody>` +
      rows.map(r => `<tr class="${r.model === MAIN ? "hl" : ""}"><td>${r.name}</td><td><span class="tag g" style="color:${FAM[r.family]}">${r.family}</span></td>
        <td class="n">${(r.MAE * RI.PH).toFixed(4)}</td><td class="n">${(r.MAE_CI_low * RI.PH).toFixed(3)}–${(r.MAE_CI_high * RI.PH).toFixed(3)}</td>
        <td class="n">${(r.RMSE * RI.PH).toFixed(4)}</td><td class="n">${r.R2.toFixed(3)}</td><td class="n" style="color:${r.skill_pct > 0 ? "var(--ok)" : r.skill_pct < 0 ? "var(--crit)" : "var(--muted)"}">${r.skill_pct === 0 ? "ref." : RI.pct(r.skill_pct)}</td>
        <td class="n">${r.DM_p == null ? "–" : r.DM_p < .001 ? "< 0.001" : r.DM_p.toFixed(3)}</td></tr>`).join("") + "</tbody>";
    $$("#mTable th", el).forEach(th => th.onclick = () => { const k = th.dataset.k; sortDir = sortKey === k ? -sortDir : 1; sortKey = k; table(); });
  }

  function drawHz() {
    if (!cHz) return;
    const ms = ["Persistence", "Chen ensemble", "Ridge (lags)", "LightGBM (lags)", "LSTM", "TCN", "Chronos (chronos-bolt-small)", MAIN];
    cHz.setOption({
      grid: { left: 50, right: 150, top: 16, bottom: 30 },
      tooltip: { trigger: "axis", valueFormatter: v => v == null ? "–" : RI.pct(v) },
      legend: { orient: "vertical", right: 0, top: "middle" },
      xAxis: { type: "category", data: ["1 day", "3 days", "7 days"], boundaryGap: false },
      yAxis: { type: "value", axisLabel: { formatter: v => v + "%" }, name: "skill vs persistence", nameLocation: "middle", nameGap: 38 },
      series: ms.map(m => ({ name: nm(m), type: "line", symbolSize: m === MAIN ? 9 : 6, lineStyle: { width: m === MAIN ? 3 : 1.6, color: FAM[fam(m)], type: m === "Persistence" ? "dashed" : "solid" },
        itemStyle: { color: FAM[fam(m)] }, data: ["B_h1", "B_h3", "B_h7"].map(t => { const r = RI.one("main", x => x.task === t && x.model === m); return r ? +r.skill_pct.toFixed(2) : null; }) })),
    });
  }

  function drawGraphs() {
    if (!cGr) return;
    const V = ["GraphWaveNet-no-graph", "GraphWaveNet-adaptive-only", "GraphWaveNet", "GraphWaveNet-basin", MAIN, "GraphWaveNet-flow", "GraphWaveNet-flow-fixed"];
    const t = () => task === "C_soft" ? "C_soft" : task;
    const s17 = V.map(m => { const r = RI.one("main", x => x.task === t() && x.model === m); return r ? +r.skill_pct.toFixed(2) : null; });
    const sEx = V.map(m => { const r = RI.one("ext", x => x.task === t() && x.model === m); return r ? +r.skill_pct.toFixed(2) : null; });
    cGr.setOption({
      grid: { left: 8, right: 16, top: 36, bottom: 8, containLabel: true }, legend: { top: 0 },
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, valueFormatter: v => v == null ? "not run on 2018–2026" : RI.pct(v) },
      xAxis: { type: "category", data: V.map(m => nm(m).replace("GWN · ", "").replace(" (fixed)", "")), axisLabel: { interval: 0, rotate: 25, fontSize: 10.5 } },
      yAxis: { type: "value", axisLabel: { formatter: v => v + "%" } },
      series: [
        { name: "2017 test", type: "bar", data: s17.map((v, i) => ({ value: v, itemStyle: { color: V[i] === MAIN ? "#22d3ee" : "rgba(34,211,238,.4)", borderRadius: [4, 4, 0, 0] } })), barMaxWidth: 22 },
        { name: "2018–2026 (no retraining)", type: "bar", data: sEx.map((v, i) => ({ value: v, itemStyle: { color: V[i] === MAIN ? "#2dd4bf" : "rgba(45,212,191,.35)", borderRadius: [4, 4, 0, 0], borderColor: V[i] === MAIN ? "#fff" : "transparent" } })), barMaxWidth: 22 },
      ],
    }, true);
  }

  RI.views.models = { title: "Model Laboratory", crumb: "16 models · identical test cases · Diebold–Mariano tests", scene: false, init };
})();
