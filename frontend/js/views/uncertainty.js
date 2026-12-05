/* =====================================================================
   05 Uncertainty & Confidence Center: ACI-LW vs split conformal, by station, by year, live interval demo.
   Sources: D_conformal_gwn.csv, D_conformal_by_station.csv, E_conformal_by_year.csv, F1_gwn_external_conformal.csv
   ===================================================================== */
(function () {
  const RI = window.RI, { $, $$, S, state, MODELS } = RI;
  let el, task = "B_h1", ivm = "gwnA", cDemo, cMeth, cYear, cSt, picker;
  const METH = ["Split", "LW", "Rolling-LW", "ACI-LW"];
  const MC = { "Split": "#f87171", "LW": "#fbbf24", "Rolling-LW": "#a78bfa", "ACI-LW": "#22d3ee", "QR": "#64748b", "Mondrian": "#f9a8d4", "CQR": "#93c5fd" };
  const k = () => ({ B_h1: "h1", B_h3: "h3", B_h7: "h7", C_soft: "h0" })[task];

  function init(root) {
    el = root;
    const extAll = t => RI.one("gwnExtConf", r => r.task === t && r.method === "ACI-LW" && r.year === "all");
    const splitW = RI.rows("extConfYear", r => r.method === "Split" && r.year === "all").map(r => r.worst_station_coverage);
    const aci = extAll("B_h1");
    el.innerHTML = `<div class="page">
      <div class="ph"><div><div class="k">05 · Uncertainty & Confidence Center</div><h2>A range you can trust, not just a number</h2>
        <p>Instead of providing only a predicted pH value, the system estimates a range in which the actual pH is expected to fall. ACI-LW adapts these ranges to changing conditions and maintains approximately 90% coverage across stations and years.</p></div>
        <div class="right"><div id="uTask"></div></div></div>
      <div class="grid g4">
        <div class="card kpi hl"><div class="l">ACI-LW coverage · 2018–2026</div><div class="v num" style="color:var(--cyan)">${aci ? (aci.coverage * 100).toFixed(1) : "–"}<small>%</small></div><div class="d">target 90 %, Graph WaveNet basin, 1 day ahead, 116k station-days</div></div>
        <div class="card kpi"><div class="l">Worst station · ACI-LW</div><div class="v num" style="color:var(--ok)">${aci ? (aci.worst_station_coverage * 100).toFixed(1) : "–"}<small>%</small></div><div class="d">lowest of 37 stations over nine years</div></div>
        <div class="card kpi"><div class="l">Worst station · split conformal</div><div class="v num" style="color:var(--crit)">${Math.round(Math.min(...splitW) * 100)}–${Math.round(Math.max(...splitW) * 100)}<small>%</small></div><div class="d">static intervals on 2018–2026 (LightGBM, the four tasks)</div></div>
        <div class="card kpi"><div class="l">Average width · ACI-LW</div><div class="v num">±${aci ? (aci.width * RI.PH / 2).toFixed(2) : "–"}<small>pH</small></div><div class="d">half-width of the 1-day interval: the price of validity</div></div>
      </div>
      <div class="card mt" id="uDemoCard"><h3>Prediction intervals at one station <span class="tag o tagx" id="uDemoTag"></span></h3>
        <div class="controls" style="margin:10px 0 4px"><div style="flex:1 1 260px"><div class="lbl">Station</div><div id="uPick"></div></div>
          <div><div class="lbl">Model</div><div id="uModel"></div></div><div id="uCov" style="display:flex;gap:10px"></div></div>
        <div class="chart lg" id="uDemo"></div>
        <div class="note">Cyan band: ACI-LW 90 % interval. Red outline: split conformal 90 % interval. Dots: observed pH, green when inside the ACI-LW interval, red when outside. 2017 test period.</div></div>
      <div class="grid g2 mt">
        <div class="card" id="uMethCard"><h3>Coverage by method · 2017 test</h3><div class="cs">Bars: overall coverage. Diamonds: worst station. Dashed line: the 90 % target. Every method is valid on average; only the adaptive ones stay valid at every station.</div><div class="chart" id="uMeth"></div></div>
        <div class="card" id="uYearCard"><h3>Year-by-year coverage · 2018–2026</h3><div class="cs">Coverage of the 90 % interval in each unseen year, no retraining. ACI-LW stays on target while split conformal drifts below it.</div><div class="chart" id="uYear"></div></div>
      </div>
      <div class="grid g3 mt">
        <div class="card span2" id="uStCard"><h3>Coverage at every station · 2017 test</h3><div class="cs">Each dot is one station (LightGBM). Split conformal leaves several stations far below 90 %; ACI-LW pulls all of them close to the target.</div><div class="chart" id="uSt"></div></div>
        <div class="card"><h3>How ACI-LW works</h3>
          <div class="step mt"><div class="n">01 · LOCALLY WEIGHTED</div><h4>Scale by difficulty</h4><p>A second model predicts how hard each day is (σ). Errors are measured in units of σ, so calm days get narrow ranges and stormy days wide ones.</p></div>
          <div class="step mt"><div class="n">02 · ROLLING</div><h4>Recalibrate on recent days</h4><p>The error quantile is recomputed every day from a window of the last 60 days, so the ranges follow seasons and drift.</p></div>
          <div class="step mt"><div class="n">03 · ADAPTIVE (ACI)</div><h4>Correct each station</h4><p>Each station's level α moves after every miss or hit (γ = 0.005), steering its long-run coverage back to 90 %.</p></div>
        </div>
      </div>
      <div class="src">Sources: <code>results/phase2/tables/D_conformal_gwn.csv</code>, <code>D_conformal_by_station.csv</code>, <code>E_conformal_by_year.csv</code>, <code>F1_gwn_external_conformal.csv</code>; intervals from <code>results/phase2/predictions/D_intervals*.csv.gz</code>.</div>
    </div>${RI.footerHTML()}`;
    RI.seg($("#uTask", el), [["B_h1", "1 day"], ["B_h3", "3 days"], ["B_h7", "7 days"], ["C_soft", "Soft sensor"]], task, t => { task = t; drawAll(); });
    RI.seg($("#uModel", el), [["gwnA", "Graph WaveNet"], ["lgbm", "LightGBM"]], ivm, m => { ivm = m; drawDemo(); });
    picker = RI.stationPicker($("#uPick", el), { onPick: s => RI.set({ station: s }, ["station"]), filter: s => !state.basin || S[s].basinKey === state.basin });
    cDemo = RI.charts.make($("#uDemo")); cMeth = RI.charts.make($("#uMeth")); cYear = RI.charts.make($("#uYear")); cSt = RI.charts.make($("#uSt"));
    [["#uDemoCard", cDemo], ["#uMethCard", cMeth], ["#uYearCard", cYear], ["#uStCard", cSt]].forEach(([id, c]) => RI.makeExpandable($(id), () => [c]));
    drawAll();
  }
  const drawAll = () => { drawDemo(); drawMeth(); drawYear(); drawSt(); };

  function drawDemo() {
    if (!cDemo) return;
    picker.sync();
    const s = state.station, kk = k(), ds = Array.from({ length: RI.NT }, (_, i) => RI.T0 + i), X = ds.map(RI.dateOf);
    const iv = ds.map(d => RI.interval(ivm, d, s, kk)), y = ds.map(d => RI.obsPH(d, s)), p = ds.map(d => RI.pred(ivm, d, s, kk));
    let ina = 0, ins = 0, n = 0;
    ds.forEach((d, i) => { if (iv[i] && y[i] != null) { n++; if (y[i] >= iv[i].lo && y[i] <= iv[i].hi) ina++; if (y[i] >= iv[i].slo && y[i] <= iv[i].shi) ins++; } });
    $("#uDemoTag").textContent = `${MODELS[ivm].name} · ${{ B_h1: "1 day", B_h3: "3 days", B_h7: "7 days", C_soft: "soft sensor" }[task]}`;
    $("#uCov").innerHTML = `<div class="fact"><div class="k">ACI-LW coverage</div><div class="v" style="color:var(--cyan)">${n ? (ina / n * 100).toFixed(1) : "–"}<small>% of ${n} days</small></div></div>
      <div class="fact"><div class="k">Split coverage</div><div class="v" style="color:${n && ins / n < .85 ? "var(--crit)" : "var(--text)"}">${n ? (ins / n * 100).toFixed(1) : "–"}<small>%</small></div></div>`;
    const vals = iv.filter(Boolean).flatMap(r => [r.lo, r.hi, r.slo, r.shi]).concat(y.filter(v => v != null));
    cDemo.setOption({
      grid: { left: 54, right: 20, top: 36, bottom: 70 }, legend: { top: 0, data: ["ACI-LW 90 %", "Split 90 %", "Forecast", "Observed (inside)", "Observed (outside)"] },
      tooltip: { trigger: "axis", formatter: ps => { const i = ps[0].dataIndex, r = iv[i];
        return `<b>${RI.fmtDate(ds[i], { weekday: "short" })}</b><br>` + RI.charts.tipRow("#e6eef6", "Observed", RI.fmt(y[i])) + RI.charts.tipRow(MODELS[ivm].color, "Forecast", RI.fmt(p[i])) +
          (r ? RI.charts.tipRow("#22d3ee", "ACI-LW", `${r.lo.toFixed(2)} – ${r.hi.toFixed(2)}`) + RI.charts.tipRow("#f87171", "Split", `${r.slo.toFixed(2)} – ${r.shi.toFixed(2)}`) : ""); } },
      xAxis: { type: "category", data: X, boundaryGap: false, axisLabel: { formatter: v => new Date(v + "T12:00:00").toLocaleDateString("en-GB", { day: "numeric", month: "short" }) } },
      yAxis: { type: "value", name: "pH", min: Math.floor((Math.min(...vals) - .05) * 10) / 10, max: Math.ceil((Math.max(...vals) + .05) * 10) / 10, nameLocation: "middle", nameGap: 38 },
      dataZoom: [{ type: "slider", height: 20, bottom: 12 }, { type: "inside" }],
      series: [
        { name: "aci-lo", type: "line", data: iv.map(r => r ? r.lo : null), stack: "a", symbol: "none", lineStyle: { opacity: 0 }, silent: true, tooltip: { show: false } },
        { name: "ACI-LW 90 %", type: "line", data: iv.map(r => r ? +(r.hi - r.lo).toFixed(3) : null), stack: "a", symbol: "none", lineStyle: { opacity: 0 }, areaStyle: { color: "rgba(34,211,238,.2)" }, itemStyle: { color: "#22d3ee" }, silent: true },
        { name: "Split 90 %", type: "line", data: iv.map(r => r ? r.shi : null), symbol: "none", lineStyle: { color: "rgba(248,113,113,.75)", width: 1, type: "dashed" }, itemStyle: { color: "#f87171" } },
        { name: "split-lo", type: "line", data: iv.map(r => r ? r.slo : null), symbol: "none", lineStyle: { color: "rgba(248,113,113,.75)", width: 1, type: "dashed" }, tooltip: { show: false } },
        { name: "Forecast", type: "line", data: p, symbol: "none", lineStyle: { color: MODELS[ivm].color, width: 1.6 }, itemStyle: { color: MODELS[ivm].color } },
        { name: "Observed (inside)", type: "scatter", symbolSize: 5, itemStyle: { color: "#34d399" }, data: y.map((v, i) => v != null && iv[i] && v >= iv[i].lo && v <= iv[i].hi ? v : null) },
        { name: "Observed (outside)", type: "scatter", symbolSize: 7, itemStyle: { color: "#f87171" }, data: y.map((v, i) => v != null && iv[i] && (v < iv[i].lo || v > iv[i].hi) ? v : null) },
      ],
    }, true);
  }

  function drawMeth() {
    if (!cMeth) return;
    const models = ["Graph WaveNet", "LightGBM"];
    const series = [];
    models.forEach((m, j) => {
      const rows = METH.map(me => RI.one("conformal", r => r.task === task && r.model === m && r.method === me));
      series.push({ name: `${m} · overall`, type: "bar", barMaxWidth: 26, data: rows.map((r, i) => ({ value: r ? +(r.coverage * 100).toFixed(1) : null, itemStyle: { color: MC[METH[i]], opacity: j ? .55 : .95, borderRadius: [4, 4, 0, 0] } })) });
      series.push({ name: `${m} · worst station`, type: "scatter", symbol: "diamond", symbolSize: 13, itemStyle: { color: "#e6eef6", borderColor: MC[METH[0]], opacity: j ? .6 : 1 },
        data: rows.map(r => r ? +(r.worst_station_coverage * 100).toFixed(1) : null) });
    });
    cMeth.setOption({
      grid: { left: 46, right: 16, top: 40, bottom: 28 }, legend: { top: 0, data: series.map(s => s.name), textStyle: { fontSize: 10.5 } },
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, valueFormatter: v => v == null ? "–" : v.toFixed(1) + "%" },
      xAxis: { type: "category", data: METH },
      yAxis: { type: "value", min: 30, max: 100, axisLabel: { formatter: v => v + "%" } },
      series: [...series, { type: "line", data: [], markLine: { symbol: "none", silent: true, lineStyle: { color: "#e6eef6", type: "dashed" }, label: { formatter: "target 90 %", color: "#c4d3e2", position: "insideEndTop" }, data: [{ yAxis: 90 }] } }],
    }, true);
  }

  function drawYear() {
    if (!cYear) return;
    const yrs = ["2018", "2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026"];
    const line = (tbl, method, name, color, dash) => ({ name, type: "line", symbolSize: 6, lineStyle: { color, width: 2.2, type: dash ? "dashed" : "solid" }, itemStyle: { color },
      data: yrs.map(y => { const r = RI.one(tbl, x => x.task === task && x.method === method && String(x.year) === y); return r ? +(r.coverage * 100).toFixed(2) : null; }) });
    cYear.setOption({
      grid: { left: 46, right: 16, top: 40, bottom: 28 }, legend: { top: 0, textStyle: { fontSize: 10.5 } },
      tooltip: { trigger: "axis", valueFormatter: v => v == null ? "–" : v.toFixed(1) + "%" },
      xAxis: { type: "category", data: yrs, boundaryGap: false },
      yAxis: { type: "value", min: v => Math.min(85, Math.floor(v.min - 1)), max: v => Math.max(95, Math.ceil(v.max + 1)), axisLabel: { formatter: v => v + "%" } },
      series: [line("gwnExtConf", "ACI-LW", "GWN basin · ACI-LW", "#22d3ee"), line("gwnExtConf", "Split", "GWN basin · Split", "#f87171"),
        line("extConfYear", "ACI-LW", "LightGBM · ACI-LW", "#a78bfa", true), line("extConfYear", "Split", "LightGBM · Split", "#fb923c", true),
        { type: "line", data: [], markArea: { silent: true, itemStyle: { color: "rgba(52,211,153,.06)" }, data: [[{ yAxis: 89 }, { yAxis: 91 }]] },
          markLine: { symbol: "none", silent: true, lineStyle: { color: "#e6eef6", type: "dashed" }, label: { formatter: "90 %", color: "#c4d3e2" }, data: [{ yAxis: 90 }] } }],
    }, true);
  }

  function drawSt() {
    if (!cSt) return;
    const get = m => RI.rows("byStation", r => r.task === task && r.method === m);
    const split = get("Split"), aci = get("ACI-LW");
    const order = split.slice().sort((a, b) => a.coverage - b.coverage).map(r => r.station);
    const cov = (list, s) => { const r = list.find(x => x.station === s); return r ? +(r.coverage * 100).toFixed(1) : null; };
    cSt.setOption({
      grid: { left: 46, right: 16, top: 36, bottom: 60 }, legend: { top: 0 },
      tooltip: { trigger: "axis", formatter: ps => `<b>${RI.esc(S[order[ps[0].dataIndex]].name)}</b><br>` + ps.map(p => RI.charts.tipRow(p.color, p.seriesName, p.value == null ? "–" : p.value + "%")).join("") },
      xAxis: { type: "category", data: order.map(s => S[s].site), axisLabel: { rotate: 60, fontSize: 9 } },
      yAxis: { type: "value", min: 30, max: 100, axisLabel: { formatter: v => v + "%" } },
      series: [
        { name: "Split conformal", type: "scatter", symbolSize: 9, itemStyle: { color: "#f87171" }, data: order.map(s => cov(split, s)) },
        { name: "ACI-LW", type: "scatter", symbolSize: 9, itemStyle: { color: "#22d3ee" }, data: order.map(s => cov(aci, s)),
          markLine: { symbol: "none", silent: true, lineStyle: { color: "#e6eef6", type: "dashed" }, label: { formatter: "90 %", color: "#c4d3e2" }, data: [{ yAxis: 90 }] } },
      ],
    }, true);
    cSt.off("click"); cSt.on("click", p => { RI.set({ station: order[p.dataIndex] }, ["station"]); drawDemo(); $("#uDemoCard").scrollIntoView({ behavior: "smooth" }); });
  }

  RI.views.uncertainty = { title: "Uncertainty", crumb: "Adaptive conformal prediction (ACI-LW) · 90 % target", scene: false, init,
    show() { drawDemo(); }, onChange: why => { if (why.includes("station") || why.includes("basin")) drawDemo(); } };
})();
