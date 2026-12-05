/* =====================================================================
   03 AI Forecasting Center: observed vs forecast pH over the 2017 test period, uncertainty bands,
   multi-horizon trajectory and the persistence baseline.
   ===================================================================== */
(function () {
  const RI = window.RI, { $, $$, S, state, MODELS } = RI;
  const LIST = ["gwn", "gwnA", "lgbm", "chronos", "chen", "persist"];
  const on = new Set(["gwn", "lgbm", "persist"]);
  let el, chart, base, picker, band = "gwnA", zoom = [0, 100];

  function init(root) {
    el = root;
    el.innerHTML = `<div class="page">
      <div class="ph"><div><div class="k">03 · AI Forecasting Center</div><h2>pH forecasts with honest uncertainty</h2>
        <p>Pick a station, a horizon and the models to compare. Every line is a real model output on the 2017 test period, when none of these days were used for training, so each forecast can be checked against what was later observed.</p></div></div>
      <div class="card"><div class="controls">
        <div style="flex:1 1 280px"><div class="lbl">Monitoring station</div><div id="fPick"></div></div>
        <div><div class="lbl">Forecast horizon</div><div id="fH"></div></div>
        <div><div class="lbl">Uncertainty band (90 %, ACI-LW)</div><div id="fBand"></div></div>
        <div><div class="lbl">Date range</div><div id="fRange"></div></div>
      </div>
      <div class="lbl" style="margin-top:14px">Models</div><div style="display:flex;gap:8px;flex-wrap:wrap" id="fModels"></div></div>
      <div class="grid g4 mt" id="fKpis"></div>
      <div class="card mt" id="fCard"><h3>Observed and forecast pH <span class="tag o tagx" id="fTag"></span></h3>
        <div class="cs" id="fCs"></div><div class="chart xl" id="fChart"></div>
        <div class="note">Dots: observed daily maximum pH (USGS). Lines: the forecast for each day, made the selected number of days earlier. Shaded: 90 % adaptive conformal interval. Green dashed lines: the station's normal range (middle 95 % of its 2016–17 values). Diamonds: the forecast trajectory made on the selected day (1, 3 and 7 days ahead, main model).</div></div>
      <div class="grid g3 mt">
        <div class="card span2" id="fBaseCard"><h3>Against the baseline: Tomorrow = Today (Persistence)</h3>
          <div class="cs">Mean absolute error over all 37 stations on the 2017 test period, in pH units. Lower is better; the label is the skill over persistence.</div>
          <div class="chart" id="fBase"></div></div>
        <div class="card"><h3>How the main model works</h3>
          <div class="explain mt"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="9"/><path d="M12 8h.01M11 12h1v5h1"/></svg>
            <div>Graph WaveNet uses temporal patterns and relationships between stations in the same river basin to improve pH forecasting.</div></div>
          <div class="cs mt" style="margin-bottom:6px">It reads the last 14–30 days of all ten sensor columns at every station, mixes information along the basin graph with diffusion convolutions, and predicts the <i>change</i> in pH from today, so it starts from persistence and learns corrections.</div>
          <div id="fWhy"></div></div>
      </div></div>${RI.footerHTML()}`;

    picker = RI.stationPicker($("#fPick", el), { onPick: s => RI.set({ station: s }, ["station"]), filter: s => !state.basin || S[s].basinKey === state.basin });
    RI.seg($("#fH", el), [[1, "1 day"], [3, "3 days"], [7, "7 days"]], state.h, h => RI.set({ h: +h, mode: "forecast" }, ["h", "mode"]));
    RI.seg($("#fBand", el), [["gwnA", "Graph WaveNet"], ["lgbm", "LightGBM"], ["none", "Off"]], band, b => { band = b; draw(); });
    RI.seg($("#fRange", el), [["all", "Full period"], ["90", "90 days"], ["30", "30 days"]], "all", r => setRange(r));
    $("#fModels").innerHTML = LIST.map(m => `<span class="toggle ${on.has(m) ? "on" : ""}" data-m="${m}" style="--c:${MODELS[m].color}"><i></i>${MODELS[m].name}</span>`).join("");
    $$("#fModels .toggle", el).forEach(t => t.onclick = () => { const m = t.dataset.m; on.has(m) ? on.delete(m) : on.add(m); t.classList.toggle("on", on.has(m)); draw(); });
    chart = RI.charts.make($("#fChart"));
    base = RI.charts.make($("#fBase"));
    RI.makeExpandable($("#fCard"), () => [chart]); RI.makeExpandable($("#fBaseCard"), () => [base]);
    if (chart) chart.on("datazoom", () => { const o = chart.getOption().dataZoom[0]; zoom = [o.start, o.end]; kpis(); });
    if (state.mode === "soft") RI.set({ mode: "forecast" }, ["mode"]);
    draw(); drawBase();
  }

  function setRange(r) {
    if (r === "all") zoom = [0, 100];
    else { const n = +r, c = (RI.target() - RI.T0) / (RI.NT - 1) * 100, w = n / RI.NT * 100; zoom = [Math.max(0, c - w / 2), Math.min(100, c + w / 2)]; }
    chart && chart.dispatchAction({ type: "dataZoom", start: zoom[0], end: zoom[1] });
    kpis();
  }

  const days = () => Array.from({ length: RI.NT }, (_, i) => RI.T0 + i);
  function draw() {
    if (!chart) return;
    picker.sync();
    $$("#fH button", el).forEach(b => b.classList.toggle("on", +b.dataset.v === state.h));
    const s = state.station, st = S[s], k = "h" + state.h, ds = days(), X = ds.map(d => RI.dateOf(d));
    $("#fTag").textContent = `${state.h}-day ahead`;
    $("#fCs").innerHTML = `<b style="color:var(--text)">${RI.esc(st.name)}</b> · USGS ${st.site} · <span style="color:${RI.basinColor(st.basinKey)}">${st.basinKey} basin</span> · 26 Mar 2017 – 1 Jan 2018`;
    const series = [];
    if (band !== "none") {
      const lo = ds.map(d => { const r = RI.interval(band, d, s, k); return r ? r.lo : null; });
      const w = ds.map((d, i) => { const r = RI.interval(band, d, s, k); return r ? +(r.hi - r.lo).toFixed(3) : null; });
      series.push({ name: "lo", type: "line", data: lo, stack: "band", symbol: "none", lineStyle: { opacity: 0 }, tooltip: { show: false }, silent: true },
        { name: `90 % interval (${MODELS[band].short})`, type: "line", data: w, stack: "band", symbol: "none", lineStyle: { opacity: 0 }, areaStyle: { color: "rgba(34,211,238,.16)" }, silent: true });
    }
    series.push({ name: "Observed pH", type: "line", data: ds.map(d => RI.obsPH(d, s)), symbol: "circle", symbolSize: 4, showSymbol: true,
      lineStyle: { width: 1, color: "rgba(230,238,246,.35)" }, itemStyle: { color: "#e6eef6" }, z: 5, connectNulls: false,
      markLine: { symbol: "none", silent: true, lineStyle: { color: "rgba(52,211,153,.55)", type: "dashed" },
        label: { color: "#34d399", fontSize: 10, formatter: p => p.value.toFixed(2) }, data: [{ yAxis: st.bandLo }, { yAxis: st.bandHi }] } });
    LIST.filter(m => on.has(m)).forEach(m => series.push({ name: MODELS[m].name, type: "line", data: ds.map(d => RI.pred(m, d, s, k)), symbol: "none",
      lineStyle: { width: m === "gwn" ? 2.4 : 1.5, color: MODELS[m].color, type: m === "persist" ? "dashed" : "solid" }, itemStyle: { color: MODELS[m].color }, z: m === "gwn" ? 4 : 3 }));
    // trajectory from the selected day (main model)
    const o = state.origin, traj = [[RI.dateOf(o), RI.obsPH(o, s)]];
    [1, 3, 7].forEach(h => { const p = RI.pred("gwn", o + h, s, "h" + h); if (p != null) traj.push([RI.dateOf(o + h), p]); });
    series.push({ name: `Trajectory from ${RI.fmtDate(o)}`, type: "line", data: traj.filter(t => t[0]), xAxisIndex: 0, symbol: "diamond", symbolSize: 11,
      lineStyle: { color: "#fbbf24", width: 2, type: "dotted" }, itemStyle: { color: "#fbbf24", borderColor: "#050b16", borderWidth: 1.5 }, z: 8,
      markLine: { symbol: "none", silent: true, lineStyle: { color: "rgba(251,191,36,.45)" }, label: { formatter: "forecast made", color: "#fbbf24", fontSize: 10 }, data: [{ xAxis: RI.dateOf(o) }] } });
    const vals = series.filter(x => x.name !== "lo" && !x.stack).flatMap(x => x.data.map(v => Array.isArray(v) ? v[1] : v)).filter(v => v != null);
    const lo = Math.min(...vals, st.bandLo), hi = Math.max(...vals, st.bandHi);
    chart.setOption({
      grid: { left: 54, right: 24, top: 44, bottom: 78 },
      legend: { top: 0, data: series.filter(x => x.name !== "lo").map(x => x.name) },
      tooltip: { trigger: "axis", formatter: ps => {
        const d = ps[0].axisValue, row = ps.filter(p => p.seriesName !== "lo" && p.value != null && !Array.isArray(p.value));
        const dd = RI.dayOf(d), r = band !== "none" ? RI.interval(band, dd, s, k) : null;
        return `<b>${new Date(d + "T12:00:00").toLocaleDateString("en-GB", { weekday: "short", day: "numeric", month: "short", year: "numeric" })}</b><br>` +
          row.filter(p => !p.seriesName.startsWith("90 %")).map(p => RI.charts.tipRow(p.color, p.seriesName, (+p.value).toFixed(2))).join("") +
          (r ? RI.charts.tipRow("rgba(34,211,238,.6)", "90 % interval", `${r.lo.toFixed(2)} – ${r.hi.toFixed(2)}`) : "");
      } },
      xAxis: { type: "category", data: X, boundaryGap: false, axisLabel: { formatter: v => new Date(v + "T12:00:00").toLocaleDateString("en-GB", { day: "numeric", month: "short" }) } },
      yAxis: { type: "value", name: "pH (daily max)", min: Math.floor((lo - .1) * 10) / 10, max: Math.ceil((hi + .1) * 10) / 10, nameLocation: "middle", nameGap: 38 },
      dataZoom: [{ type: "slider", start: zoom[0], end: zoom[1], height: 22, bottom: 14 }, { type: "inside", start: zoom[0], end: zoom[1] }],
      series,
    }, true);
    kpis(); why();
  }

  function kpis() {
    const s = state.station, k = "h" + state.h, ds = days(), n = ds.length;
    const a = Math.floor(zoom[0] / 100 * (n - 1)), b = Math.ceil(zoom[1] / 100 * (n - 1)), sub = ds.slice(a, b + 1);
    const mae = m => { let t = 0, c = 0; sub.forEach(d => { const p = RI.pred(m, d, s, k), y = RI.obsPH(d, s); if (p != null && y != null) { t += Math.abs(p - y); c++; } }); return c ? t / c : null; };
    const mg = mae("gwn"), mp = mae("persist"), ml = mae("lgbm");
    let cov = null; if (band !== "none") { let c = 0, t = 0; sub.forEach(d => { const r = RI.interval(band, d, s, k), y = RI.obsPH(d, s); if (r && y != null) { t++; if (y >= r.lo && y <= r.hi) c++; } }); cov = t ? c / t : null; }
    const box = (l, v, d, c = "") => `<div class="card kpi"><div class="l">${l}</div><div class="v num" style="${c}">${v}</div><div class="d">${d}</div></div>`;
    $("#fKpis").innerHTML =
      box("GWN basin error", mg == null ? "–" : mg.toFixed(3) + "<small>pH</small>", `mean absolute error, this station, ${sub.length} days shown`, "color:var(--cyan)") +
      box("Persistence error", mp == null ? "–" : mp.toFixed(3) + "<small>pH</small>", "tomorrow = today baseline, same days") +
      box("Skill over persistence", mg != null && mp ? RI.pct((1 - mg / mp) * 100) : "–", `LightGBM: ${ml != null && mp ? RI.pct((1 - ml / mp) * 100) : "–"} · positive = better than persistence`) +
      box("Interval coverage", cov == null ? "–" : (cov * 100).toFixed(1) + "<small>%</small>", band === "none" ? "turn on a band to measure it" : `share of observed days inside the 90 % ${MODELS[band].short} band`);
  }

  function drawBase() {
    if (!base) return;
    const H = [["B_h1", "1 day"], ["B_h3", "3 days"], ["B_h7", "7 days"]];
    const ms = [["Persistence", "Persistence (tomorrow = today)", "#94a3b8"], ["Chen ensemble", "Base-paper ensemble", "#f9a8d4"], ["LightGBM (lags)", "LightGBM", "#a78bfa"], ["GraphWaveNet-basin-fixed", "Graph WaveNet · basin graph", "#22d3ee"]];
    base.setOption({
      grid: { left: 50, right: 16, top: 40, bottom: 30 }, legend: { top: 0 },
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, valueFormatter: v => v.toFixed(4) + " pH" },
      xAxis: { type: "category", data: H.map(h => h[1]) },
      yAxis: { type: "value", name: "MAE (pH)", nameLocation: "middle", nameGap: 38 },
      series: ms.map(([m, name, c]) => ({ name, type: "bar", barMaxWidth: 28, itemStyle: { color: c, borderRadius: [4, 4, 0, 0] },
        data: H.map(([t]) => { const r = RI.one("main", x => x.task === t && x.model === m); return r ? +(r.MAE * RI.PH).toFixed(4) : null; }),
        label: { show: true, position: "top", fontSize: 10, color: "#8ea3b8", formatter: p => { const r = RI.one("main", x => x.task === H[p.dataIndex][0] && x.model === m); return r && m !== "Persistence" ? RI.pct(r.skill_pct, 0) : ""; } } })),
    });
  }
  function why() {
    const k = "B_h" + state.h, g = RI.one("main", r => r.task === k && r.model === "GraphWaveNet-basin-fixed"), p = RI.one("main", r => r.task === k && r.model === "Persistence");
    $("#fWhy").innerHTML = g && p ? `<div class="facts">
      <div class="fact"><div class="k">${state.h}-day MAE · GWN</div><div class="v" style="color:var(--cyan)">${(g.MAE * RI.PH).toFixed(3)}<small>pH</small></div></div>
      <div class="fact"><div class="k">Persistence</div><div class="v">${(p.MAE * RI.PH).toFixed(3)}<small>pH</small></div></div>
      <div class="fact w2"><div class="k">Skill · Diebold–Mariano test</div><div class="v">${RI.pct(g.skill_pct)}<small>p ${g.DM_p < .001 ? "< 0.001" : "= " + g.DM_p.toFixed(3)} · all 37 stations</small></div></div></div>` : "";
  }

  RI.views.forecast = {
    title: "Forecasting", crumb: "AI forecasting center · 2017 test period", scene: false, init,
    show() { if (state.mode === "soft") RI.set({ mode: "forecast" }, ["mode"]); draw(); },
    onChange: why => { if (why.some(w => ["station", "h", "mode", "origin", "basin"].includes(w))) draw(); },
  };
})();
