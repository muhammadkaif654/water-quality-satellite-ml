/* =====================================================================
   07 Soft Sensor: simulate a failed pH probe and estimate pH from the nine non-pH sensor columns.
   Estimates are the real soft-sensor outputs on the 2017 test period (task C_soft). The probe failure is a
   simulation: the model never receives pH in this task, failed or not.
   ===================================================================== */
(function () {
  const RI = window.RI, { $, $$, S, state, MODELS } = RI;
  let el, picker, failed = false, failDay = null, est = "lgbm", chart, cImp, cUn;

  function init(root) {
    el = root;
    const row = m => RI.one("main", r => r.task === "C_soft" && r.model === m);
    const lg = row("LightGBM (lags)"), mean = row("Station mean");
    el.innerHTML = `<div class="page">
      <div class="ph"><div><div class="k">07 · Soft Sensor</div><h2>When the pH probe fails</h2>
        <p>pH probes drift and break. The soft sensor estimates pH using the nine non-pH sensor columns (water temperature, dissolved oxygen and specific conductance, each as daily minimum, mean and maximum) without receiving any pH input. Simulate a probe failure at any station and compare the estimate with what the probe would have read.</p></div></div>
      <div class="grid g3">
        <div class="card span2">
          <div class="controls"><div style="flex:1 1 260px"><div class="lbl">Station</div><div id="sPick"></div></div>
            <div><div class="lbl">Estimator</div><div id="sEst"></div></div>
            <div><div class="lbl">Date</div><div style="min-width:220px"><input type="range" id="sDay" aria-label="Day"></div><div class="datebig"><span id="sDate"></span></div></div></div>
          <div style="display:flex;align-items:center;gap:14px;margin:18px 0 14px;flex-wrap:wrap">
            <button class="btn" id="sFail" style="border-color:rgba(248,113,113,.45)"></button>
            <span class="cs" style="margin:0" id="sFailTxt"></span></div>
          <div class="probe" id="sProbe"></div></div>
        <div class="card hl"><h3>Network-wide accuracy</h3><div class="cs">Soft sensor on all 37 stations, 2017 test period, no pH input.</div>
          <div class="facts">
            <div class="fact"><div class="k">LightGBM error</div><div class="v" style="color:var(--cyan)">${lg ? (lg.MAE * RI.PH).toFixed(3) : "–"}<small>pH MAE</small></div></div>
            <div class="fact"><div class="k">Station mean</div><div class="v">${mean ? (mean.MAE * RI.PH).toFixed(3) : "–"}<small>pH MAE</small></div></div>
            <div class="fact w2"><div class="k">Skill over the station's historical mean</div><div class="v">${lg ? RI.pct(lg.skill_pct) : "–"}<small>DM p ${lg && lg.DM_p < .001 ? "< 0.001" : lg ? lg.DM_p.toFixed(3) : ""}</small></div></div>
          </div>
          <div class="explain mt"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="9"/><path d="M12 8h.01M11 12h1v5h1"/></svg>
            <div>With 2010–2017 training data the LightGBM soft sensor reaches ${(() => { const r = RI.one("history", x => x.task === "C_soft" && x.model === "LightGBM 2010-2017"); return r ? RI.pct(r.skill_pct) : "–"; })()} skill on 2018–2026, better than Graph WaveNet for this task.</div></div></div>
      </div>
      <div class="card mt" id="sCard"><h3>Estimated vs observed pH <span class="tag o tagx" id="sTag"></span></h3>
        <div class="cs">The soft sensor never sees pH. Shaded red: the simulated outage. Cyan band: 90 % ACI-LW interval of the estimate.</div>
        <div class="chart lg" id="sChart"></div></div>
      <div class="grid g2 mt">
        <div class="card" id="sImpCard"><h3>Which sensors matter?</h3><div class="cs">Change in soft-sensor error when sensor groups are removed or used alone (LightGBM, 2017 test). Higher = that sensor carries more information about pH.</div><div class="chart" id="sImp"></div></div>
        <div class="card" id="sUnCard"><h3>Stations that never had a pH probe</h3><div class="cs">Leave-one-station-out test: estimating pH at a station the model has never seen. Own non-pH sensors beat copying a neighbor's pH.</div><div class="chart" id="sUn"></div></div>
      </div>
      <div class="src">Sources: soft-sensor predictions <code>results/phase2/predictions/C_soft_sensor.csv.gz</code>, <code>D_intervals*_C_soft.csv.gz</code>; <code>F4_sensor_importance.csv</code>, <code>F2_unmonitored_station.csv</code>, <code>main_results.csv</code>.</div>
    </div>${RI.footerHTML()}`;
    picker = RI.stationPicker($("#sPick", el), { onPick: s => RI.set({ station: s }, ["station"]), filter: s => !state.basin || S[s].basinKey === state.basin });
    RI.seg($("#sEst", el), [["lgbm", "LightGBM + ACI-LW"], ["gwn", "Graph WaveNet basin"]], est, m => { est = m; render(); });
    $("#sDay").oninput = e => RI.set({ origin: +e.target.value }, ["origin"]);
    $("#sFail").onclick = () => { failed = !failed; failDay = failed ? state.origin : null; render(); };
    chart = RI.charts.make($("#sChart")); cImp = RI.charts.make($("#sImp")); cUn = RI.charts.make($("#sUn"));
    [["#sCard", chart], ["#sImpCard", cImp], ["#sUnCard", cUn]].forEach(([id, c]) => RI.makeExpandable($(id), () => [c]));
    drawImp(); drawUn(); render();
  }

  function render() {
    if (!el) return;
    if (state.mode !== "soft") { state.mode = "soft"; RI.clampOrigin(); }
    picker.sync();
    const [lo, hi] = RI.originRange("soft"), day = $("#sDay");
    day.min = lo; day.max = hi; day.value = state.origin; day.style.setProperty("--p", ((state.origin - lo) / (hi - lo) * 100) + "%");
    const d = state.origin, s = state.station, st = S[s];
    $("#sDate").textContent = RI.fmtDate(d, { weekday: "short" });
    const off = failed && d >= failDay;
    $("#sFail").innerHTML = failed ? `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M20 6 9 17l-5-5"/></svg>Restore the probe`
      : `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#f87171" stroke-width="2"><path d="M18 6 6 18M6 6l12 12"/></svg>Simulate pH probe failure`;
    $("#sFailTxt").textContent = failed ? `Probe offline since ${RI.fmtDate(failDay)} (simulated). Move the date to follow the outage.` : "The probe is reporting. The soft sensor runs alongside it, without reading pH.";
    const obs = RI.obsPH(d, s), e = RI.pred(est, d, s, "h0"), iv = RI.interval(est === "lgbm" ? "lgbm" : "gwnA", d, s, "h0");
    const f = (x, k = 1) => x == null ? "n/a" : x.toFixed(k);
    const card = (cls, k, v, sub) => `<div class="pcard ${cls}"><div class="k"><i></i>${k}</div><div class="v">${v}</div><div class="s">${sub}</div></div>`;
    $("#sProbe").innerHTML =
      card(off ? "off" : "", "pH probe", off ? "OFFLINE" : `${f(obs, 2)}<small>pH</small>`, off ? "no reading (simulated failure)" : "daily maximum, USGS") +
      card("", "Water temperature", `${f(RI.sensor("temp", d, s))}<small>°C</small>`, "daily mean, USGS") +
      card("", "Dissolved oxygen", `${f(RI.sensor("do", d, s))}<small>mg/L</small>`, "daily mean, USGS") +
      card("", "Specific conductance", `${f(RI.sensor("cond", d, s), 0)}<small>µS/cm</small>`, "daily mean, USGS") +
      card("est", "Soft-sensor estimate", `${f(e, 2)}<small>pH</small>`, iv && est === "lgbm" ? `90 % range ${iv.lo.toFixed(2)}–${iv.hi.toFixed(2)}` : MODELS[est].name) +
      card("", "Station historical mean", `${st.mean.toFixed(2)}<small>pH</small>`, "2016–17 training average") +
      card("", "Estimate error", obs != null && e != null ? `${Math.abs(e - obs).toFixed(2)}<small>pH</small>` : "–", off ? "vs the hidden true reading" : "vs the probe reading") +
      card("", "Mean-guess error", obs != null ? `${Math.abs(st.mean - obs).toFixed(2)}<small>pH</small>` : "–", "if we used the historical mean");
    draw();
  }

  function draw() {
    if (!chart) return;
    const s = state.station, st = S[s], ds = Array.from({ length: RI.NT }, (_, i) => RI.T0 + i), X = ds.map(RI.dateOf);
    const ivm = est === "lgbm" ? "lgbm" : null;
    $("#sTag").textContent = `${st.name} · ${MODELS[est].short}`;
    const series = [];
    if (ivm) {
      const iv = ds.map(d => RI.interval(ivm, d, s, "h0"));
      series.push({ name: "lo", type: "line", data: iv.map(r => r ? r.lo : null), stack: "b", symbol: "none", lineStyle: { opacity: 0 }, silent: true, tooltip: { show: false } },
        { name: "90 % interval", type: "line", data: iv.map(r => r ? +(r.hi - r.lo).toFixed(3) : null), stack: "b", symbol: "none", lineStyle: { opacity: 0 }, areaStyle: { color: "rgba(34,211,238,.16)" }, itemStyle: { color: "#22d3ee" }, silent: true });
    }
    series.push(
      { name: "Observed pH (probe)", type: "line", data: ds.map(d => RI.obsPH(d, s)), symbol: "circle", symbolSize: 4, lineStyle: { width: 1, color: "rgba(230,238,246,.35)" }, itemStyle: { color: "#e6eef6" } },
      { name: "Soft-sensor estimate", type: "line", data: ds.map(d => RI.pred(est, d, s, "h0")), symbol: "none", lineStyle: { width: 2.2, color: MODELS[est].color }, itemStyle: { color: MODELS[est].color },
        markArea: failed ? { silent: true, itemStyle: { color: "rgba(248,113,113,.08)" }, label: { color: "#f87171", formatter: "probe offline (simulated)", position: "insideTop" }, data: [[{ xAxis: RI.dateOf(failDay) }, { xAxis: X[X.length - 1] }]] } : undefined,
        markLine: { symbol: "none", silent: true, data: [{ xAxis: RI.dateOf(state.origin), lineStyle: { color: "rgba(251,191,36,.6)" }, label: { formatter: "selected", color: "#fbbf24" } }] } },
      { name: "Station historical mean", type: "line", data: ds.map(() => st.mean), symbol: "none", lineStyle: { width: 1.4, type: "dashed", color: "#94a3b8" }, itemStyle: { color: "#94a3b8" } });
    const vals = series.filter(x => x.name !== "lo" && !x.stack).flatMap(x => x.data).filter(v => v != null);
    chart.setOption({
      grid: { left: 54, right: 20, top: 40, bottom: 70 }, legend: { top: 0, data: series.filter(x => x.name !== "lo").map(x => x.name) },
      tooltip: { trigger: "axis", formatter: ps => `<b>${RI.fmtDate(RI.dayOf(ps[0].axisValue), { weekday: "short" })}</b><br>` + ps.filter(p => p.seriesName !== "lo" && p.seriesName !== "90 % interval" && p.value != null).map(p => RI.charts.tipRow(p.color, p.seriesName, (+p.value).toFixed(2))).join("") },
      xAxis: { type: "category", data: X, boundaryGap: false, axisLabel: { formatter: v => new Date(v + "T12:00:00").toLocaleDateString("en-GB", { day: "numeric", month: "short" }) } },
      yAxis: { type: "value", name: "pH", nameLocation: "middle", nameGap: 38, min: Math.floor((Math.min(...vals) - .05) * 10) / 10, max: Math.ceil((Math.max(...vals) + .05) * 10) / 10 },
      dataZoom: [{ type: "slider", height: 20, bottom: 12 }, { type: "inside" }],
      series,
    }, true);
  }

  function drawImp() {
    if (!cImp) return;
    const rows = RI.rows("importance", r => r.task === "C_soft" && r.experiment !== "all sensors").sort((a, b) => a.change_pct - b.change_pct);
    cImp.setOption({
      grid: { left: 8, right: 50, top: 8, bottom: 20, containLabel: true },
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, valueFormatter: v => "+" + v.toFixed(1) + "% error" },
      xAxis: { type: "value", axisLabel: { formatter: v => "+" + v + "%" } },
      yAxis: { type: "category", data: rows.map(r => r.experiment) },
      series: [{ type: "bar", barMaxWidth: 16, data: rows.map(r => ({ value: +r.change_pct.toFixed(2), itemStyle: { color: r.experiment.startsWith("only") ? "#a78bfa" : "#22d3ee", borderRadius: [0, 4, 4, 0] } })),
        label: { show: true, position: "right", color: "#8ea3b8", fontSize: 10.5, formatter: p => "+" + p.value.toFixed(1) + "%" } }],
    });
  }
  function drawUn() {
    if (!cUn) return;
    const rows = RI.rows("unmonitored").slice().sort((a, b) => b.MAE_pH - a.MAE_pH);
    const lab = m => m.replace("neighbours", "neighbors");
    cUn.setOption({
      grid: { left: 8, right: 50, top: 8, bottom: 20, containLabel: true },
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, valueFormatter: v => v.toFixed(3) + " pH" },
      xAxis: { type: "value", name: "MAE (pH)", nameLocation: "middle", nameGap: 26 },
      yAxis: { type: "category", data: rows.map(r => lab(r.model)) },
      series: [{ type: "bar", barMaxWidth: 16, data: rows.map(r => ({ value: +r.MAE_pH.toFixed(4), itemStyle: { color: r.model.includes("known") ? "#475569" : r.model === "own sensors only" ? "#22d3ee" : "#64748b", borderRadius: [0, 4, 4, 0] } })),
        label: { show: true, position: "right", color: "#8ea3b8", fontSize: 10.5, formatter: p => p.value.toFixed(3) } }],
    });
  }

  RI.views.soft = { title: "Soft Sensor", crumb: "Missing-probe simulation · pH from non-pH sensors", scene: false, init,
    show() { if (state.mode !== "soft") RI.set({ mode: "soft" }, ["mode"]); else render(); },
    onChange: why => { if (why.some(w => ["station", "origin", "mode", "basin"].includes(w))) render(); } };
})();
