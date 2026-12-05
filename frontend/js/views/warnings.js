/* =====================================================================
   06 Early Warning & Anomaly Detection. Probabilities: conformal predictive distribution of the forecast,
   P(pH outside the station's normal range). Alarm at p >= 0.25 (paper). Source: D_warning.csv, D_intervals*.
   ===================================================================== */
(function () {
  const RI = window.RI, { $, $$, S, state, MODELS } = RI;
  let el, picker, src = "gwnA", cTl, cHeat, cRule;
  const RULES = { "Graph WaveNet probability": "#22d3ee", "LightGBM probability": "#a78bfa", "Graph WaveNet point forecast": "#67e8f9", "LightGBM point forecast": "#c4b5fd",
    "Graph WaveNet interval (ACI-LW)": "#2dd4bf", "LightGBM interval (ACI-LW)": "#818cf8", "Today abnormal": "#94a3b8", "Classifier": "#fbbf24" };

  function init(root) {
    el = root;
    el.innerHTML = `<div class="page">
      <div class="ph"><div><div class="k">06 · Early Warning & Anomaly Detection</div><h2>Warn before pH leaves its normal range</h2>
        <p>A day is <b>abnormal</b> when pH falls outside the station's normal range (the middle 95 % of its 2016–17 training values). For every forecast the system turns its calibrated predictive distribution into a probability of an abnormal day, and raises an alarm at p ≥ 0.25. Statuses below are replayed from the 2017 test period, not live.</p></div>
        <div class="right"><div id="wH"></div><div id="wSrc"></div></div></div>
      <div class="grid g3">
        <div class="card span2 glass" style="background:linear-gradient(135deg,var(--panel-2),var(--panel))">
          <div class="controls" style="margin-bottom:16px"><div style="flex:1 1 280px"><div class="lbl">Station</div><div id="wPick"></div></div>
            <div><div class="lbl">Forecast made on</div><div class="date-row" style="min-width:260px"><input type="range" id="wDay" aria-label="Day"></div><div class="datebig"><span id="wDate"></span></div></div></div>
          <div class="beacon" id="wBeacon"></div>
          <div class="sevscale" id="wScale"></div></div>
        <div class="card"><h3>Measured performance <span class="tag o tagx" id="wPerfTag"></span></h3>
          <div class="cs">Over all 37 stations and 282 test days. An event onset is the first abnormal day after normal days.</div>
          <div class="grid g2" style="gap:10px" id="wPerf"></div></div>
      </div>
      <div class="card mt" id="wTlCard"><h3>Station timeline <span class="tag g tagx" id="wTlTag"></span></h3>
        <div class="cs">Line: probability of an abnormal day. Orange shading: days on which the alarm was raised. Red markers: days that turned out abnormal (observed pH outside the normal range). Click to pick a day.</div>
        <div class="chart" id="wTl"></div></div>
      <div class="grid g3 mt">
        <div class="card span2" id="wHeatCard"><h3>All stations over time</h3><div class="cs">Each cell is one station on one day; colour is the abnormal-pH probability. Click a cell to inspect it.</div><div class="chart lg" id="wHeat"></div></div>
        <div class="card" id="wRuleCard"><h3>Which warning rule?</h3><div class="cs">Share of abnormal days caught vs false alarms per station per month. Up-left is better. Probabilities give the best balance.</div><div class="chart lg" id="wRule"></div></div>
      </div>
      <div class="card mt"><h3>How the system flags an abnormality before it happens</h3>
        <div class="steps mt">
          <div class="step"><div class="n">01</div><h4>Forecast</h4><p>Graph WaveNet (or LightGBM) forecasts tomorrow's pH from the last weeks at this and neighboring stations.</p></div>
          <div class="step"><div class="n">02</div><h4>Calibrated distribution</h4><p>Conformal prediction turns the forecast into a full predictive distribution, using recent errors scaled by the day's difficulty.</p></div>
          <div class="step"><div class="n">03</div><h4>Probability of abnormal pH</h4><p>The share of that distribution outside the station's normal range is the chance of an abnormal day.</p></div>
          <div class="step"><div class="n">04</div><h4>Alarm with a known cost</h4><p>An alarm is raised at p ≥ 0.25, chosen on validation data; its catch rate and false-alarm rate are measured on the test period.</p></div>
        </div></div>
      <div class="src">Sources: <code>results/phase2/tables/D_warning.csv</code>; daily probabilities from <code>results/phase2/predictions/D_intervals*.csv.gz</code> (Graph WaveNet: adaptive-graph variant).</div>
    </div>${RI.footerHTML()}`;
    RI.seg($("#wH", el), [[1, "1 day"], [3, "3 days"], [7, "7 days"]], state.h, h => RI.set({ h: +h, mode: "forecast" }, ["h", "mode"]));
    RI.seg($("#wSrc", el), [["gwnA", "Graph WaveNet"], ["lgbm", "LightGBM"]], src, m => { src = m; drawAll(); });
    picker = RI.stationPicker($("#wPick", el), { onPick: s => RI.set({ station: s }, ["station"]), filter: s => !state.basin || S[s].basinKey === state.basin });
    $("#wDay").oninput = e => RI.set({ origin: +e.target.value }, ["origin"]);
    cTl = RI.charts.make($("#wTl")); cHeat = RI.charts.make($("#wHeat")); cRule = RI.charts.make($("#wRule"));
    [["#wTlCard", cTl], ["#wHeatCard", cHeat], ["#wRuleCard", cRule]].forEach(([id, c]) => RI.makeExpandable($(id), () => [c]));
    if (cTl) cTl.on("click", p => RI.set({ origin: RI.dayOf(p.name) - state.h }, ["origin"]));
    if (cHeat) cHeat.on("click", p => { const [di, j] = p.value; RI.set({ station: heatRows[j], origin: RI.T0 + di - state.h }, ["station", "origin"]); });
    drawAll();
  }

  const drawAll = () => { beacon(); perf(); timeline(); heat(); rules(); };
  const kk = () => "h" + state.h;

  function beacon() {
    if (state.mode === "soft") RI.set({ mode: "forecast" }, ["mode"]);
    picker.sync();
    $$("#wH button", el).forEach(b => b.classList.toggle("on", +b.dataset.v === state.h));
    const [lo, hi] = RI.originRange(), day = $("#wDay");
    day.min = lo; day.max = hi; day.value = state.origin; day.style.setProperty("--p", ((state.origin - lo) / (hi - lo) * 100) + "%");
    const s = state.station, tgt = RI.target(), iv = RI.interval(src, tgt, s, kk()), sev = RI.sevOfP(iv && iv.p);
    const p = RI.pred(src, tgt, s, kk()), obs = RI.obsPH(tgt, s), st = S[s];
    $("#wDate").textContent = `${RI.fmtDate(state.origin, { weekday: "short" })} → status for ${RI.fmtDate(tgt)}`;
    const c = sev ? sev.color : "#5f748a";
    $("#wBeacon").innerHTML = `<div class="ring" style="color:${c};background:radial-gradient(circle,${c}22,transparent 70%);border:2px solid ${c}">
        <div class="in"><b style="color:${c}">${iv && iv.p != null ? Math.round(iv.p * 100) + "%" : "–"}</b><span>P(abnormal)</span></div></div>
      <div style="flex:1;min-width:0">
        <div style="font:700 26px var(--display);color:${c}">${sev ? sev.name.toUpperCase() : "NO DATA"}</div>
        <div class="cs" style="margin:2px 0 12px">${RI.esc(st.name)} · USGS ${st.site} · ${state.h}-day forecast · ${MODELS[src].name}</div>
        <div class="facts" style="grid-template-columns:repeat(3,1fr)">
          <div class="fact"><div class="k">Forecast pH</div><div class="v" style="color:${RI.phHex(p)}">${RI.fmt(p)}</div></div>
          <div class="fact"><div class="k">Normal range</div><div class="v">${st.bandLo.toFixed(2)}–${st.bandHi.toFixed(2)}</div></div>
          <div class="fact"><div class="k">Predicted anomaly</div><div class="v" style="color:${iv && iv.p >= .25 ? "var(--warn)" : "var(--ok)"}">${iv && iv.p != null ? (iv.p >= .25 ? "Alarm raised" : "No alarm") : "–"}</div></div>
          <div class="fact"><div class="k">90 % interval</div><div class="v">${iv ? iv.lo.toFixed(2) + "–" + iv.hi.toFixed(2) : "–"}</div></div>
          <div class="fact"><div class="k">Observed later</div><div class="v">${RI.fmt(obs)}</div></div>
          <div class="fact"><div class="k">Was it abnormal?</div><div class="v" style="color:${obs == null ? "var(--muted)" : RI.isAbnormal(obs, s) ? "var(--crit)" : "var(--ok)"}">${obs == null ? "–" : RI.isAbnormal(obs, s) ? "Yes" : "No"}</div></div>
        </div></div>`;
    $("#wScale").innerHTML = RI.SEV.map(x => `<div class="${sev && sev.id === x.id ? "on" : ""}" style="color:${sev && sev.id === x.id ? x.color : ""}"><b style="color:${x.color}">${x.name}</b>${x.desc}</div>`).join("");
  }

  function perf() {
    const t = "B_h" + state.h, name = src === "gwnA" ? "Graph WaveNet probability" : "LightGBM probability", r = RI.one("warning", x => x.task === t && x.rule === name);
    const today = RI.one("warning", x => x.task === t && x.rule === "Today abnormal");
    $("#wPerfTag").textContent = `${state.h}-day · ${MODELS[src].short}`;
    const f = (l, v, d, c = "") => `<div class="fact"><div class="k">${l}</div><div class="v" style="${c}">${v}</div><div class="src" style="margin-top:2px">${d}</div></div>`;
    $("#wPerf").innerHTML = r ? f("Abnormal days caught", Math.round(r.recall * 100) + "%", "recall at p ≥ 0.25", "color:var(--cyan)") +
      f("New events caught", Math.round(r.recall_onsets * 100) + "%", "first day of an event") +
      f("False alarms", r.false_alarms_per_station_30d.toFixed(2), "per station per month") +
      f("PR-AUC", r.PR_AUC.toFixed(2), `“today abnormal” rule: ${today ? today.PR_AUC.toFixed(2) : "–"}`) +
      f("Precision", Math.round(r.precision * 100) + "%", "alarms that were right") + f("Calibration (ECE)", r.ECE.toFixed(3), "lower is better") : "";
  }

  function timeline() {
    if (!cTl) return;
    const s = state.station, ds = Array.from({ length: RI.NT }, (_, i) => RI.T0 + i), X = ds.map(RI.dateOf);
    const pv = ds.map(d => { const r = RI.interval(src, d, s, kk()); return r && r.p != null ? r.p : null; });
    const ab = ds.map(d => { const y = RI.obsPH(d, s); return y != null && RI.isAbnormal(y, s) ? 1.04 : null; });
    const areas = []; let a0 = null;
    pv.forEach((p, i) => { if (p != null && p >= .25) { if (a0 == null) a0 = i; } else if (a0 != null) { areas.push([{ xAxis: X[a0] }, { xAxis: X[i - 1] }]); a0 = null; } });
    if (a0 != null) areas.push([{ xAxis: X[a0] }, { xAxis: X[X.length - 1] }]);
    $("#wTlTag").textContent = `${S[s].name} · ${state.h}-day`;
    const tgt = RI.target();
    cTl.setOption({
      grid: { left: 50, right: 20, top: 30, bottom: 60 }, legend: { top: 0, data: ["P(abnormal)", "Observed abnormal day"] },
      tooltip: { trigger: "axis", formatter: ps => { const i = ps[0].dataIndex; return `<b>${RI.fmtDate(ds[i], { weekday: "short" })}</b><br>` +
        RI.charts.tipRow("#22d3ee", "P(abnormal)", pv[i] == null ? "–" : Math.round(pv[i] * 100) + "%") + RI.charts.tipRow("#e6eef6", "Observed pH", RI.fmt(RI.obsPH(ds[i], s))) +
        (ab[i] ? `<span style="color:#f87171">abnormal day</span>` : ""); } },
      xAxis: { type: "category", data: X, boundaryGap: false, axisLabel: { formatter: v => new Date(v + "T12:00:00").toLocaleDateString("en-GB", { day: "numeric", month: "short" }) } },
      yAxis: { type: "value", min: 0, max: 1.1, interval: .25, axisLabel: { formatter: v => v > 1 ? "" : Math.round(v * 100) + "%" } },
      dataZoom: [{ type: "slider", height: 18, bottom: 10 }, { type: "inside" }],
      series: [
        { name: "P(abnormal)", type: "line", data: pv, symbol: "none", lineStyle: { color: "#22d3ee", width: 1.8 }, areaStyle: { color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [{ offset: 0, color: "rgba(34,211,238,.35)" }, { offset: 1, color: "rgba(34,211,238,0)" }]) },
          markArea: { silent: true, itemStyle: { color: "rgba(251,146,60,.13)" }, data: areas },
          markLine: { symbol: "none", silent: true, data: [{ yAxis: .25, lineStyle: { color: "#fb923c", type: "dashed" }, label: { formatter: "alarm 0.25", color: "#fb923c" } },
            ...(tgt >= RI.T0 ? [{ xAxis: RI.dateOf(tgt), lineStyle: { color: "rgba(230,238,246,.5)" }, label: { formatter: "selected", color: "#c4d3e2" } }] : [])] } },
        { name: "Observed abnormal day", type: "scatter", data: ab, symbol: "rect", symbolSize: [3, 10], itemStyle: { color: "#f87171" } },
      ],
    }, true);
  }

  function heat() {
    if (!cHeat) return;
    const k = kk(), stl = S.map((st, s) => s).filter(s => !state.basin || S[s].basinKey === state.basin);
    stl.sort((a, b) => S[a].basinKey.localeCompare(S[b].basinKey) || S[a].name.localeCompare(S[b].name));
    const data = [];                                  // [day index, row index, p]; row j shows station stl[j]
    stl.forEach((s, j) => { for (let i = 0; i < RI.NT; i++) { const r = RI.interval(src, RI.T0 + i, s, k); if (r && r.p != null) data.push([i, j, +r.p.toFixed(2)]); } });
    heatRows = stl;
    cHeat.setOption({
      animation: false,
      grid: { left: 8, right: 70, top: 10, bottom: 50, containLabel: true },
      tooltip: { formatter: p => `<b>${RI.esc(S[stl[p.value[1]]].name)}</b><br>${S[stl[p.value[1]]].basinKey} basin · ${RI.fmtDate(RI.T0 + p.value[0])}<br>P(abnormal) ${Math.round(p.value[2] * 100)}%` },
      xAxis: { type: "category", data: Array.from({ length: RI.NT }, (_, i) => RI.dateOf(RI.T0 + i)), axisLabel: { formatter: v => new Date(v + "T12:00:00").toLocaleDateString("en-GB", { month: "short" }), interval: 29 } },
      yAxis: { type: "category", data: stl.map(s => `${S[s].basinKey.slice(0, 3)} · ${S[s].site}`), axisLabel: { fontSize: 9, color: "#8ea3b8" } },
      visualMap: { min: 0, max: 1, calculable: false, orient: "vertical", right: 0, top: "middle", itemHeight: 160, text: ["100%", "0%"], textStyle: { color: "#8ea3b8", fontSize: 10 },
        inRange: { color: ["#0b1626", "#134e4a", "#34d399", "#fbbf24", "#fb923c", "#f87171"] } },
      series: [{ type: "heatmap", data, progressive: 4000, emphasis: { itemStyle: { borderColor: "#fff", borderWidth: 1 } } }],
    }, true);
  }
  let heatRows = [];

  function rules() {
    if (!cRule) return;
    const t = "B_h" + state.h, rows = RI.rows("warning", r => r.task === t);
    cRule.setOption({
      grid: { left: 50, right: 20, top: 16, bottom: 46 },
      tooltip: { formatter: p => { const r = rows[p.dataIndex]; return `<b>${r.rule}</b><br>` + RI.charts.tipRow(p.color, "Abnormal days caught", Math.round(r.recall * 100) + "%") +
        RI.charts.tipRow(p.color, "New events caught", Math.round(r.recall_onsets * 100) + "%") + RI.charts.tipRow(p.color, "False alarms / station / month", r.false_alarms_per_station_30d.toFixed(2)) + RI.charts.tipRow(p.color, "PR-AUC", r.PR_AUC.toFixed(2)); } },
      xAxis: { type: "log", name: "false alarms per station per month (log)", nameLocation: "middle", nameGap: 28, min: .1, max: 30 },
      yAxis: { type: "value", name: "abnormal days caught", nameLocation: "middle", nameGap: 36, min: 0, max: 100, axisLabel: { formatter: v => v + "%" } },
      series: [{ type: "scatter", data: rows.map(r => ({ value: [Math.max(.1, r.false_alarms_per_station_30d), +(r.recall * 100).toFixed(1)], symbolSize: 10 + 26 * r.PR_AUC,
        itemStyle: { color: RULES[r.rule] || "#8ea3b8", borderColor: r.rule.startsWith(src === "gwnA" ? "Graph WaveNet prob" : "LightGBM prob") ? "#fff" : "transparent", borderWidth: 2, opacity: .9 } })),
        label: { show: true, position: "right", fontSize: 9.5, color: "#8ea3b8", formatter: p => rows[p.dataIndex].rule.replace("Graph WaveNet", "GWN").replace(" (ACI-LW)", "") } }],
    }, true);
  }

  RI.views.warnings = { title: "Early Warnings", crumb: "Abnormal-pH probabilities · alarm at p ≥ 0.25 · 2017 replay", scene: false, init,
    show() { drawAll(); },
    onChange: why => { beacon(); if (why.some(w => ["station", "h", "mode", "basin"].includes(w))) { timeline(); perf(); } if (why.some(w => ["h", "basin"].includes(w))) { heat(); rules(); } else if (why.includes("origin")) timeline(); } };
})();
