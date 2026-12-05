/* =====================================================================
   01 Overview / Command Center: cinematic 3D hero, KPIs, key findings, network snapshot.
   ===================================================================== */
(function () {
  const RI = window.RI, { $, $$, S, state, R } = RI;
  let el, heroObs, heroVisible = true;
  const I = {
    st: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="10" r="3"/><path d="M12 21s-7-6.2-7-11a7 7 0 0 1 14 0c0 4.8-7 11-7 11z"/></svg>',
    ba: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 17c3-3 5-3 8 0s5 3 10-2M3 11c3-3 5-3 8 0s5 3 10-2"/></svg>',
    ca: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="4" width="18" height="17" rx="2"/><path d="M3 9h18M8 2v4M16 2v4"/></svg>',
    db: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/></svg>',
    ho: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 17l5-5 4 3 6-7"/><path d="M14 8h4v4"/></svg>',
    ci: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="4"/></svg>',
  };

  function init(root) {
    el = root;
    const nExt = (RI.one("ext", r => r.task === "B_h1" && r.model === "Persistence") || {}).n || 116260;
    const audit = RI.one("audit", r => r.protocol === "A6" && r.model === "Ensemble"), pers = RI.one("audit", r => r.protocol === "A6" && r.model === "Persistence");
    const chenWorse = audit && pers ? (audit.MAE_mean / pers.MAE_mean - 1) * 100 : null;
    const gwn17 = RI.one("main", r => r.task === "B_h1" && r.model === "GraphWaveNet-basin-fixed");
    const gwnExt = RI.one("ext", r => r.task === "B_h1" && r.model === "GraphWaveNet-basin-fixed");
    const lgbExt = RI.one("ext", r => r.task === "B_h1" && r.model === "LightGBM (lags)");
    const aci = RI.one("gwnExtConf", r => r.task === "B_h1" && r.method === "ACI-LW" && r.year === "all");
    const splitW = RI.rows("extConfYear", r => r.method === "Split" && r.year === "all").map(r => r.worst_station_coverage);
    const warn = RI.one("warning", r => r.task === "B_h1" && r.rule === "Graph WaveNet probability");

    el.innerHTML = `
      <div class="hero">
        <div class="hero-ui" style="pointer-events:none">
          <div class="card glass hero-station" id="oStation" style="pointer-events:auto"></div>
          <div class="hero-title" style="pointer-events:auto">
            <span class="k"><span class="dot" style="width:6px;height:6px;border-radius:50%;background:var(--cyan);box-shadow:0 0 8px var(--cyan)"></span>AI 3002 research prototype · Group 31</span>
            <h2>River <span>Intelligence</span></h2>
            <p>AI-powered river water-quality forecasting and early warning. Graph neural networks forecast pH at 37 USGS stations, calibrated conformal ranges say how sure each forecast is, and probabilities warn before pH leaves its normal range.</p>
            <div class="hero-cta">
              <button class="btn p" data-go="network">Explore the river network</button>
              <button class="btn" data-go="research">Why honest forecasting matters</button>
            </div>
          </div>
          <div class="hero-kpis" style="pointer-events:auto">
            ${kpi(I.st, "Monitoring stations", `<span class="cu" data-to="37">0</span>`, "USGS gauges in Georgia, USA")}
            ${kpi(I.ba, "River basins", `<span class="cu" data-to="4">0</span>`, "Savannah, Ogeechee, Altamaha, Apalachicola")}
            ${kpi(I.ca, "External validation", "2018–2026", "nine unseen years, no retraining")}
            ${kpi(I.db, "External dataset", `≈<span class="cu" data-to="${Math.round(nExt / 1000)}">0</span>k`, `${nExt.toLocaleString("en-US")} station-days (1-day task)`)}
            ${kpi(I.ho, "Forecast horizons", "1 · 3 · 7<small>days</small>", "plus a no-pH soft sensor")}
            ${kpi(I.ci, "Target coverage", `<span class="cu" data-to="90">0</span><small>%</small>`, "adaptive conformal intervals (ACI-LW)")}
          </div>
        </div>
        <div class="scroll-hint"><i></i>SCROLL</div>
      </div>
      <div class="after-hero">
        <div class="page">
          <div class="ph"><div><div class="k">Key findings</div><h2>What the research shows</h2>
            <p>Four results from the Phase 2 study. Every number comes from the project's result tables; click a card to see the evidence.</p></div></div>
          <div class="grid g4">
            ${finding("research", "Leakage audit", chenWorse != null ? `${chenWorse.toFixed(1)}%` : "–", "worse than “tomorrow = today”", "The published ensemble, used as a real next-day forecaster, loses to simple persistence.", "r")}
            ${finding("models", "Best forecaster", gwn17 ? RI.pct(gwn17.skill_pct) : "–", "1-day skill over persistence, 2017 test", "Graph WaveNet with the physical river-basin graph, significant in a Diebold–Mariano test.", "c")}
            ${finding("external", "Nine unseen years", gwnExt ? RI.pct(gwnExt.skill_pct) : "–", `vs ${lgbExt ? RI.pct(lgbExt.skill_pct) : "–"} for LightGBM, 2018–2026`, "Tested on new USGS data without retraining.", "c")}
            ${finding("uncertainty", "Calibrated ranges", aci ? (aci.coverage * 100).toFixed(1) + "%" : "–", `coverage, worst station ${aci ? (aci.worst_station_coverage * 100).toFixed(1) + "%" : "–"}`, `Static split conformal falls to ${splitW.length ? Math.round(Math.min(...splitW) * 100) + "–" + Math.round(Math.max(...splitW) * 100) : "–"}% at some stations.`, "ok")}
          </div>
          <div class="grid g3 mt">
            <div class="card span2"><h3>Network snapshot <span class="tag g tagx" id="oSnapDate"></span></h3>
              <div class="cs">Abnormal-pH probability for every station on the selected replay day (Graph WaveNet conformal probability, ${RI.key() === "h0" ? "same day" : "forecast"}). Change the day in the top bar.</div>
              <div class="sevsum" id="oSevSum"></div>
              <div class="chart" id="oSnap" style="height:290px"></div></div>
            <div class="card"><h3>Early warning, 1 day ahead</h3><div class="cs">Conformal probability with the paper's 0.25 alarm threshold, 2017 test period.</div>
              <div class="grid g2" style="gap:10px">
                ${mini("Abnormal days caught", warn ? Math.round(warn.recall * 100) + "%" : "–")}
                ${mini("New events caught", warn ? Math.round(warn.recall_onsets * 100) + "%" : "–")}
                ${mini("False alarms", warn ? warn.false_alarms_per_station_30d.toFixed(1) : "–", "per station per month")}
                ${mini("PR-AUC", warn ? warn.PR_AUC.toFixed(2) : "–", "vs 0.53 for “today abnormal”")}
              </div>
              <button class="btn mt" data-go="warnings" style="width:100%;justify-content:center">Open early warnings</button></div>
          </div>
          <div class="ph mt2"><div><div class="k">Platform</div><h2>Explore the system</h2></div></div>
          <div class="grid g4" id="oNav"></div>
        </div>
        ${RI.footerHTML()}
      </div>`;

    const nav = [["network", "River Network", "3D GIS of the 37 stations, the basin graph and the flow network."],
      ["forecast", "Forecasting Center", "Observed vs forecast pH with 90 % ranges for any station and horizon."],
      ["models", "Model Laboratory", "Sixteen models, one test set, significance tests."],
      ["uncertainty", "Uncertainty Center", "How ACI-LW keeps 90 % coverage at every station."],
      ["warnings", "Early Warnings", "Abnormal-pH probabilities, alarms and their cost."],
      ["soft", "Soft Sensor", "Simulate a failed pH probe and estimate pH without it."],
      ["external", "External Validation", "Nine more years of USGS data, no retraining."],
      ["research", "Research & Methods", "The story from leakage to honest forecasting."]];
    // each card reuses its page's sidebar icon, so the two read as the same place
    const navIcon = v => { const i = document.querySelector(`.nav-i[data-view="${v}"] svg`); return i ? i.outerHTML : ""; };
    $("#oNav").innerHTML = nav.map(([v, t, d], i) => `<div class="card kpi navcard" data-go="${v}"><div class="l"><span class="ico">${navIcon(v)}</span><span class="n">${String(i + 2).padStart(2, "0")}</span></div><h3 style="margin-top:12px">${t}</h3><div class="cs" style="margin-bottom:0">${d}</div><span class="go" aria-hidden="true">→</span></div>`).join("");
    $$("[data-go]", el).forEach(b => b.addEventListener("click", () => RI.show(b.dataset.go)));

    // wheel over the 3D hero scrolls the page (the scene does not zoom here)
    $("#scene").addEventListener("wheel", e => { if (state.view === "overview") el.scrollTop += e.deltaY; }, { passive: true });
    heroObs = new IntersectionObserver(([en]) => { heroVisible = en.intersectionRatio > .05; if (state.view === "overview" && RI.scene) RI.scene.setActive(heroVisible); }, { threshold: [0, .05, .2] });
    heroObs.observe($(".hero", el));
    $$(".cu", el).forEach(c => RI.countUp(c, +c.dataset.to, { dur: 1600 }));
    RI.on("scenePick", s => { if (state.view === "overview") stationCard(s); });
    snapChart = RI.charts.make($("#oSnap"));
    renderSnap();
  }
  const kpi = (icon, l, v, d) => `<div class="card glass kpi"><div class="l">${icon}${l}</div><div class="v num">${v}</div><div class="d">${d}</div></div>`;
  const mini = (l, v, d = "") => `<div class="fact"><div class="k">${l}</div><div class="v">${v}</div>${d ? `<div class="src" style="margin-top:2px">${d}</div>` : ""}</div>`;
  const finding = (go, k, v, s, d, tone) => `<div class="card kpi ${tone === "c" ? "hl" : ""}" data-go="${go}" style="cursor:pointer">
    <div class="l">${k}</div><div class="v num" style="font-size:34px;color:${{ r: "var(--crit)", c: "var(--cyan)", ok: "var(--ok)" }[tone]}">${v}</div>
    <div class="d" style="color:var(--text-2)">${s}</div><div class="d">${d}</div></div>`;

  function stationCard(s) {
    const c = $("#oStation"), st = S[s], tgt = RI.target(), p = RI.pred("gwn", tgt, s), iv = RI.interval("gwnA", tgt, s), stt = RI.statusOf(s, "gwn");
    c.innerHTML = `<div style="display:flex;justify-content:space-between;align-items:start;gap:10px"><div><div style="font:600 14.5px var(--display)">${RI.esc(st.name)}</div>
      <div class="cs" style="margin:2px 0 10px">USGS ${st.site} · <span style="color:${RI.basinColor(st.basinKey)}">${st.basinKey} basin</span></div></div>
      <button class="expand" style="position:static" id="oClose" aria-label="Close">×</button></div>
      <div class="facts">
        <div class="fact"><div class="k">Observed</div><div class="v">${RI.fmt(RI.obsPH(state.origin, s))}<small>pH · ${RI.fmtDate(state.origin, { year: undefined })}</small></div></div>
        <div class="fact"><div class="k">Forecast · ${state.h} d</div><div class="v" style="color:${RI.phHex(p)}">${RI.fmt(p)}<small>GWN basin</small></div></div>
        <div class="fact w2"><div class="k">90 % interval (ACI-LW, GWN adaptive)</div><div class="v">${iv ? iv.lo.toFixed(2) + " – " + iv.hi.toFixed(2) : "–"}<small>pH</small></div></div>
      </div>
      <div class="sev mt ${stt.level}"><span class="pip">${RI.sevIcon(stt.level, 16)}</span>${stt.sev ? stt.sev.name : "No data"}<span class="why">${stt.why}</span></div>
      <button class="btn p mt" style="width:100%;justify-content:center" id="oOpen">Open station in River Network</button>`;
    c.classList.add("show");
    $("#oClose").onclick = () => c.classList.remove("show");
    $("#oOpen").onclick = () => RI.show("network");
  }

  let snapChart;
  function renderSnap() {
    if (!snapChart) return;
    const list = S.map((st, s) => ({ s, ...RI.statusOf(s, "gwnA") })).filter(a => !state.basin || S[a.s].basinKey === state.basin).sort((a, b) => (b.p ?? -1) - (a.p ?? -1));
    $("#oSnapDate").textContent = RI.fmtDate(RI.target()) + (state.basin ? " · " + state.basin : "");
    const cnt = {}; list.forEach(a => cnt[a.level] = (cnt[a.level] || 0) + 1);
    $("#oSevSum").innerHTML = RI.SEV.map(x => `<div class="sevpill" style="--c:${x.color}">${RI.sevIcon(x.id, 16)}<b class="num">${cnt[x.id] || 0}</b><span>${x.name}<small>${x.desc}</small></span></div>`).join("");
    snapChart.setOption({
      grid: { left: 8, right: 16, top: 16, bottom: 4, containLabel: true },
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, formatter: ps => { const a = list[ps[0].dataIndex]; return `<b>${RI.esc(S[a.s].name)}</b><br>${S[a.s].basinKey} basin<br>` + RI.charts.tipRow(a.sev ? a.sev.color : "#5f7f7a", a.sev ? a.sev.name : "No data", a.p == null ? "–" : Math.round(a.p * 100) + "%"); } },
      xAxis: { type: "category", data: list.map(a => S[a.s].name.replace(/ (At|Near|Nr|Abv|Below|Blw) .*/i, "").slice(0, 18)), axisLabel: { rotate: 55, fontSize: 9.5, interval: 0 } },
      yAxis: { type: "value", max: 1, axisLabel: { formatter: v => Math.round(v * 100) + "%" }, name: "P(abnormal)", nameTextStyle: { padding: [0, 0, 0, 30] } },
      series: [{ type: "bar", data: list.map(a => ({ value: a.p, itemStyle: { color: a.sev ? a.sev.color : "#2f4744", borderRadius: [4, 4, 0, 0] } })), barMaxWidth: 16,
        // faint severity zones behind the bars, so a bar's level reads from its height as well as its colour
        markArea: { silent: true, data: RI.SEV.map(x => [{ yAxis: x.lo, itemStyle: { color: x.color, opacity: .05 } }, { yAxis: Math.min(1, x.hi) }]) },
        markLine: { symbol: "none", silent: true, lineStyle: { color: "#f5792a", type: "dashed" }, label: { color: "#f5792a", formatter: "alarm 0.25", position: "insideEndTop" }, data: [{ yAxis: .25 }] } }],
    }, true);
    snapChart.off("click"); snapChart.on("click", p => { RI.set({ station: list[p.dataIndex].s }, ["station"]); RI.show("network"); });
  }

  RI.views.overview = {
    title: "Overview", crumb: "Command center · replay of the 2017 test period", scene: true, init,
    show() {
      if (!RI.scene) return;
      RI.scene.setMode("terrain"); RI.scene.setZoom(false); RI.scene.heroView(); RI.scene.autoRotate(true); RI.scene.setShift(.2);
      RI.scene.setActive(heroVisible);
      renderSnap();
    },
    onChange: why => { renderSnap(); if ($("#oStation").classList.contains("show")) stationCard(state.station); },
  };
})();
