/* =====================================================================
   02 River Network: the interactive 3D GIS view (the original RiverSense dashboard, extended with
   view modes, basin filtering and a full station information panel).
   ===================================================================== */
(function () {
  const RI = window.RI, { $, $$, S, state, MODELS } = RI;
  const MODES = [["terrain", "3D terrain"], ["map", "2D map"], ["graph", "Basin graph"], ["flow", "Flow network"]];
  const MODE_INFO = {
    terrain: "Diorama of the two regions. Water colour = forecast pH. River lines are a schematic network drawn for display.",
    map: "Top-down geographic view. Station positions are the real USGS coordinates (two regions shown side by side).",
    graph: "The physical basin graph Graph WaveNet uses: each station linked to its 5 nearest stations in the same basin; thicker, brighter = closer (Gaussian distance weight). The adaptive graph is learned inside the model and is not drawn.",
    flow: "The flow graph: the same links pointing downstream, from the smaller to the larger drainage area. Links at tidal Savannah stations stay two-way, as in the paper.",
  };
  let el, picker, modeSeg;

  function init(root) {
    el = root;
    el.innerHTML = `
      <div class="vmodes"><div id="nModes"></div><div class="basins" id="nBasins"></div></div>
      <div class="modeinfo card glass" id="nModeInfo"></div>
      <div class="mapctl card glass" id="nCtl" role="toolbar" aria-label="Map controls"><button data-a="in" title="Zoom in (+)" aria-label="Zoom in (+)"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 5v14M5 12h14"/></svg></button><button data-a="out" title="Zoom out (−)" aria-label="Zoom out (−)"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12h14"/></svg></button><button data-a="reset" title="Show the whole region (R)" aria-label="Show the whole region (R)"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 1 0 3-6.7"/><path d="M3 4v5h5"/></svg></button><span class="sep"></span><button data-a="labels" title="Station labels on/off (L)" aria-label="Station labels on/off (L)"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12V4a1 1 0 0 1 1-1h8l9 9-9 9-9-9z"/><circle cx="7.5" cy="7.5" r="1.5"/></svg></button><button data-a="focus" title="Focus on the map: hide the side panels (F)" aria-label="Focus on the map: hide the side panels (F)"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/></svg></button></div>
      <button class="ptab" id="tabL" data-p="L"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M9 6l6 6-6 6"/></svg>Forecast input</button>
      <button class="ptab" id="tabR" data-p="R">Station intelligence<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M15 6l-6 6 6 6"/></svg></button>
      <aside class="npanel card glass" id="nLeft">
        <h3><span class="dotc"></span>Forecast input<button class="phide" data-p="L" title="Hide this panel" aria-label="Hide this panel"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M15 6l-6 6 6 6"/></svg></button></h3>
        <div class="cs" style="margin:3px 0 0">Choose a station, a day and a model, or click a glowing station on the map.</div>
        <div class="field"><div class="lbl">Station</div><div id="nPick"></div></div>
        <div class="field"><div class="lbl">Region</div><div id="nRegion" class="full"></div></div>
        <div class="field"><div class="lbl">Task</div><div id="nMode" class="full"></div></div>
        <div class="field" id="nHField"><div class="lbl">Forecast horizon</div><div id="nH" class="full"></div></div>
        <div class="field"><div class="lbl">Model <span>typical error (pH)</span></div><div class="models" id="nModels"></div></div>
        <div class="field"><div class="lbl"><span id="nDateLabel">Forecast made on</span><span id="nDayCount"></span></div>
          <div class="date-row"><button class="play" id="nPlay" title="Play through time (space)"><svg id="nPlayIcon" width="13" height="13" viewBox="0 0 24 24" fill="currentColor"><path d="M7 4v16l13-8z"/></svg></button><input type="range" id="nDay" aria-label="Day"></div>
          <div class="datebig"><div id="nDateText"></div><span>← → keys</span></div></div>
        <div class="field"><div class="lbl">Sensor readings that day <span>USGS daily means</span></div><div class="sensors" id="nSensors"></div></div>
        <button class="btn p" id="nRun" style="width:100%;justify-content:center;margin-top:4px">Run forecast at this station</button>
      </aside>
      <aside class="npanel card glass" id="nRight">
        <h3><span class="dotc"></span>Station intelligence<button class="phide" data-p="R" title="Hide this panel" aria-label="Hide this panel"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M9 6l6 6-6 6"/></svg></button></h3>
        <p style="margin:8px 0 0;font:600 15px var(--display)" id="nName"></p>
        <p class="cs" style="margin:2px 0 0" id="nMeta"></p>
        <div class="phhero"><div class="drop" id="nDrop"><span>pH</span></div>
          <div><div class="bigph" id="nBig">--</div><div class="cs" style="margin:4px 0 0" id="nCat"></div></div></div>
        <div class="facts" id="nFacts"></div>
        <div class="sev mt" id="nSev"><span class="pip"></span><span id="nSevT"></span><span class="why" id="nSevW"></span></div>
        <div class="lbl mt">Where it sits on the pH scale <span>dashed = normal range</span></div>
        <div class="gauge" id="nGauge"></div>
        <div class="lbl" style="margin-top:22px">Last 30 days and forecast <span id="nChartLeg"></span></div>
        <svg id="nChart" viewBox="0 0 340 170" preserveAspectRatio="none" style="width:100%;height:160px"></svg>
        <div class="lbl mt">Typical error by model <span>pH units, lower is better</span></div>
        <div id="nCmp" style="display:flex;flex-direction:column;gap:6px"></div>
        <p class="note" id="nNote"></p>
      </aside>
      <div id="nBottom">
        <div class="card glass nlegend"><div class="lbl" style="margin-bottom:6px">Water colour = forecast pH</div>
          <div class="legend-scale" style="background:${RI.phGradient()}"></div>
          <div class="legend-lbl"><span>6.0 acidic</span><span>7.0</span><span>8.0</span><span>9.0 alkaline</span></div></div>
        <div class="card glass ncounts" id="nCounts"></div>
      </div>`;

    modeSeg = RI.seg($("#nModes", el), MODES, state.sceneMode, m => { RI.scene && RI.scene.setMode(m); $("#nModeInfo").textContent = MODE_INFO[m]; });
    $("#nModeInfo").textContent = MODE_INFO[state.sceneMode];
    $("#nBasins").innerHTML = Object.entries(RI.BASINS).map(([b, x]) => `<span class="bchip" data-b="${b}" title="${x.note}"><i style="background:${x.color}"></i>${b}</span>`).join("");
    $$(".bchip", el).forEach(c => c.onclick = () => {
      const b = state.basin === c.dataset.b ? null : c.dataset.b;
      const patch = { basin: b };
      if (b && S[state.station].basinKey !== b) patch.station = S.findIndex(s => s.basinKey === b);
      RI.set(patch, ["basin", "station"]); RI.scene && RI.scene.setBasin();
    });
    picker = RI.stationPicker($("#nPick", el), { onPick: s => { RI.set({ station: s }, ["station"]); RI.scene && RI.scene.stationView(s); } });
    RI.seg($("#nRegion", el), [["atlanta", "Atlanta rivers · 28"], ["coast", "Georgia coast · 9"]], state.region, r => {
      const s0 = S.findIndex(s => s.region === r && (!state.basin || s.basinKey === state.basin));
      RI.set({ station: s0 >= 0 ? s0 : S.findIndex(s => s.region === r), basin: state.basin && S[s0]?.region === r ? state.basin : null }, ["station", "basin"]);
      RI.scene && (RI.scene.setBasin(), RI.scene.regionView(r));
    });
    RI.seg($("#nMode", el), [["forecast", "Forecast ahead"], ["soft", "Soft sensor"]], state.mode, m => RI.set({ mode: m }, ["mode"]));
    RI.seg($("#nH", el), [[1, "1 day"], [3, "3 days"], [7, "7 days"]], state.h, h => RI.set({ h: +h }, ["h"]));
    const day = $("#nDay", el);
    day.oninput = () => RI.set({ origin: +day.value }, ["origin"]);
    $("#nPlay", el).onclick = () => RI.set({ playing: !state.playing }, ["playing"]);
    $("#nRun", el).onclick = () => { RI.scene && (RI.scene.pulseAt(state.station), RI.scene.stationView(state.station)); render(true); };
    $("#nCounts").addEventListener("click", e => {
      const k = e.target.closest(".nk"); if (!k) return;
      const list = S.map((_, s) => s).filter(s => RI.statusOf(s).level === k.dataset.k && (!state.basin || S[s].basinKey === state.basin));
      if (!list.length) return; const i = list.indexOf(state.station); const s = list[(i + 1) % list.length];
      RI.set({ station: s }, ["station"]); RI.scene && RI.scene.stationView(s);
    });
    // map controls and panel visibility
    const act = {
      in: () => RI.scene && RI.scene.zoom(.7), out: () => RI.scene && RI.scene.zoom(1.4), reset: () => RI.scene && RI.scene.resetView(),
      labels: () => { state.labels = !state.labels; syncCtl(); },
      focus: () => { const f = !(hidden.L && hidden.R); hidden.L = hidden.R = f; syncPanels(); },
    };
    $$("#nCtl button", el).forEach(b => b.onclick = () => act[b.dataset.a]());
    $$(".phide, .ptab", el).forEach(b => b.onclick = () => { hidden[b.dataset.p] = !hidden[b.dataset.p]; syncPanels(); });
    addEventListener("keydown", e => {
      if (state.view !== "network" || e.ctrlKey || e.metaKey || e.altKey || ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName) || document.querySelector(".overlay.show")) return;
      const k = { "+": "in", "=": "in", "-": "out", "_": "out", r: "reset", l: "labels", f: "focus" }[e.key.toLowerCase()];
      if (k) { e.preventDefault(); act[k](); }
      else if (e.key === "Escape" && (hidden.L || hidden.R)) { hidden.L = hidden.R = false; syncPanels(); }
    });
    syncPanels();
    render();
  }
  const hidden = { L: false, R: false };
  function syncPanels() {
    el.classList.toggle("hideL", hidden.L); el.classList.toggle("hideR", hidden.R);
    syncCtl();
  }
  function syncCtl() {
    $('#nCtl [data-a="labels"]', el).classList.toggle("on", state.labels);
    $('#nCtl [data-a="focus"]', el).classList.toggle("on", hidden.L && hidden.R);
  }

  function show(prev) {
    if (!RI.scene) return;
    RI.scene.autoRotate(false);
    if (prev !== "network") { RI.scene.setMode(state.sceneMode); RI.scene.stationView(state.station); }
    render();
  }

  /* ---------------------------------------------------------------- rendering */
  function render(animate) {
    if (!el) return;
    const k = RI.key(), list = RI.modelsFor(); if (!list.includes(state.model)) state.model = "gwn";
    $$("#nRegion button", el).forEach(b => b.classList.toggle("on", b.dataset.v === state.region));
    $$("#nMode button", el).forEach(b => b.classList.toggle("on", b.dataset.v === state.mode));
    $$("#nH button", el).forEach(b => b.classList.toggle("on", +b.dataset.v === state.h));
    $$(".bchip", el).forEach(c => c.classList.toggle("on", c.dataset.b === state.basin));
    modeSeg.set(state.sceneMode);
    $("#nHField").style.display = state.mode === "soft" ? "none" : "";
    picker.sync();
    const [lo, hi] = RI.originRange(), day = $("#nDay", el);
    day.min = lo; day.max = hi; day.value = state.origin;
    day.style.setProperty("--p", ((state.origin - lo) / (hi - lo) * 100) + "%");
    $("#nDateLabel").textContent = state.mode === "soft" ? "Date" : "Forecast made on";
    $("#nDateText").textContent = RI.fmtDate(state.origin, { weekday: "short" });
    $("#nDayCount").textContent = `day ${state.origin - lo + 1} of ${hi - lo + 1}`;
    $("#nPlayIcon").innerHTML = state.playing ? '<path d="M6 4h4v16H6zM14 4h4v16h-4z"/>' : '<path d="M7 4v16l13-8z"/>';

    const best = Math.min(...list.map(m => RI.D.mae[k][m]));
    $("#nModels").innerHTML = list.map(m => `<div class="model ${m === state.model ? "on" : ""}" data-m="${m}"><span class="radio"></span>
      <div><div class="nm">${MODELS[m].name}${RI.D.mae[k][m] === best ? ' <span class="tag c">best</span>' : ""}</div><div class="ds">${MODELS[m].desc}</div></div>
      <div class="err">±<b class="num">${RI.D.mae[k][m].toFixed(3)}</b></div></div>`).join("");
    $$("#nModels .model", el).forEach(x => x.onclick = () => RI.set({ model: x.dataset.m }, ["model"]));

    const o = state.origin, s = state.station, f = (x, d = 1) => x == null ? "n/a" : x.toFixed(d);
    $("#nSensors").innerHTML = `
      <div class="sensor"><div class="k">Water temp</div><div class="v">${f(RI.sensor("temp", o, s))}<small>°C</small></div></div>
      <div class="sensor"><div class="k">Dissolved O₂</div><div class="v">${f(RI.sensor("do", o, s))}<small>mg/L</small></div></div>
      <div class="sensor"><div class="k">Conductance</div><div class="v">${f(RI.sensor("cond", o, s), 0)}<small>µS/cm</small></div></div>
      <div class="sensor" style="${state.mode === "soft" ? "opacity:.55" : ""}"><div class="k">pH (max) today</div><div class="v">${state.mode === "soft" ? '<span style="font-size:12px;color:var(--muted)">probe not used</span>' : f(RI.obsPH(o, s), 2)}</div></div>`;
    renderOutput(animate);
    renderCounts();
  }

  function renderOutput(animate) {
    const s = state.station, st = S[s], tgt = RI.target(), m = state.model, p = RI.pred(m, tgt, s), actual = RI.obsPH(tgt, s);
    const ivm = RI.ivModel(m), iv = RI.interval(ivm, tgt, s), stt = RI.statusOf(s);
    $("#nName").textContent = st.name;
    $("#nMeta").textContent = `${st.basin} basin · ${st.area ? st.area.toFixed(0) + " sq mi drainage" : "tidal river"}`;
    const big = $("#nBig"), setBig = v => big.innerHTML = (v == null ? "--" : v.toFixed(2)) + "<small>pH</small>";
    // the real value at once (never count through values no model predicted); a short fade marks the change
    setBig(p);
    if (animate && big.animate) big.animate([{ opacity: .35 }, { opacity: 1 }], { duration: 150, easing: "cubic-bezier(0.23, 1, 0.32, 1)" });
    const col = RI.phHex(p);
    $("#nDrop").style.background = `radial-gradient(circle at 35% 30%, #ffffffaa, ${col} 45%, ${col})`;
    $("#nDrop").style.boxShadow = `0 0 28px ${col}66`;
    $("#nCat").textContent = `${RI.phCategory(p)} · ${MODELS[m].short}` + (state.mode === "soft" ? " · no pH probe" : "");
    const last = RI.obsPH(state.origin, s);
    $("#nFacts").innerHTML = `
      <div class="fact"><div class="k">Station ID</div><div class="v">${st.site}<small>USGS</small></div></div>
      <div class="fact"><div class="k">River basin</div><div class="v" style="color:${RI.basinColor(st.basinKey)}">${st.basinKey}</div></div>
      <div class="fact"><div class="k">Latest observed</div><div class="v">${state.mode === "soft" ? "–" : RI.fmt(last)}<small>${state.mode === "soft" ? "not used" : "pH · " + RI.fmtDate(state.origin, { year: undefined })}</small></div></div>
      <div class="fact"><div class="k">Predicted</div><div class="v" style="color:${col}">${RI.fmt(p)}<small>pH · ${RI.fmtDate(tgt, { year: undefined })}</small></div></div>
      <div class="fact"><div class="k">Horizon</div><div class="v">${state.mode === "soft" ? "same day" : state.h + (state.h > 1 ? " days" : " day")}</div></div>
      <div class="fact"><div class="k">Observed later</div><div class="v">${RI.fmt(actual)}<small>${actual != null && p != null ? "error " + Math.abs(p - actual).toFixed(2) : "pH"}</small></div></div>
      <div class="fact w2"><div class="k">90 % interval · ACI-LW (${MODELS[ivm].short})</div><div class="v">${iv ? `${iv.lo.toFixed(2)} – ${iv.hi.toFixed(2)}<small>pH</small>` : "–"}</div>
        ${ivm !== m ? `<div class="src">Interval and alarm from ${MODELS[ivm].name}; the selected model has no conformal interval of its own.</div>` : ""}</div>`;
    const sv = $("#nSev");
    sv.className = "sev mt " + stt.level; sv.querySelector(".pip").innerHTML = RI.sevIcon(stt.level, 16);
    $("#nSevT").textContent = stt.sev ? stt.sev.name : "No data";
    $("#nSevW").textContent = stt.why;
    const x = ph => ((Math.max(6, Math.min(9, ph)) - 6) / 3 * 100).toFixed(2) + "%";
    $("#nGauge").innerHTML = `<div class="bar" style="background:${RI.phGradient()}"></div>
      <div class="band" style="left:${x(st.bandLo)};width:calc(${x(st.bandHi)} - ${x(st.bandLo)})"></div>
      ${iv && ivm === m ? `<div style="position:absolute;top:16px;height:5px;left:${x(iv.lo)};width:calc(${x(iv.hi)} - ${x(iv.lo)});background:rgba(255,255,255,.85);border-radius:3px"></div>` : ""}
      ${actual != null ? `<div class="mk" style="left:${x(actual)};background:#a5c2bd;opacity:.8"><i style="top:30px;color:#a5c2bd">actual</i></div>` : ""}
      ${p != null ? `<div class="mk" style="left:${x(p)};background:#fff;box-shadow:0 0 10px #fff"><i>forecast</i></div>` : ""}
      <div class="ticks"><span>6</span><span>6.5</span><span>7</span><span>7.5</span><span>8</span><span>8.5</span><span>9</span></div>`;
    renderChart(); renderCompare();
    $("#nNote").textContent = `Normal range at this station: ${st.bandLo.toFixed(1)}–${st.bandHi.toFixed(1)} pH (middle 95 % of its 2016–17 training values). Values are the daily maximum pH. ${RI.D.meta.note}`;
  }

  function renderChart() {
    const s = state.station, o = state.origin, h = RI.horizon(), m = state.model, svg = $("#nChart");
    const ivm = RI.ivModel(m), showBand = ivm === m;
    const d0 = Math.max(RI.H0, o - 29), d1 = Math.min(RI.TLAST, o + Math.max(h, 1) + 3), W = 340, Hh = 170, pad = { l: 30, r: 8, t: 10, b: 22 };
    const obs = [], fc = [], band = [];
    for (let d = d0; d <= d1; d++) {
      const y = RI.obsPH(d, s); if (y != null) obs.push([d, y]);
      const p = RI.pred(m, d, s); if (p != null && d <= o + h) fc.push([d, p]);
      if (showBand) { const r = RI.interval(m, d, s); if (r && d <= o + h) band.push([d, r.lo, r.hi]); }
    }
    const st = S[s], ys = [...obs.map(a => a[1]), ...fc.map(a => a[1]), ...band.flatMap(a => [a[1], a[2]]), st.bandLo, st.bandHi];
    let ymin = Math.min(...ys) - .08, ymax = Math.max(...ys) + .08; if (ymax - ymin < .5) { const c = (ymax + ymin) / 2; ymin = c - .25; ymax = c + .25; }
    const X = d => pad.l + (d - d0) / Math.max(1, d1 - d0) * (W - pad.l - pad.r), Y = v => pad.t + (1 - (v - ymin) / (ymax - ymin)) * (Hh - pad.t - pad.b);
    const path = pts => pts.map((p, i) => (i ? "L" : "M") + X(p[0]).toFixed(1) + " " + Y(p[1]).toFixed(1)).join(" ");
    let g = `<rect x="${pad.l}" y="${Y(st.bandHi)}" width="${W - pad.l - pad.r}" height="${Math.max(0, Y(st.bandLo) - Y(st.bandHi))}" fill="rgba(34,180,90,.07)" stroke="rgba(34,180,90,.25)" stroke-dasharray="3 3"/>`;
    const step = (ymax - ymin) > 1.2 ? .5 : (ymax - ymin) > .6 ? .2 : .1;
    for (let v = Math.ceil(ymin / step) * step; v <= ymax; v += step)
      g += `<line x1="${pad.l}" x2="${W - pad.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="rgba(255,255,255,.05)"/><text x="${pad.l - 5}" y="${Y(v) + 3.5}" fill="#5f7f7a" font-size="9" text-anchor="end">${v.toFixed(1)}</text>`;
    if (band.length) g += `<path d="${band.map((b, i) => (i ? "L" : "M") + X(b[0]) + " " + Y(b[2])).join(" ")} ${band.slice().reverse().map(b => "L" + X(b[0]) + " " + Y(b[1])).join(" ")} Z" fill="rgba(0,229,212,.16)"/>`;
    g += `<line x1="${X(o)}" x2="${X(o)}" y1="${pad.t}" y2="${Hh - pad.b}" stroke="rgba(255,255,255,.35)" stroke-dasharray="2 3"/><text x="${X(o) + 3}" y="${pad.t + 8}" fill="#8eaba6" font-size="9">today</text>`;
    if (fc.length) g += `<path d="${path(fc)}" fill="none" stroke="${MODELS[m].color}" stroke-width="2" stroke-linejoin="round"/>`;
    obs.forEach(([d, y]) => { const fut = d > o; g += `<circle cx="${X(d)}" cy="${Y(y)}" r="${fut ? 2.2 : 2.4}" fill="${fut ? "none" : "#e6f2f0"}" stroke="${fut ? "#8eaba6" : "none"}" stroke-width="1"/>`; });
    const p = RI.pred(m, o + h, s); if (p != null) g += `<circle cx="${X(o + h)}" cy="${Y(p)}" r="5.5" fill="${RI.phHex(p)}" stroke="#fff" stroke-width="2"/>`;
    [d0, Math.round((d0 + d1) / 2), d1].forEach((d, i) => g += `<text x="${X(d)}" y="${Hh - 6}" fill="#5f7f7a" font-size="9" text-anchor="${["start", "middle", "end"][i]}">${RI.fmtDate(d, { year: undefined })}</text>`);
    svg.innerHTML = g;
    $("#nChartLeg").textContent = showBand ? "dots observed · line forecast · band 90 %" : "dots observed · line forecast";
  }
  function renderCompare() {
    const k = RI.key(), list = RI.modelsFor(), max = Math.max(...list.map(m => RI.D.mae[k][m]));
    $("#nCmp").innerHTML = list.slice().sort((a, b) => RI.D.mae[k][a] - RI.D.mae[k][b]).map(m => `
      <div style="display:grid;grid-template-columns:112px 1fr 46px;gap:8px;align-items:center;font-size:11.5px;color:${m === state.model ? "var(--text)" : "var(--muted)"}">
        <span>${MODELS[m].short}</span><span style="height:6px;border-radius:4px;background:rgba(150,214,204,.08);overflow:hidden"><i style="display:block;height:100%;width:${(RI.D.mae[k][m] / max * 100).toFixed(1)}%;background:${MODELS[m].color};opacity:${m === state.model ? 1 : .55}"></i></span>
        <span class="num" style="text-align:right">${RI.D.mae[k][m].toFixed(3)}</span></div>`).join("");
  }
  function renderCounts() {
    const c = { healthy: 0, watch: 0, warning: 0, critical: 0 };
    S.forEach((st, s) => { if (state.basin && st.basinKey !== state.basin) return; const l = RI.statusOf(s).level; if (l in c) c[l]++; });
    $("#nCounts").innerHTML = RI.SEV.map(x => `<div class="nk" data-k="${x.id}" title="${x.desc}. Click to jump between these stations."><div class="v">${RI.sevIcon(x.id, 15)}<b class="num" style="color:${c[x.id] ? x.color : "var(--faint)"}">${c[x.id]}</b></div><div class="k">${x.name}</div></div>`).join("");
  }

  RI.views.network = {
    title: "River Network", crumb: "3D GIS · 37 USGS stations · 4 river basins", scene: true,
    init, show, onChange: why => render(why.includes("model") || why.includes("station")),
  };
})();
