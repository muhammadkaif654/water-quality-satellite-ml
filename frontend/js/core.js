/* =====================================================================
   RIVER INTELLIGENCE: shared core (data access, state, colours, severity, helpers).
   Everything reads window.APP_DATA, written by `python -m src.phase2.export_frontend`
   from the project's real result files. Nothing here invents a number.
   ===================================================================== */
(function () {
  const D = window.APP_DATA;
  const N = D.meta.N, T0 = D.meta.T0, H0 = D.meta.histStart, NT = D.meta.nTest, TLAST = T0 + NT - 1;
  const PH = D.meta.phScale;                      // dataset value * 10.8 = pH units
  const S = D.stations;
  const R = D.results;

  /* ---------------------------------------------------------------- events */
  const handlers = {};
  const on = (ev, fn) => (handlers[ev] ||= []).push(fn);
  const emit = (ev, x) => (handlers[ev] || []).forEach(fn => { try { fn(x); } catch (e) { console.error(e); } });

  /* ---------------------------------------------------------------- state */
  const peach = S.findIndex(s => /Peachtree Creek At Atlanta/i.test(s.name));
  const state = {
    view: "overview", station: peach >= 0 ? peach : 20, region: "atlanta", mode: "forecast", h: 1,
    model: "gwn", origin: T0 + 60, basin: null, playing: false, labels: true, sceneMode: "terrain",
  };
  function set(patch, why) {
    Object.assign(state, patch);
    if (state.station != null) state.region = S[state.station].region;
    clampOrigin();
    emit("change", why || Object.keys(patch));
  }
  const key = (mode = state.mode, h = state.h) => mode === "soft" ? "h0" : "h" + h;
  const horizon = () => state.mode === "soft" ? 0 : state.h;
  const target = () => state.origin + horizon();
  function originRange(mode = state.mode, h = state.h) {
    return mode === "soft" ? [T0, TLAST] : [T0 - 1, TLAST - h];
  }
  function clampOrigin() {
    const [lo, hi] = originRange();
    state.origin = Math.max(lo, Math.min(hi, state.origin));
  }

  /* ---------------------------------------------------------------- data access (pH units) */
  const v100 = x => (x == null ? null : x / 100);
  function obsPH(day, s) { if (day < H0 || day > TLAST) return null; return v100(D.obs[(day - H0) * N + s]); }
  function sensor(name, day, s) { if (day < H0 || day > TLAST) return null; const x = D.sensors[name][(day - H0) * N + s]; return x == null ? null : x / 10; }
  function pred(m, tgt, s, k = key()) { const a = D.preds[k][m]; if (!a || tgt < T0 || tgt > TLAST) return null; return v100(a[(tgt - T0) * N + s]); }
  /** Conformal intervals and abnormal-pH probability. Available for "lgbm" and "gwnA". */
  function interval(m, tgt, s, k = key()) {
    const r = D.ranges[k][m]; if (!r || tgt < T0 || tgt > TLAST) return null;
    const i = (tgt - T0) * N + s;
    if (r.lo[i] == null) return null;
    return { lo: v100(r.lo[i]), hi: v100(r.hi[i]), slo: v100(r.slo[i]), shi: v100(r.shi[i]),
             p: r.p_event[i] == null ? null : r.p_event[i] / 100, model: m };
  }
  /** The interval/probability model that goes with a point model: LightGBM's own, otherwise Graph WaveNet's. */
  const ivModel = m => (m === "lgbm" ? "lgbm" : "gwnA");
  const isAbnormal = (ph, s) => ph != null && (ph < S[s].bandLo || ph > S[s].bandHi);
  const dateOf = d => D.meta.dates[d - H0];
  const dayOf = iso => { const i = D.meta.dates.indexOf(iso); return i < 0 ? null : i + H0; };

  /* ---------------------------------------------------------------- severity */
  // Severity comes from the conformal abnormal-pH probability. The paper raises an alarm at p >= 0.25.
  const SEV = [
    { id: "healthy", name: "Healthy", lo: 0, hi: .10, color: "#22b45a", desc: "p < 0.10" },
    { id: "watch", name: "Watch", lo: .10, hi: .25, color: "#f2d02c", desc: "0.10 ≤ p < 0.25" },
    { id: "warning", name: "Warning", lo: .25, hi: .50, color: "#f5792a", desc: "0.25 ≤ p < 0.50 · alarm" },
    { id: "critical", name: "Critical", lo: .50, hi: 1.01, color: "#d42f4f", desc: "p ≥ 0.50 · alarm" },
  ];
  const sevOfP = p => p == null ? null : SEV.find(x => p >= x.lo && p < x.hi) || SEV[3];
  // Each level has its own shape too, so the scale never relies on colour alone:
  // healthy = circle + tick, watch = circle + eye dot, warning = triangle + !, critical = octagon + !
  const SEV_ICON = {
    healthy: c => `<circle cx="12" cy="12" r="10" fill="${c}"/><path d="M7.5 12.5l3 3 6-6.5" stroke="#04130f" stroke-width="2.4" fill="none" stroke-linecap="round" stroke-linejoin="round"/>`,
    watch: c => `<circle cx="12" cy="12" r="10" fill="${c}"/><circle cx="12" cy="12" r="3.4" fill="#04130f"/>`,
    warning: c => `<path d="M12 2.5l10.5 18.5H1.5z" fill="${c}" stroke="${c}" stroke-width="1.5" stroke-linejoin="round"/><path d="M12 9v5.5" stroke="#04130f" stroke-width="2.4" stroke-linecap="round"/><circle cx="12" cy="18" r="1.4" fill="#04130f"/>`,
    critical: c => `<path d="M8 2h8l6 6v8l-6 6H8l-6-6V8z" fill="${c}"/><path d="M12 6.5v7" stroke="#fff" stroke-width="2.4" stroke-linecap="round"/><circle cx="12" cy="17.2" r="1.4" fill="#fff"/>`,
    none: () => `<circle cx="12" cy="12" r="9" fill="none" stroke="#5f7f7a" stroke-width="2" stroke-dasharray="3 3"/>`,
  };
  const sevIcon = (id, size = 14) => { const x = SEV.find(v => v.id === id); return `<svg class="sevi" width="${size}" height="${size}" viewBox="0 0 24 24" aria-hidden="true">${(SEV_ICON[id] || SEV_ICON.none)(x ? x.color : "")}</svg>`; };
  function statusOf(s, m = state.model, tgt = target(), k = key()) {
    const iv = interval(ivModel(m), tgt, s, k), sev = sevOfP(iv && iv.p);
    if (!sev) return { level: "none", sev: null, p: null, why: "no probability for this day" };
    return { level: sev.id, sev, p: iv.p, why: `${Math.round(iv.p * 100)} % chance of abnormal pH`, src: iv.model };
  }

  /* ---------------------------------------------------------------- colours */
  // Diverging pH scale: acidic (rose) <- calm water teal around neutral pH 7-7.5 -> alkaline (blue, then indigo).
  // Normal rivers read as water in the team palette; unusual pH stands out at either end.
  const STOPS = [[6.0, "#f0508c"], [6.5, "#c98aa4"], [7.0, "#3fae9f"], [7.5, "#3aa5b8"], [8.0, "#3f9be6"], [8.5, "#3d7ff0"], [9.0, "#5a62e8"]];
  const hex2rgb = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
  const rgb2hex = c => "#" + c.map(v => Math.round(v).toString(16).padStart(2, "0")).join("");
  function phHex(ph) {
    if (ph == null) return "#4d625f";
    if (ph <= STOPS[0][0]) return STOPS[0][1];
    for (let i = 1; i < STOPS.length; i++) if (ph <= STOPS[i][0]) {
      const [a, ca] = STOPS[i - 1], [b, cb] = STOPS[i], t = (ph - a) / (b - a), A = hex2rgb(ca), B = hex2rgb(cb);
      return rgb2hex(A.map((x, j) => x + (B[j] - x) * t));
    }
    return STOPS[STOPS.length - 1][1];
  }
  const phGradient = () => `linear-gradient(90deg,${STOPS.map(([p, c]) => `${c} ${((p - 6) / 3 * 100).toFixed(1)}%`).join(",")})`;
  const phCategory = ph => ph == null ? "no data" : ph < 6.5 ? "Acidic" : ph < 7.5 ? "Near neutral" : ph < 8.5 ? "Slightly alkaline" : "Alkaline";
  const BASINS = {
    Savannah: { color: "#2f86ea", note: "8 tidal stations" }, Ogeechee: { color: "#e5527a", note: "1 station" },
    Altamaha: { color: "#b8961a", note: "14 stations" }, Apalachicola: { color: "#b8a6ee", note: "14 stations" },
  };
  const basinColor = b => (BASINS[b] || {}).color || "#8eaba6";
  const MODELS = {
    gwn: { name: "Graph WaveNet · basin graph", short: "GWN basin", desc: "Main model: past days + stations in the same river basin", color: "#00e5d4" },
    gwnA: { name: "Graph WaveNet · adaptive graph", short: "GWN adaptive", desc: "Learned station graph; carries ACI-LW intervals and warnings", color: "#b2eee5" },
    lgbm: { name: "LightGBM + ACI-LW", short: "LightGBM", desc: "Tuned gradient-boosted trees with adaptive conformal range", color: "#a78bfa" },
    chronos: { name: "Chronos-Bolt (small)", short: "Chronos", desc: "Pre-trained foundation model, zero-shot", color: "#93c5fd" },
    chen: { name: "Base-paper ensemble", short: "Chen ensemble", desc: "SVR + GPR + RF (Chen et al. 2026)", color: "#f9a8d4" },
    persist: { name: "Persistence", short: "Persistence", desc: "Tomorrow = today (simple baseline)", color: "#94a3b8" },
  };
  const modelsFor = (mode = state.mode) => mode === "soft" ? ["gwn", "gwnA", "lgbm", "chen"] : ["gwn", "gwnA", "lgbm", "chronos", "chen", "persist"];

  /* ---------------------------------------------------------------- formatting */
  const fmt = (x, d = 2) => x == null || !isFinite(x) ? "–" : (+x).toFixed(d);
  const pct = (x, d = 1) => x == null || !isFinite(x) ? "–" : (x > 0 ? "+" : "") + (+x).toFixed(d) + "%";
  const fmtDate = (d, o = {}) => { const iso = dateOf(d); return iso ? new Date(iso + "T12:00:00").toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", ...o }) : "–"; };
  const taskOf = k => ({ h0: "C_soft", h1: "B_h1", h3: "B_h3", h7: "B_h7" })[k];
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => [...el.querySelectorAll(s)];

  /* ---------------------------------------------------------------- counters */
  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
  function countUp(el, to, { dur = 1200, dec = 0, prefix = "", suffix = "" } = {}) {
    if (reducedMotion) { el.textContent = prefix + to.toLocaleString("en-US", { minimumFractionDigits: dec, maximumFractionDigits: dec }) + suffix; return; }
    const t0 = performance.now(), ease = t => 1 - Math.pow(1 - t, 3);
    const step = now => {
      const t = Math.min(1, (now - t0) / dur);
      el.textContent = prefix + (to * ease(t)).toLocaleString("en-US", { minimumFractionDigits: dec, maximumFractionDigits: dec }) + suffix;
      if (t < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }

  /* ---------------------------------------------------------------- station search */
  function stationPicker(host, { onPick, filter } = {}) {
    host.classList.add("search");
    host.innerHTML = `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/></svg>
      <input type="text" placeholder="Search 37 stations, basin or USGS id" aria-label="Search stations"><div class="dd" role="listbox"></div>`;
    const input = $("input", host), dd = $(".dd", host);
    let act = 0, list = [];
    const show = () => {
      const q = input.value.trim().toLowerCase();
      list = S.map((st, s) => s).filter(s => (!filter || filter(s)) &&
        (!q || S[s].name.toLowerCase().includes(q) || S[s].site.includes(q) || S[s].basinKey.toLowerCase().includes(q)));
      const groups = {};
      list.forEach(s => (groups[S[s].basinKey] ||= []).push(s));
      list = [];
      dd.innerHTML = Object.entries(groups).map(([b, arr]) => `<div class="h">${b} basin</div>` + arr.sort((a, c) => S[a].name.localeCompare(S[c].name)).map(s => {
        list.push(s);
        return `<div class="o" data-s="${s}" role="option"><i style="background:${basinColor(b)}"></i>${esc(S[s].name)}<small>${S[s].site}</small></div>`;
      }).join("")).join("") || `<div class="h">No station matches</div>`;
      act = Math.min(act, list.length - 1);
      $$(".o", dd).forEach((o, i) => o.classList.toggle("act", i === act));
    };
    const pick = s => { host.classList.remove("open"); input.value = S[s].name; input.blur(); onPick && onPick(s); };
    input.addEventListener("focus", () => { input.select(); act = 0; show(); host.classList.add("open"); });
    input.addEventListener("input", () => { act = 0; show(); });
    input.addEventListener("keydown", e => {
      if (e.key === "ArrowDown") { act = Math.min(list.length - 1, act + 1); show(); e.preventDefault(); }
      else if (e.key === "ArrowUp") { act = Math.max(0, act - 1); show(); e.preventDefault(); }
      else if (e.key === "Enter" && list[act] != null) pick(list[act]);
      else if (e.key === "Escape") { host.classList.remove("open"); input.blur(); }
      e.stopPropagation();
    });
    dd.addEventListener("mousedown", e => { const o = e.target.closest(".o"); if (o) { e.preventDefault(); pick(+o.dataset.s); } });
    input.addEventListener("blur", () => setTimeout(() => { host.classList.remove("open"); input.value = S[state.station].name; }, 120));
    const sync = () => { if (document.activeElement !== input) input.value = S[state.station].name; };
    sync();
    return { sync };
  }

  /* ---------------------------------------------------------------- segmented controls */
  function seg(host, items, value, onPick) {
    host.classList.add("seg");
    host.innerHTML = items.map(([v, label]) => `<button data-v="${v}" class="${v == value ? "on" : ""}">${label}</button>`).join("");
    host.onclick = e => { const b = e.target.closest("button"); if (!b) return; $$("button", host).forEach(x => x.classList.toggle("on", x === b)); onPick(b.dataset.v); };
    return { set: v => $$("button", host).forEach(x => x.classList.toggle("on", x.dataset.v == v)) };
  }

  /* ---------------------------------------------------------------- expandable chart cards */
  function makeExpandable(card, chartsInside) {
    const b = document.createElement("button");
    b.className = "expand"; b.title = "Expand"; b.setAttribute("aria-label", "Expand chart");
    b.innerHTML = `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7"/></svg>`;
    card.appendChild(b);
    b.onclick = () => {
      const full = !card.classList.contains("full");
      card.classList.toggle("full", full); $("#scrim").classList.toggle("show", full);
      $("#scrim").onclick = () => b.click();
      setTimeout(() => (chartsInside() || []).forEach(c => c && c.resize()), 30);
    };
  }

  /* ---------------------------------------------------------------- footer */
  const footerHTML = () => `
    <footer class="footer"><div class="in">
      <div><div class="bt">RIVER <span>INTELLIGENCE</span></div><div style="margin-top:6px">AI-Powered River Water Quality Forecasting</div>
        <div style="margin-top:10px">Research prototype built on 37 U.S. Geological Survey monitoring stations in Georgia, USA.</div></div>
      <div><h5>Academic project</h5>AI 3002 — Machine Learning Semester Project<br>Group 31 | FAST-NUCES Islamabad</div>
      <div><h5>Researchers</h5>Humna Wasim Janjua<br>Muhammad Kaif</div>
      <div><h5>Code and data</h5><a href="https://github.com/muhammadkaif654/water-quality-satellite-ml" target="_blank" rel="noopener">github.com/muhammadkaif654/water-quality-satellite-ml</a><br>Data: UCI Water Quality Prediction benchmark, USGS Water Data for the Nation</div>
    </div><div class="bottom"><span>All numbers come from the project's result files (results/phase2). Model outputs are replayed from the 2017 test period and the 2018–2026 external validation; this is not a live feed.</span><span>pH is the daily maximum; dataset values × ${PH} = pH units.</span></div></footer>`;

  /* ---------------------------------------------------------------- results helpers */
  const rows = (table, f = () => true) => (R[table] || []).filter(f);
  const one = (table, f) => rows(table, f)[0] || null;

  window.RI = {
    D, S, R, N, T0, H0, NT, TLAST, PH, state, set, on, emit, key, horizon, target, originRange, clampOrigin,
    obsPH, sensor, pred, interval, ivModel, isAbnormal, dateOf, dayOf, SEV, sevOfP, statusOf,
    phHex, phGradient, phCategory, BASINS, basinColor, MODELS, modelsFor, sevIcon,
    fmt, pct, fmtDate, taskOf, esc, $, $$, countUp, stationPicker, seg, makeExpandable, footerHTML, rows, one,
    reducedMotion, views: {}, scene: null,
  };
})();
