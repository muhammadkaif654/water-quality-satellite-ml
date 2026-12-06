/* =====================================================================
   Router, top bar, notifications. Views register in RI.views[name] = {title, crumb, scene, init, show, onChange}.
   Each view is built the first time it is opened (lazy), so charts are not rendered off-screen.
   ===================================================================== */
(function () {
  const RI = window.RI, { $, $$, S, state, D } = RI;
  const ORDER = ["overview", "network", "forecast", "models", "uncertainty", "warnings", "soft", "external", "research"];
  const built = new Set();

  function show(name, push = true) {
    if (!RI.views[name]) name = "overview";
    const v = RI.views[name], prev = state.view;
    state.view = name;
    document.body.className = document.body.className.replace(/\bv-\w+/g, "").trim() + " v-" + name;
    $$(".view").forEach(el => el.classList.toggle("on", el.id === "v-" + name));
    $$(".nav-i").forEach(b => b.classList.toggle("on", b.dataset.view === name));
    $("#vTitle").textContent = v.title; $("#vCrumb").textContent = v.crumb || "";
    if (!built.has(name)) { built.add(name); v.init($("#v-" + name)); }
    if (RI.scene) { RI.scene.setActive(!!v.scene); RI.scene.setZoom(true); RI.scene.autoRotate(false); RI.scene.setShift(0); }
    v.show && v.show(prev);
    if (push && location.hash !== "#" + name) history.replaceState(null, "", "#" + name);
    setTimeout(RI.charts.resizeAll, 60);
  }
  RI.show = show;

  /* ---------- top bar ---------- */
  function initTop() {
    $("#dataChip").innerHTML = `Data export <b>${D.meta.exported || "–"}</b>`;
    const bs = $("#basinSel");
    Object.entries(RI.BASINS).forEach(([b, x]) => bs.insertAdjacentHTML("beforeend", `<option value="${b}">${b} (${x.note})</option>`));
    bs.onchange = () => {
      const b = bs.value || null;
      const patch = { basin: b };
      if (b && S[state.station].basinKey !== b) patch.station = S.findIndex(s => s.basinKey === b);
      RI.set(patch, ["basin", "station"]);
      RI.scene && RI.scene.setBasin();
    };
    const ds = $("#dateSel");
    const syncDate = () => {
      const [lo, hi] = RI.originRange();
      ds.min = RI.dateOf(lo); ds.max = RI.dateOf(hi); ds.value = RI.dateOf(state.origin);
    };
    ds.onchange = () => { const d = RI.dayOf(ds.value); if (d != null) RI.set({ origin: d }, ["origin"]); else syncDate(); };
    RI.on("change", syncDate); syncDate();
    RI.on("change", why => { if (why.includes("basin")) bs.value = state.basin || ""; });

    $("#collapse").onclick = () => { document.body.classList.toggle("collapsed"); setTimeout(RI.charts.resizeAll, 280); };
    $$(".nav-i").forEach(b => b.onclick = () => show(b.dataset.view));

    // notifications: stations whose conformal abnormal-pH probability raises an alarm (p >= 0.25) on the replay day
    const np = $("#notif");
    $("#btnNotif").onclick = e => { e.stopPropagation(); np.classList.toggle("show"); renderNotif(); };
    document.addEventListener("click", e => { if (!np.contains(e.target)) np.classList.remove("show"); });
    RI.on("change", renderNotif); renderNotif();
  }
  function alarms() {
    return S.map((st, s) => ({ s, ...RI.statusOf(s, "gwnA") }))
      .filter(a => a.p != null && a.p >= .25 && (!state.basin || S[a.s].basinKey === state.basin))
      .sort((a, b) => b.p - a.p);
  }
  function renderNotif() {
    const list = alarms(), n = $("#notifN");
    n.textContent = list.length; n.style.display = list.length ? "" : "none";
    const np = $("#notif"); if (!np.classList.contains("show")) return;
    const k = RI.key();
    np.innerHTML = `<h4>Raised alarms</h4><div class="sub">${RI.fmtDate(RI.target())} · ${k === "h0" ? "soft sensor" : state.h + "-day forecast"} · Graph WaveNet conformal probability ≥ 0.25 (the paper's alarm threshold). Replayed from the 2017 test period.</div>` +
      (list.length ? list.map(a => `<div class="ntf" data-s="${a.s}"><i style="background:${a.sev.color};box-shadow:0 0 8px ${a.sev.color}"></i>
        <div><div class="a">${RI.esc(S[a.s].name)}</div><div class="b">${a.sev.name} · ${S[a.s].basinKey} basin · USGS ${S[a.s].site}</div></div>
        <div class="p" style="color:${a.sev.color}">${Math.round(a.p * 100)}%</div></div>`).join("")
        : `<div class="note">No station reaches the alarm threshold on this day.</div>`);
    $$(".ntf", np).forEach(el => el.onclick = () => { RI.set({ station: +el.dataset.s }, ["station"]); np.classList.remove("show"); show("warnings"); });
  }

  /* ---------- command palette (Ctrl+K) ---------- */
  const TITLES = { overview: "Overview", network: "River Network", forecast: "Forecasting", models: "Model Laboratory", uncertainty: "Uncertainty",
    warnings: "Early Warnings", soft: "Soft Sensor", external: "External Validation", research: "Research & Methods" };
  const navIcon = v => { const i = document.querySelector(`.nav-i[data-view="${v}"] svg`); return i ? i.outerHTML : ""; };
  const ICO = {
    st: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="10" r="3"/><path d="M12 21s-7-6.2-7-11a7 7 0 0 1 14 0c0 4.8-7 11-7 11z"/></svg>',
    act: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M13 2 4 14h7l-1 8 9-12h-7z"/></svg>',
  };
  function netMode(m) { return () => { show("network"); setTimeout(() => { const b = document.querySelector(`#nModes button[data-v="${m}"]`); b && b.click(); }, 30); }; }
  function items() {
    const L = [];
    ORDER.forEach(v => L.push({ g: "Pages", t: TITLES[v], d: RI.views[v] ? RI.views[v].crumb : "", ic: navIcon(v), run: () => show(v) }));
    S.forEach((st, s) => L.push({ g: "Stations", t: st.name, d: `USGS ${st.site} · ${st.basinKey} basin`, ic: ICO.st, dot: RI.basinColor(st.basinKey),
      sev: RI.statusOf(s), run: () => { RI.set({ station: s }, ["station"]); show("network"); RI.scene && setTimeout(() => RI.scene.stationView(s), 40); } }));
    Object.entries(RI.BASINS).forEach(([b, x]) => L.push({ g: "Basins", t: `${b} basin`, d: `Show only this basin · ${x.note}`, ic: ICO.st, dot: x.color,
      run: () => { const patch = { basin: b }; if (S[state.station].basinKey !== b) patch.station = S.findIndex(q => q.basinKey === b); RI.set(patch, ["basin", "station"]); RI.scene && RI.scene.setBasin(); } }));
    L.push({ g: "Basins", t: "All four basins", d: "Clear the basin filter", ic: ICO.st, run: () => { RI.set({ basin: null }, ["basin"]); RI.scene && RI.scene.setBasin(); } });
    [["terrain", "3D terrain view"], ["map", "2D map view"], ["graph", "Basin graph view"], ["flow", "Flow network view"]].forEach(([m, t]) =>
      L.push({ g: "Actions", t, d: "River Network map mode", ic: ICO.act, run: netMode(m) }));
    [1, 3, 7].forEach(h => L.push({ g: "Actions", t: `Forecast ${h} day${h > 1 ? "s" : ""} ahead`, d: "Set the forecast horizon", ic: ICO.act, run: () => RI.set({ h, mode: "forecast" }, ["h", "mode"]) }));
    L.push({ g: "Actions", t: "Soft sensor (no pH probe)", d: "Estimate today's pH from the other sensors", ic: ICO.act, run: () => RI.set({ mode: "soft" }, ["mode"]) });
    L.push({ g: "Actions", t: state.playing ? "Pause the replay" : "Play the replay", d: "Step through the 2017 test period day by day", ic: ICO.act, run: () => { show("network"); RI.set({ playing: !state.playing }, ["playing"]); } });
    L.push({ g: "Actions", t: "Keyboard shortcuts", d: "Every shortcut in one list", ic: ICO.act, run: () => openHelp() });
    return L;
  }
  const cmd = $("#cmdk"), cin = $("#cmdIn"), cres = $("#cmdRes");
  let list = [], act = 0, lastFocus = null;
  function score(it, q) {
    if (!q) return it.g === "Stations" ? 0 : 1;          // empty query: pages and actions first
    const t = it.t.toLowerCase(), d = (it.d || "").toLowerCase(), words = q.split(/\s+/).filter(Boolean);
    if (!words.every(w => t.includes(w) || d.includes(w))) return -1;
    return (t.startsWith(q) ? 4 : 0) + (t.includes(q) ? 2 : 0) + words.filter(w => t.includes(w)).length * .5;
  }
  function renderCmd() {
    const q = cin.value.trim().toLowerCase();
    list = items().map(it => ({ it, sc: score(it, q) })).filter(x => x.sc >= (q ? 0 : 1) || (q && x.sc >= 0)).sort((a, b) => b.sc - a.sc).slice(0, q ? 40 : 30).map(x => x.it);
    const order = ["Pages", "Stations", "Basins", "Actions"]; list.sort((a, b) => order.indexOf(a.g) - order.indexOf(b.g));
    act = Math.min(act, Math.max(0, list.length - 1));
    let g = "", h = "";
    list.forEach((it, i) => {
      if (it.g !== g) { g = it.g; h += `<div class="cg">${g}</div>`; }
      const sev = it.sev && it.sev.sev && it.sev.level !== "healthy" ? `<span class="csev" style="color:${it.sev.sev.color}">${RI.sevIcon(it.sev.level, 12)}${it.sev.sev.name}</span>` : "";
      h += `<div class="ci${i === act ? " on" : ""}" role="option" aria-selected="${i === act}" data-i="${i}"><span class="cic"${it.dot ? ` style="color:${it.dot}"` : ""}>${it.ic}</span>
        <span class="ct">${RI.esc(it.t)}<small>${RI.esc(it.d || "")}</small></span>${sev}<span class="cret">↵</span></div>`;
    });
    cres.innerHTML = h || `<div class="cempty">Nothing matches “${RI.esc(cin.value)}”. Try a station name, a USGS number or a page.</div>`;
    const on = cres.querySelector(".ci.on"); on && on.scrollIntoView({ block: "nearest" });
  }
  function openCmd() { closeHelp(); lastFocus = document.activeElement; cmd.classList.add("show"); cin.value = ""; act = 0; renderCmd(); cin.focus(); }
  function closeCmd() { if (!cmd.classList.contains("show")) return; cmd.classList.remove("show"); lastFocus && lastFocus.focus && lastFocus.focus(); }
  function runCmd(i) { const it = list[i]; if (!it) return; closeCmd(); it.run(); }
  cin.addEventListener("input", () => { act = 0; renderCmd(); });
  cin.addEventListener("keydown", e => {
    if (e.key === "ArrowDown") { e.preventDefault(); act = (act + 1) % Math.max(1, list.length); renderCmd(); }
    else if (e.key === "ArrowUp") { e.preventDefault(); act = (act - 1 + list.length) % Math.max(1, list.length); renderCmd(); }
    else if (e.key === "Enter") { e.preventDefault(); runCmd(act); }
    else if (e.key === "Escape") { e.preventDefault(); closeCmd(); }
  });
  cres.addEventListener("click", e => { const r = e.target.closest(".ci"); if (r) runCmd(+r.dataset.i); });
  cres.addEventListener("mousemove", e => { const r = e.target.closest(".ci"); if (r && +r.dataset.i !== act) { act = +r.dataset.i; cres.querySelectorAll(".ci").forEach(x => x.classList.toggle("on", +x.dataset.i === act)); } });
  cmd.addEventListener("mousedown", e => { if (e.target === cmd) closeCmd(); });
  $("#btnCmd").onclick = openCmd;
  const help = $("#help");
  function openHelp() { closeCmd(); help.classList.add("show"); }
  function closeHelp() { help.classList.remove("show"); }
  help.addEventListener("mousedown", e => { if (e.target === help || e.target.closest("[data-close]")) closeHelp(); });
  addEventListener("keydown", e => {
    const typing = ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName);
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") { e.preventDefault(); cmd.classList.contains("show") ? closeCmd() : openCmd(); return; }
    if (typing) return;
    if (e.key === "/") { e.preventDefault(); openCmd(); }
    else if (e.key === "?") { e.preventDefault(); help.classList.contains("show") ? closeHelp() : openHelp(); }
    else if (e.key === "Escape") closeHelp();
  }, true);

  /* ---------- keyboard ---------- */
  addEventListener("keydown", e => {
    if (["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;
    if (state.view !== "network" && state.view !== "forecast") return;
    if (document.querySelector(".overlay.show")) return;
    if (e.key === "ArrowRight") RI.set({ origin: state.origin + 1 }, ["origin"]);
    else if (e.key === "ArrowLeft") RI.set({ origin: state.origin - 1 }, ["origin"]);
    else if (e.key === " " && state.view === "network") { e.preventDefault(); RI.set({ playing: !state.playing }, ["playing"]); }
    else if (e.key === "Escape") { $$(".card.full .expand").forEach(b => b.click()); }
  });

  /* ---------- views get changes only while they are visible (others refresh on show) ---------- */
  RI.on("change", why => { const v = RI.views[state.view]; v && v.onChange && built.has(state.view) && v.onChange(why); });

  document.addEventListener("DOMContentLoaded", () => {
    initTop();
    if (!RI.scene) {
      $("#loadText").textContent = "3D scene unavailable (Three.js could not load). The dashboard still works.";
      document.body.classList.add("scene-off");
    }
    const start = location.hash.slice(1);
    show(ORDER.includes(start) ? start : "overview", false);
    setTimeout(() => $("#loader").classList.add("hide"), 500);
  });
  addEventListener("hashchange", () => { const h = location.hash.slice(1); if (ORDER.includes(h) && h !== state.view) show(h, false); });
})();
