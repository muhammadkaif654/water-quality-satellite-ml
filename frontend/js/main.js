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

  /* ---------- keyboard ---------- */
  addEventListener("keydown", e => {
    if (["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;
    if (state.view !== "network" && state.view !== "forecast") return;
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
