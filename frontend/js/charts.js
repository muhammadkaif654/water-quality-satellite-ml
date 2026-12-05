/* =====================================================================
   Chart helpers: one ECharts theme for the whole platform, resize handling and common axes.
   ===================================================================== */
(function () {
  const RI = window.RI;
  const C = { text: "#c2d8d4", muted: "#8eaba6", faint: "#5f7f7a", line: "rgba(150,214,204,.12)", grid: "rgba(150,214,204,.07)" };
  const ok = typeof echarts !== "undefined";
  if (ok) echarts.registerTheme("ri", {
    color: ["#00e5d4", "#a78bfa", "#94a3b8", "#f9a8d4", "#93c5fd", "#22b45a", "#f2d02c", "#d42f4f"],
    backgroundColor: "transparent",
    // first render grows in once; updates (arrow-key day steps, toggles) are instant
    animation: !RI.reducedMotion, animationDuration: 500, animationEasing: "cubicOut", animationDurationUpdate: 0,
    textStyle: { fontFamily: "Inter, system-ui, sans-serif", color: C.text },
    title: { textStyle: { color: C.text } },
    legend: { textStyle: { color: C.muted, fontSize: 11.5 }, icon: "roundRect", itemWidth: 12, itemHeight: 8, itemGap: 14, inactiveColor: "#2f4744" },
    tooltip: {
      backgroundColor: "rgba(9,30,28,.96)", borderColor: "rgba(150,214,204,.25)", borderWidth: 1, padding: [9, 12],
      textStyle: { color: "#e6f2f0", fontSize: 12 }, extraCssText: "border-radius:10px;box-shadow:0 12px 30px rgba(0,0,0,.45);",
    },
    categoryAxis: { axisLine: { lineStyle: { color: C.line } }, axisTick: { show: false }, axisLabel: { color: C.muted, fontSize: 11 }, splitLine: { show: false },
      nameTextStyle: { color: C.faint, fontSize: 11 } },
    valueAxis: { axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: C.muted, fontSize: 11 }, splitLine: { lineStyle: { color: C.grid } },
      nameTextStyle: { color: C.faint, fontSize: 11 } },
    timeAxis: { axisLine: { lineStyle: { color: C.line } }, axisLabel: { color: C.muted, fontSize: 11 }, splitLine: { show: false } },
    dataZoom: { textStyle: { color: C.muted }, borderColor: C.line, fillerColor: "rgba(0,229,212,.12)", handleStyle: { color: "#00e5d4" },
      dataBackground: { lineStyle: { color: "#2f4744" }, areaStyle: { color: "rgba(150,214,204,.06)" } } },
  });

  const all = new Set();
  function make(el) {
    if (!ok) { el.innerHTML = `<div class="note">Charts need an internet connection the first time (ECharts loads from a CDN).</div>`; return null; }
    const c = echarts.init(el, "ri", { renderer: "canvas" });
    all.add(c);
    new ResizeObserver(() => c.resize()).observe(el);
    return c;
  }
  const resizeAll = () => all.forEach(c => { try { c.resize(); } catch (e) { /* disposed */ } });

  const axisPct = (name) => ({ type: "value", name, nameLocation: "middle", nameGap: 44, axisLabel: { formatter: v => v + "%" } });
  const tipRow = (color, name, value) =>
    `<div style="display:flex;gap:10px;align-items:center;justify-content:space-between"><span><i style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${color};margin-right:6px"></i>${name}</span><b style="font-family:Space Grotesk">${value}</b></div>`;

  RI.charts = { make, resizeAll, axisPct, tipRow, C };
})();
