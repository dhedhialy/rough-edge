(function (root) {
  function lineChart(el, seriesList) {
    if (!el || !root.LightweightCharts) return null;
    el.innerHTML = "";
    const chart = root.LightweightCharts.createChart(el, {
      layout: { background: { color: "#000000" }, textColor: "#cfcfcf", fontFamily: "Inter, sans-serif" },
      grid: { vertLines: { color: "#161616" }, horzLines: { color: "#161616" } },
      rightPriceScale: { borderColor: "#2a2a2a" },
      timeScale: { borderColor: "#2a2a2a" },
      crosshair: { vertLine: { color: "#666" }, horzLine: { color: "#666" } },
      width: el.clientWidth,
      height: el.clientHeight,
    });
    const colors = ["#ffffff", "#8d8d8d", "#d8d2c4", "#5c5c5c"];
    seriesList.forEach((series, i) => {
      const line = chart.addLineSeries({
        color: series.color || colors[i % colors.length],
        lineWidth: series.width || 2,
        priceLineVisible: false,
        lastValueVisible: false,
      });
      line.setData(series.data);
    });
    chart.timeScale().fitContent();
    const resize = () => chart.applyOptions({ width: el.clientWidth, height: el.clientHeight });
    window.addEventListener("resize", resize);
    return chart;
  }

  function toPoints(payload) {
    if (!payload || !payload.t) return [];
    return payload.t.map((t, i) => ({ time: t, value: payload.v[i] })).filter((p) => Number.isFinite(p.value));
  }

  root.RoughEdgeCharts = { lineChart, toPoints };
})(window);
