(function (root) {
  function sizeOf(el) {
    const width = Math.max(el.clientWidth || el.parentElement?.clientWidth || 0, 280);
    const height = Math.max(el.clientHeight || 0, 220);
    return { width, height };
  }

  function lineChart(el, seriesList, options) {
    if (!el || !root.LightweightCharts) return null;
    if (el._chart) {
      el._chart.remove();
      el._chart = null;
    }
    el.innerHTML = "";
    const size = sizeOf(el);
    const chart = root.LightweightCharts.createChart(el, {
      layout: { background: { color: "#000000" }, textColor: "#cfcfcf", fontFamily: "Inter, sans-serif" },
      grid: { vertLines: { color: "#161616" }, horzLines: { color: "#161616" } },
      rightPriceScale: { borderColor: "#2a2a2a" },
      timeScale: { borderColor: "#2a2a2a", rightOffset: 2, minBarSpacing: 0.001 },
      crosshair: { vertLine: { color: "#888", labelBackgroundColor: "#222" }, horzLine: { color: "#888", labelBackgroundColor: "#222" } },
      handleScroll: { mouseWheel: true, pressedMouseMove: true, horzTouchDrag: true, vertTouchDrag: false },
      handleScale: { axisPressedMouseMove: true, mouseWheel: true, pinch: true },
      width: size.width,
      height: size.height,
    });
    const colors = ["#ffffff", "#8d8d8d", "#d8d2c4", "#5c5c5c"];
    const lines = seriesList.map((series, i) => {
      const line = chart.addLineSeries({
        color: series.color || colors[i % colors.length],
        lineWidth: series.width || 2,
        priceLineVisible: false,
        lastValueVisible: false,
      });
      line.setData(series.data || []);
      if (series.markers && series.markers.length) line.setMarkers(series.markers);
      return line;
    });
    const span = Math.max(...seriesList.map((s) => (s.data || []).length), 1);
    chart.timeScale().setVisibleLogicalRange({ from: 0, to: span });
    let fitted = false;
    const applySize = () => {
      const next = sizeOf(el);
      chart.applyOptions({ width: next.width, height: next.height });
      if (!fitted) {
        chart.timeScale().setVisibleLogicalRange({ from: 0, to: span });
        fitted = true;
      }
    };
    if (el._ro) el._ro.disconnect();
    if (root.ResizeObserver) {
      el._ro = new ResizeObserver(applySize);
      el._ro.observe(el);
    }
    requestAnimationFrame(applySize);
    if (options && options.onCrosshair) {
      chart.subscribeCrosshairMove((param) => options.onCrosshair(param, lines));
      chart.subscribeClick((param) => options.onCrosshair(param, lines));
    }
    el._chart = chart;
    el._lines = lines;
    return chart;
  }

  root.RoughEdgeCharts = { lineChart };
})(window);
