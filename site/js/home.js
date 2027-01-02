const LABELS = {
  SPY: "S&P 500", PLTR: "Palantir", QQQ: "Nasdaq", NVDA: "NVIDIA", AAPL: "Apple",
  TSLA: "Tesla", MSFT: "Microsoft", JPM: "JPMorgan", "BTC-USD": "Bitcoin",
};
const STRATEGIES = [
  ["buy_hold", "Buy and hold", "Hold the asset with weight 1."],
  ["vol_target", "Vol targeting", "Scale exposure toward 15% annual volatility."],
  ["rough_only", "Rough-vol only", "Kelly sizing from the rough-volatility forecast."],
  ["hawkes_only", "Hawkes only", "Kelly sizing from EWMA volatility and Hawkes intensity."],
  ["rough_hawkes", "Rough-Hawkes", "Jump-augmented Kelly exposure."],
  ["rough_hawkes_lev", "Rough-Hawkes 1.5×", "Same rule, exposure cap 1.5."],
  ["conformal_rh", "Conformal Rough-Hawkes", "Rough-Hawkes shrunk when the forecast error band is wide."],
  ["neural_policy", "Neural residual", "Walk-forward neural correction to the Rough-Hawkes weight."],
  ["crowd_br", "Crowd best-response", "Rough-Hawkes drift shifted by a walk-forward forecast of reconstructed crowd flow."],
];
const COLORS = ["#ffffff", "#d8d2c4", "#bdbdbd", "#8d8d8d", "#6f6f6f", "#c4b49a", "#9aa7b2", "#f0f0f0"];

const state = {
  ticker: "SPY",
  selected: ["buy_hold", "rough_hawkes"],
  start: 0,
  end: 0,
  view: "equity",
  data: null,
  index: { preloaded: ["SPY", "PLTR", "QQQ", "NVDA", "AAPL", "TSLA", "MSFT", "JPM", "BTC-USD"], tickers: [], notes: { PLTR: "Palantir listed on 2020-09-30, so its chart starts later than the 2010 histories." } },
  cache: {},
  play: { timer: null, cursor: 0, speed: 8, running: false },
};

function pct(x) { return Number.isFinite(x) ? (100 * x).toFixed(1) + "%" : "—"; }
function num(x, d = 2) { return Number.isFinite(x) ? x.toFixed(d) : "—"; }
function money(x) { return Number.isFinite(x) ? "$" + Math.round(x).toLocaleString("en-US") : "—"; }

function statsFor(rets, periods) {
  if (rets.length < 3) return null;
  let wealth = 10000, peak = 10000, maxDd = 0;
  const path = [10000], dd = [0];
  for (const r of rets) {
    wealth *= 1 + r;
    peak = Math.max(peak, wealth);
    maxDd = Math.min(maxDd, wealth / peak - 1);
    path.push(wealth);
    dd.push(wealth / peak - 1);
  }
  const mean = rets.reduce((a, b) => a + b, 0) / rets.length;
  const variance = rets.reduce((a, b) => a + (b - mean) ** 2, 0) / (rets.length - 1);
  const vol = Math.sqrt(Math.max(variance, 0));
  const years = rets.length / periods;
  return { cagr: wealth > 0 ? (wealth / 10000) ** (1 / years) - 1 : NaN, sharpe: vol > 0 ? (mean / vol) * Math.sqrt(periods) : NaN, max_dd: maxDd, final: wealth, path, dd };
}

function table(headers, rows) {
  return "<table><tr>" + headers.map((h) => `<th>${h}</th>`).join("") + "</tr>" +
    rows.map((r) => "<tr>" + r.map((c) => `<td>${c}</td>`).join("") + "</tr>").join("") + "</table>";
}

async function loadTicker(ticker) {
  if (state.cache[ticker]) return state.cache[ticker];
  const payload = await fetch(`data/chart/${ticker}.json`).then((r) => {
    if (!r.ok) throw new Error("No precomputed curve for " + ticker);
    return r.json();
  });
  state.cache[ticker] = payload;
  return payload;
}

function windowSlice() {
  const from = Math.min(state.start, state.end);
  const to = Math.max(state.start, state.end);
  return { from, to, dates: state.data.dates.slice(from, to + 1) };
}

function equitySeries(from, to) {
  const dates = state.data.dates.slice(from, to + 1);
  const rows = [], equity = [], dd = [], weights = [];
  state.selected.forEach((id, i) => {
    const series = state.data.strategies[id];
    if (!series) return;
    const rets = series.ret.slice(from, to + 1).map((v) => v || 0);
    const stats = statsFor(rets, state.data.periods);
    if (!stats) return;
    const label = (STRATEGIES.find((s) => s[0] === id) || [id, id])[1];
    rows.push([label, pct(stats.cagr), num(stats.sharpe), pct(stats.max_dd), money(stats.final)]);
    const color = COLORS[i % COLORS.length];
    equity.push({ color, data: dates.map((t, k) => ({ time: t, value: stats.path[k + 1] })) });
    dd.push({ color, data: dates.map((t, k) => ({ time: t, value: stats.dd[k + 1] })) });
    weights.push({ color, data: dates.map((t, k) => ({ time: t, value: series.w[from + k] })).filter((p) => Number.isFinite(p.value)) });
  });
  return { rows, equity, dd, weights };
}

function showTip(html, x, y) {
  const tip = document.getElementById("chart-tip");
  tip.hidden = false;
  tip.innerHTML = html;
  const left = Math.min(window.innerWidth - 220, Math.max(8, x + 12));
  const top = Math.min(window.innerHeight - 140, Math.max(8, y + 12));
  tip.style.left = left + "px";
  tip.style.top = top + "px";
}

function bindTip(chartEl) {
  return (param) => {
    if (!param || !param.time || !state.data) {
      document.getElementById("chart-tip").hidden = true;
      return;
    }
    const date = typeof param.time === "string" ? param.time : null;
    const idx = state.data.dates.indexOf(date);
    if (idx < 0) return;
    const price = state.data.close ? state.data.close[idx] : null;
    const lines = [`<strong>${date}</strong>`, `Price ${price == null ? "—" : price}`];
    const from = Math.min(state.start, state.end);
    state.selected.forEach((id) => {
      const series = state.data.strategies[id];
      if (!series) return;
      const label = (STRATEGIES.find((s) => s[0] === id) || [id, id])[1];
      let equity = 10000;
      for (let k = from; k <= idx; k++) equity *= 1 + (series.ret[k] || 0);
      lines.push(`${label}: equity ${money(equity)}, weight ${num(series.w[idx], 2)}`);
    });
    if (state.view === "vol") {
      lines.push(`Realized vol ${num(state.data.rv && state.data.rv[idx], 4)}`);
      lines.push(`Rough forecast ${num(state.data.rough && state.data.rough[idx], 4)}`);
      const intensity = state.data.intensity || state.data.hawkes;
      lines.push(`Hawkes ${num(intensity && intensity[idx], 3)}`);
    }
    const point = param.point || { x: 20, y: 20 };
    const rect = chartEl.getBoundingClientRect();
    showTip(lines.join("<br>"), rect.left + point.x, rect.top + point.y);
  };
}

function draw() {
  if (!state.data) return;
  const { from, to } = windowSlice();
  const built = equitySeries(from, to);
  document.getElementById("window-stats").innerHTML = table(["Strategy", "CAGR", "Sharpe", "Max DD", "Final $"], built.rows);
  const equityEl = document.getElementById("hero-equity");
  const volEl = document.getElementById("hero-vol");
  if (state.view === "vol") {
    equityEl.hidden = true;
    volEl.hidden = false;
    const dates = state.data.dates.slice(from, to + 1);
    const pack = (arr, color) => ({ color, data: dates.map((t, k) => ({ time: t, value: arr[from + k] })).filter((p) => Number.isFinite(p.value)) });
    RoughEdgeCharts.lineChart(volEl, [
      pack(state.data.rv || [], "#ffffff"),
      pack(state.data.rough || [], "#d8d2c4"),
      pack(state.data.intensity || state.data.hawkes || [], "#8d8d8d"),
    ], { onCrosshair: bindTip(volEl) });
  } else {
    equityEl.hidden = false;
    volEl.hidden = true;
    RoughEdgeCharts.lineChart(equityEl, built.equity, { onCrosshair: bindTip(equityEl) });
  }
  renderLegend();
  drawCrowdChart();
  document.getElementById("hero-dd").hidden = false;
  document.getElementById("hero-exposure").hidden = false;
  RoughEdgeCharts.lineChart(document.getElementById("hero-dd"), built.dd);
  RoughEdgeCharts.lineChart(document.getElementById("hero-exposure"), built.weights);
  const note = (state.index.notes || {})[state.ticker];
  document.getElementById("ticker-note").textContent = note || ((LABELS[state.ticker] || state.ticker) + " (" + state.ticker + ")");
  document.getElementById("chart-skeleton").hidden = true;
}

function renderLegend() {
  const box = document.getElementById("chart-legend");
  if (!box) return;
  if (state.view === "vol") {
    box.innerHTML = [["#ffffff", "Realized vol"], ["#d8d2c4", "Rough-vol forecast"], ["#8d8d8d", "Hawkes intensity"]]
      .map(([color, label]) => `<span><i style="background:${color}"></i>${label}</span>`).join("");
    return;
  }
  box.innerHTML = state.selected.map((id, i) => {
    const label = (STRATEGIES.find((s) => s[0] === id) || [id, id])[1];
    return `<span><i style="background:${COLORS[i % COLORS.length]}"></i>${label}</span>`;
  }).join("");
}

function drawCrowdChart() {
  const el = document.getElementById("crowd-chart");
  if (!el || !state.data || !state.data.crowd_pos) return;
  const dates = state.data.dates;
  RoughEdgeCharts.lineChart(el, [
    { color: "#ffffff", data: dates.map((t, k) => ({ time: t, value: state.data.crowd_pos[k] })).filter((p) => Number.isFinite(p.value)) },
    { color: "#8d8d8d", data: dates.map((t, k) => ({ time: t, value: state.data.crowd_crowd[k] })).filter((p) => Number.isFinite(p.value)) },
  ]);
}

function syncBrush() {
  const n = Math.max(state.data.dates.length - 1, 1);
  ["brush-start", "brush-end"].forEach((id) => { document.getElementById(id).max = n; });
  document.getElementById("brush-start").value = state.start;
  document.getElementById("brush-end").value = state.end;
  document.getElementById("brush-label").textContent = state.data.dates[state.start] + " → " + state.data.dates[state.end];
}

function applyPreset(years) {
  const n = state.data.dates.length;
  state.end = n - 1;
  state.start = years ? Math.max(0, n - Math.round(years * state.data.periods)) : 0;
  syncBrush();
  draw();
}

function renderStrategyChips() {
  const box = document.getElementById("strategy-chips");
  box.innerHTML = STRATEGIES.filter(([id]) => state.data.strategies[id]).map(([id, label, tip]) => {
    const on = state.selected.includes(id) ? "on" : "";
    return `<button type="button" class="chip ${on}" data-strategy="${id}" title="${tip}">${label}</button>`;
  }).join("");
  box.querySelectorAll("button").forEach((btn) => btn.addEventListener("click", () => {
    const id = btn.dataset.strategy;
    if (state.selected.includes(id)) state.selected = state.selected.filter((x) => x !== id);
    else state.selected.push(id);
    if (!state.selected.length) state.selected = [id];
    renderStrategyChips();
    draw();
  }));
}

async function selectTicker(ticker) {
  state.ticker = ticker;
  state.data = await loadTicker(ticker);
  document.querySelectorAll(".ticker-chip").forEach((btn) => btn.classList.toggle("on", btn.dataset.ticker === ticker));
  state.selected = state.selected.filter((id) => state.data.strategies[id]);
  if (!state.selected.length) state.selected = ["buy_hold", "rough_hawkes"].filter((id) => state.data.strategies[id]);
  renderStrategyChips();
  applyPreset(0);
}

function stopPlay() {
  state.play.running = false;
  if (state.play.timer) clearTimeout(state.play.timer);
  state.play.timer = null;
  document.getElementById("play-btn").textContent = "Play";
}

function playbackFrame() {
  const from = state.start;
  const cursor = state.play.cursor;
  const dates = state.data.dates.slice(from, cursor + 1);
  const series = [];
  let pnl = "";
  const price = [];
  const base = state.data.close && state.data.close[from];
  for (let k = from; k <= cursor; k++) {
    const px = state.data.close && state.data.close[k];
    if (base && px) price.push({ time: state.data.dates[k], value: 10000 * px / base });
  }
  if (price.length) series.push({ color: "#666666", data: price });
  const playIds = state.selected.filter((id) => state.data.strategies[id]);
  (playIds.length ? playIds : ["buy_hold", "rough_hawkes"]).forEach((id, i) => {
    const strat = state.data.strategies[id];
    if (!strat) return;
    const rets = strat.ret.slice(from, cursor + 1).map((v) => v || 0);
    const stats = statsFor(rets.length >= 3 ? rets : rets.concat([0, 0, 0]).slice(0, 3), state.data.periods);
    if (!stats) return;
    const markers = [];
    for (let k = 1; k < rets.length; k++) {
      if (Math.abs(rets[k]) > 0.03) markers.push({ time: dates[k], position: "aboveBar", color: "#ffffff", shape: "circle", text: rets[k] > 0 ? "gain" : "drop" });
    }
    series.push({ color: COLORS[i], data: dates.map((t, k) => ({ time: t, value: stats.path[Math.min(k + 1, stats.path.length - 1)] })), markers: markers.slice(-12) });
    const wealth = stats.path[Math.min(rets.length, stats.path.length - 1)];
    const weight = strat.w[cursor];
    const label = (STRATEGIES.find((s) => s[0] === id) || [id, id])[1];
    pnl += `${label} ${money(wealth)}  P&L ${money(wealth - 10000)}  position ${num(weight, 2)}. `;
  });
  const px = state.data.close && state.data.close[cursor];
  if (px) pnl = `Price ${px}. ` + pnl;
  document.getElementById("hero-dd").hidden = true;
  document.getElementById("hero-exposure").hidden = true;
  RoughEdgeCharts.lineChart(document.getElementById("hero-equity"), series);
  document.getElementById("play-readout").textContent = `${state.data.dates[cursor]} · ${pnl} Historical replay, not a forecast.`;
  document.getElementById("play-scrub").value = cursor;
}

function stepPlay() {
  if (!state.play.running) return;
  if (state.play.cursor >= state.end) { stopPlay(); return; }
  state.play.cursor += 1;
  playbackFrame();
  state.play.timer = setTimeout(stepPlay, Math.max(16, 240 / state.play.speed));
}

function bootControls() {
  const chips = document.getElementById("ticker-chips");
  chips.innerHTML = state.index.preloaded.map((ticker) => `<button type="button" class="chip ticker-chip" data-ticker="${ticker}">${LABELS[ticker] || ticker}<span>${ticker}</span></button>`).join("");
  chips.querySelectorAll("button").forEach((btn) => btn.addEventListener("click", () => selectTicker(btn.dataset.ticker)));
  document.querySelectorAll("[data-years]").forEach((btn) => btn.addEventListener("click", () => applyPreset(Number(btn.dataset.years))));
  document.querySelectorAll("[data-view]").forEach((btn) => btn.addEventListener("click", () => {
    state.view = btn.dataset.view;
    document.querySelectorAll("[data-view]").forEach((b) => b.classList.toggle("on", b === btn));
    draw();
  }));
  const onBrush = () => {
    state.start = Number(document.getElementById("brush-start").value);
    state.end = Number(document.getElementById("brush-end").value);
    if (state.start > state.end) [state.start, state.end] = [state.end, state.start];
    syncBrush();
    draw();
  };
  document.getElementById("brush-start").addEventListener("input", onBrush);
  document.getElementById("brush-end").addEventListener("input", onBrush);
  document.getElementById("play-btn").addEventListener("click", () => {
    if (state.play.running) { stopPlay(); return; }
    document.getElementById("chart-tip").hidden = true;
    state.play.running = true;
    state.play.cursor = state.start;
    document.getElementById("play-btn").textContent = "Pause";
    document.getElementById("play-scrub").max = state.end;
    playbackFrame();
    stepPlay();
  });
  document.getElementById("play-speed").addEventListener("change", (e) => { state.play.speed = Number(e.target.value); });
  document.getElementById("play-scrub").addEventListener("input", (e) => {
    state.play.cursor = Number(e.target.value);
    playbackFrame();
  });
  document.getElementById("rebase-btn").addEventListener("click", () => {
    stopPlay();
    state.start = state.play.cursor || state.start;
    syncBrush();
    draw();
  });
  const search = document.getElementById("ticker-search");
  const list = document.getElementById("search-list");
  search.addEventListener("input", () => {
    const q = search.value.trim().toUpperCase();
    const hits = (state.index.tickers || []).filter((t) => t.includes(q)).slice(0, 8);
    list.hidden = !q || !hits.length;
    list.innerHTML = hits.map((t) => `<button type="button" data-ticker="${t}">${t}</button>`).join("");
    list.querySelectorAll("button").forEach((btn) => btn.addEventListener("click", () => {
      list.hidden = true;
      selectTicker(btn.dataset.ticker);
    }));
  });
}

function drawDemo() {
  if (!window.SPY_DEMO) return;
  state.data = window.SPY_DEMO;
  state.cache.SPY = window.SPY_DEMO;
  state.end = state.data.dates.length - 1;
  state.start = 0;
  renderStrategyChips();
  syncBrush();
  draw();
}

async function boot() {
  drawDemo();
  try {
    state.index = await fetch("data/chart/index.json").then((r) => r.json());
    bootControls();
    await selectTicker("SPY");
  } catch (err) {
    bootControls();
    document.getElementById("ticker-note").textContent = "Showing the inlined SPY demo. " + err.message;
  }
  if (window.RoughEdgeMath) RoughEdgeMath.renderAll();
  try {
    const crowd = await fetch("data/crowd.json").then((r) => r.json());
    const spy = crowd.tickers && crowd.tickers.SPY;
    if (spy && document.getElementById("crowd-note")) {
      const flow = spy.flow;
      document.getElementById("crowd-note").textContent =
        `SPY out-of-sample flow slope ${flow.slope.toFixed(3)}, Newey-West t ${flow.t_stat.toFixed(2)}, correlation ${flow.corr.toFixed(3)}. ` +
        (Math.abs(flow.t_stat) < 1.96 ? "The crowd-flow signal is not statistically significant at 5%." : "The crowd-flow signal clears a 5% Newey-West test on this sample.");
    }
  } catch (err) {
    /* The positioning chart still draws from the ticker file. */
  }
}

boot();
