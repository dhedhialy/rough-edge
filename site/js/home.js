const LABELS = {
  SPY: "S&P 500",
  PLTR: "Palantir",
  QQQ: "Nasdaq",
  NVDA: "NVIDIA",
  AAPL: "Apple",
  TSLA: "Tesla",
  MSFT: "Microsoft",
  JPM: "JPMorgan",
  "BTC-USD": "Bitcoin",
};
const STRATEGIES = [
  ["buy_hold", "Buy and hold", "Hold the asset with weight 1 for the whole window."],
  ["vol_target", "Vol targeting", "Scale exposure so recent volatility stays near 15% a year, capped at 1."],
  ["rough_only", "Rough-vol only", "Kelly sizing that uses the rough-volatility forecast and ignores Hawkes intensity."],
  ["hawkes_only", "Hawkes only", "Kelly sizing that uses EWMA volatility and the Hawkes jump intensity."],
  ["rough_hawkes", "Rough-Hawkes", "Jump-augmented Kelly exposure using both the rough-vol forecast and Hawkes intensity."],
  ["rough_hawkes_lev", "Rough-Hawkes 1.5×", "The same rule with the exposure cap raised to 1.5."],
  ["conformal_rh", "Conformal Rough-Hawkes", "Rough-Hawkes exposure shrunk when the recent conformal error band of the vol forecast is wide."],
  ["neural_policy", "Neural residual", "A small network correction to the Rough-Hawkes weight, trained walk-forward."],
];
const COLORS = ["#ffffff", "#d8d2c4", "#bdbdbd", "#8d8d8d", "#6f6f6f", "#c4b49a", "#9aa7b2", "#f0f0f0"];

const state = {
  ticker: "SPY",
  selected: ["buy_hold", "rough_hawkes", "conformal_rh"],
  start: 0,
  end: 0,
  data: null,
  index: null,
  cache: {},
};

function pct(x) { return Number.isFinite(x) ? (100 * x).toFixed(1) + "%" : "—"; }
function num(x, d = 2) { return Number.isFinite(x) ? x.toFixed(d) : "—"; }
function money(x) { return Number.isFinite(x) ? "$" + Math.round(x).toLocaleString("en-US") : "—"; }

function statsFor(rets, periods) {
  if (rets.length < 3) return null;
  let wealth = 10000;
  let peak = 10000;
  let maxDd = 0;
  const path = [10000];
  const dd = [0];
  for (const r of rets) {
    wealth *= 1 + r;
    peak = Math.max(peak, wealth);
    maxDd = Math.min(maxDd, wealth / peak - 1);
    path.push(wealth);
    dd.push(wealth / peak - 1);
  }
  const mean = rets.reduce((a, b) => a + b, 0) / rets.length;
  const variance = rets.reduce((a, b) => a + (b - mean) ** 2, 0) / (rets.length - 1);
  const vol = Math.sqrt(variance);
  const years = rets.length / periods;
  return {
    cagr: wealth > 0 ? (wealth / 10000) ** (1 / years) - 1 : NaN,
    sharpe: vol > 0 ? (mean / vol) * Math.sqrt(periods) : NaN,
    max_dd: maxDd,
    final: wealth,
    path,
    dd,
  };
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

function applyPreset(years) {
  const n = state.data.dates.length;
  state.end = n - 1;
  if (!years) state.start = 0;
  else state.start = Math.max(0, n - Math.round(years * state.data.periods));
  syncBrush();
  draw();
}

function syncBrush() {
  const n = Math.max(state.data.dates.length - 1, 1);
  document.getElementById("brush-start").max = n;
  document.getElementById("brush-end").max = n;
  document.getElementById("brush-start").value = state.start;
  document.getElementById("brush-end").value = state.end;
  document.getElementById("brush-label").textContent = state.data.dates[state.start] + " → " + state.data.dates[state.end];
}

function draw() {
  const data = state.data;
  const from = Math.min(state.start, state.end);
  const to = Math.max(state.start, state.end);
  const dates = data.dates.slice(from, to + 1);
  const rows = [];
  const equitySeries = [];
  const ddSeries = [];
  const wSeries = [];
  state.selected.forEach((id, i) => {
    const series = data.strategies[id];
    if (!series) return;
    const rets = series.ret.slice(from, to + 1).map((v) => v || 0);
    const stats = statsFor(rets, data.periods);
    if (!stats) return;
    const label = (STRATEGIES.find((s) => s[0] === id) || [id, id])[1];
    rows.push([label, pct(stats.cagr), num(stats.sharpe), pct(stats.max_dd), money(stats.final)]);
    const color = COLORS[i % COLORS.length];
    equitySeries.push({ color, data: dates.map((t, k) => ({ time: t, value: stats.path[k + 1] })) });
    ddSeries.push({ color, data: dates.map((t, k) => ({ time: t, value: stats.dd[k + 1] })) });
    wSeries.push({ color, data: dates.map((t, k) => ({ time: t, value: series.w[from + k] })).filter((p) => Number.isFinite(p.value)) });
  });
  document.getElementById("window-stats").innerHTML = table(["Strategy", "CAGR", "Sharpe", "Max DD", "Final $"], rows);
  RoughEdgeCharts.lineChart(document.getElementById("hero-equity"), equitySeries);
  RoughEdgeCharts.lineChart(document.getElementById("hero-dd"), ddSeries);
  RoughEdgeCharts.lineChart(document.getElementById("hero-exposure"), wSeries);
  const note = state.index.notes[state.ticker];
  document.getElementById("ticker-note").textContent = note || (LABELS[state.ticker] ? LABELS[state.ticker] + " (" + state.ticker + ")" : state.ticker);
}

function table(headers, rows) {
  return "<table><tr>" + headers.map((h) => `<th>${h}</th>`).join("") + "</tr>" +
    rows.map((r) => "<tr>" + r.map((c) => `<td>${c}</td>`).join("") + "</tr>").join("") + "</table>";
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

function renderStrategyChips() {
  const box = document.getElementById("strategy-chips");
  box.innerHTML = STRATEGIES.filter(([id]) => state.data.strategies[id]).map(([id, label, tip]) => {
    const on = state.selected.includes(id) ? "on" : "";
    return `<button type="button" class="chip ${on}" data-strategy="${id}" title="${tip}">${label}</button>`;
  }).join("");
  box.querySelectorAll("button").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.dataset.strategy;
      if (state.selected.includes(id)) state.selected = state.selected.filter((x) => x !== id);
      else state.selected.push(id);
      if (!state.selected.length) state.selected = [id];
      renderStrategyChips();
      draw();
    });
  });
}

async function boot() {
  state.index = await fetch("data/chart/index.json").then((r) => r.json());
  const chips = document.getElementById("ticker-chips");
  chips.innerHTML = state.index.preloaded.map((ticker) => {
    const name = LABELS[ticker] || ticker;
    return `<button type="button" class="chip ticker-chip" data-ticker="${ticker}">${name}<span>${ticker}</span></button>`;
  }).join("");
  chips.querySelectorAll("button").forEach((btn) => btn.addEventListener("click", () => selectTicker(btn.dataset.ticker)));
  document.querySelectorAll("[data-years]").forEach((btn) => {
    btn.addEventListener("click", () => applyPreset(Number(btn.dataset.years)));
  });
  const onBrush = () => {
    state.start = Number(document.getElementById("brush-start").value);
    state.end = Number(document.getElementById("brush-end").value);
    if (state.start > state.end) [state.start, state.end] = [state.end, state.start];
    syncBrush();
    draw();
  };
  document.getElementById("brush-start").addEventListener("input", onBrush);
  document.getElementById("brush-end").addEventListener("input", onBrush);
  const search = document.getElementById("ticker-search");
  const list = document.getElementById("search-list");
  search.addEventListener("input", () => {
    const q = search.value.trim().toUpperCase();
    const hits = state.index.tickers.filter((t) => t.includes(q)).slice(0, 8);
    list.hidden = !q || !hits.length;
    list.innerHTML = hits.map((t) => `<button type="button" data-ticker="${t}">${t}</button>`).join("");
    list.querySelectorAll("button").forEach((btn) => btn.addEventListener("click", () => {
      list.hidden = true;
      search.value = btn.dataset.ticker;
      selectTicker(btn.dataset.ticker);
    }));
  });
  await selectTicker("SPY");
  if (window.RoughEdgeMath) RoughEdgeMath.renderAll();
}

boot().catch((err) => {
  document.getElementById("ticker-note").textContent = err.message;
});
