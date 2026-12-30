const statusEl = document.getElementById("try-status");
let universe = [];
let meta = {};
let session = null;

function pct(x) { return Number.isFinite(x) ? (100 * x).toFixed(1) + "%" : "—"; }
function num(x, d = 2) { return Number.isFinite(x) ? Number(x).toFixed(d) : "—"; }

function parseCsv(text) {
  const lines = text.trim().split(/\r?\n/);
  const header = lines[0].toLowerCase().split(",").map((s) => s.trim());
  const di = header.findIndex((h) => h === "date" || h === "time");
  const ci = header.findIndex((h) => h === "close" || h === "adj close" || h === "price");
  if (di < 0 || ci < 0) throw new Error("CSV needs date and close columns");
  const dates = [];
  const closes = [];
  for (let i = 1; i < lines.length; i++) {
    const cols = lines[i].split(",");
    const d = cols[di].trim();
    const c = Number(cols[ci]);
    if (d && Number.isFinite(c)) { dates.push(d); closes.push(c); }
  }
  return { dates, closes };
}

async function loadUniverse() {
  meta = await fetch("data/model_meta.json").then((r) => r.json()).catch(() => ({}));
  const index = await fetch("data/universe.json").then((r) => r.json());
  universe = index.tickers || [];
  statusEl.textContent = universe.length + " tickers cached. Research only, not investment advice.";
}

function showSuggest(q) {
  const list = document.getElementById("suggest-list");
  const hits = universe.filter((t) => t.toLowerCase().includes(q.toLowerCase())).slice(0, 12);
  if (!q || !hits.length) { list.hidden = true; return; }
  list.hidden = false;
  list.innerHTML = hits.map((t) => `<button type="button" data-ticker="${t}">${t}</button>`).join("");
  list.querySelectorAll("button").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById("ticker-search").value = btn.dataset.ticker;
      list.hidden = true;
    });
  });
}

async function neuralWeights(ctrl) {
  if (!window.ort) return null;
  try {
    const sessionLocal = session || await ort.InferenceSession.create("models/policy.onnx");
    session = sessionLocal;
    const lookback = meta.lookback || 48;
    const packed = RoughEdgeEngine.featureWindows(ctrl, lookback);
    const weights = ctrl.wClosed.slice();
    for (let i = 0; i < packed.rows.length; i++) {
      const flat = Float32Array.from(packed.rows[i].flat());
      const window = new ort.Tensor("float32", flat, [1, lookback, 9]);
      const w = new ort.Tensor("float32", Float32Array.from([ctrl.wClosed[packed.index[i]]]), [1]);
      const out = await session.run({ window, w_closed: w });
      const value = out.weight.data[0];
      weights[packed.index[i]] = Math.min(1, Math.max(0, value));
    }
    return weights;
  } catch (err) {
    console.warn(err);
    return null;
  }
}

function sliceRange(dates, closes, start, end) {
  const d = [];
  const c = [];
  for (let i = 0; i < dates.length; i++) {
    if (start && dates[i] < start) continue;
    if (end && dates[i] > end) continue;
    d.push(dates[i]);
    c.push(closes[i]);
  }
  return { dates: d, closes: c };
}

async function run() {
  statusEl.textContent = "Running…";
  let dates;
  let closes;
  const file = document.getElementById("csv-file").files[0];
  const ticker = document.getElementById("ticker-search").value.trim().toUpperCase() || "SPY";
  if (file) {
    const parsed = parseCsv(await file.text());
    dates = parsed.dates; closes = parsed.closes;
  } else {
    const payload = await fetch(`data/universe/${ticker}.json`).then((r) => {
      if (!r.ok) throw new Error("Ticker is not in the cached universe");
      return r.json();
    });
    dates = payload.t; closes = payload.c;
  }
  const start = document.getElementById("start-date").value;
  const end = document.getElementById("end-date").value;
  // Keep a warmup prefix so features are causal, then score the requested window.
  const sliced = sliceRange(dates, closes, null, end);
  if (sliced.closes.length < 320) throw new Error("Need at least 320 closes");
  const ctrl = RoughEdgeEngine.runController(sliced.dates, sliced.closes, meta);
  const neural = await neuralWeights(ctrl);
  const weights = ctrl.wClosed;
  const periods = ticker === "BTC-USD" || ticker === "ETH-USD" ? 365 : 252;
  const bt = RoughEdgeEngine.backtest(ctrl.rets, weights, meta.cost_bps || 5);
  const bh = RoughEdgeEngine.backtest(ctrl.rets, ctrl.rets.map(() => 1), meta.cost_bps || 5);
  const startIdx = start ? ctrl.dates.findIndex((d) => d >= start) : Math.min(meta.initial_train || 756, bt.net.length - 2);
  const from = Math.max(startIdx, 1);
  const stats = RoughEdgeEngine.summarize(bt.net.slice(from), periods);
  const bhStats = RoughEdgeEngine.summarize(bh.net.slice(from), periods);
  document.getElementById("try-metrics").innerHTML = [
    ["Model CAGR", pct(stats.cagr)],
    ["Model Sharpe", num(stats.sharpe)],
    ["Model max DD", pct(stats.max_dd)],
    ["$10k model / buy-hold", "$" + Math.round(stats.growth_10k) + " / $" + Math.round(bhStats.growth_10k)],
  ].map(([l, v]) => `<div class="metric"><div class="label">${l}</div><div class="value">${v}</div></div>`).join("");

  const eqDates = ctrl.dates.slice(1);
  const modelEq = bt.equity.slice(1).map((v, i) => ({ time: eqDates[i], value: v }));
  const bhEq = bh.equity.slice(1).map((v, i) => ({ time: eqDates[i], value: v }));
  RoughEdgeCharts.lineChart(document.getElementById("try-equity"), [
    { data: bhEq.filter((p) => !start || p.time >= start), color: "#6f6f6f" },
    { data: modelEq.filter((p) => !start || p.time >= start), color: "#ffffff" },
  ]);
  let peak = 1;
  const dd = bt.equity.slice(1).map((v, i) => {
    peak = Math.max(peak, v);
    return { time: eqDates[i], value: v / peak - 1 };
  });
  RoughEdgeCharts.lineChart(document.getElementById("try-dd"), [{ data: dd, color: "#ffffff" }]);
  RoughEdgeCharts.lineChart(document.getElementById("try-exposure"), [
    { data: ctrl.dates.map((t, i) => ({ time: t, value: ctrl.wClosed[i] })).filter((p) => Number.isFinite(p.value)), color: "#8d8d8d" },
    { data: ctrl.dates.map((t, i) => ({ time: t, value: (neural || weights)[i] })).filter((p) => Number.isFinite(p.value)), color: "#ffffff" },
  ]);
  RoughEdgeCharts.lineChart(document.getElementById("try-vol"), [
    { data: ctrl.dates.map((t, i) => ({ time: t, value: ctrl.roughVol[i] })).filter((p) => Number.isFinite(p.value)), color: "#ffffff" },
    { data: ctrl.dates.map((t, i) => ({ time: t, value: ctrl.ewma[i] })).filter((p) => Number.isFinite(p.value)), color: "#6f6f6f" },
  ]);
  RoughEdgeCharts.lineChart(document.getElementById("try-hawkes"), [
    { data: ctrl.dates.map((t, i) => ({ time: t, value: ctrl.hawkes[i] })).filter((p) => Number.isFinite(p.value)), color: "#d8d2c4" },
  ]);
  let neuralNote = "Neural model unavailable.";
  if (neural) {
    const neuralBt = RoughEdgeEngine.backtest(ctrl.rets, neural, meta.cost_bps || 5);
    const neuralStats = RoughEdgeEngine.summarize(neuralBt.net.slice(from), periods);
    neuralNote = `Neural residual CAGR ${pct(neuralStats.cagr)}, Sharpe ${num(neuralStats.sharpe)}, max DD ${pct(neuralStats.max_dd)}.`;
  }
  statusEl.textContent = `${file ? "Uploaded CSV" : ticker}: closed-form gamma ${num(ctrl.gamma, 2)}. ${neuralNote} Not investment advice.`;
}

document.getElementById("ticker-search").addEventListener("input", (e) => showSuggest(e.target.value));
document.getElementById("run-model").addEventListener("click", () => run().catch((err) => { statusEl.textContent = err.message; }));
loadUniverse().then(() => {
  document.getElementById("ticker-search").value = "SPY";
  return run();
}).catch((err) => { statusEl.textContent = err.message; });
