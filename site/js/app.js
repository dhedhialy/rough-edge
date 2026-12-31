function pct(x) {
  if (x === null || x === undefined || !Number.isFinite(x)) return "—";
  return (100 * x).toFixed(1) + "%";
}
function num(x, d = 2) {
  if (x === null || x === undefined || !Number.isFinite(x)) return "—";
  return Number(x).toFixed(d);
}
function table(headers, rows) {
  return "<table><tr>" + headers.map((h) => `<th>${h}</th>`).join("") + "</tr>" +
    rows.map((r) => "<tr>" + r.map((c) => `<td>${c}</td>`).join("") + "</tr>").join("") + "</table>";
}

async function main() {
  const summary = await fetch("data/summary.json").then((r) => r.json());
  const conformal = await fetch("data/chart/index.json").then((r) => r.json()).catch(() => null);
  const assetSelect = document.getElementById("asset-select");
  const names = [
    ["buy_hold", "Buy and hold"],
    ["vol_target", "Vol target"],
    ["rough_only", "Rough only"],
    ["hawkes_only", "Hawkes only"],
    ["rough_hawkes", "Rough-Hawkes"],
    ["rough_hawkes_lev", "Rough-Hawkes 1.5×"],
    ["neural_policy", "Neural residual"],
  ];
  Object.keys(summary.assets).forEach((ticker) => {
    const opt = document.createElement("option");
    opt.value = ticker;
    opt.textContent = ticker;
    assetSelect.appendChild(opt);
  });
  async function drawAsset() {
    const ticker = assetSelect.value;
    const asset = summary.assets[ticker];
    const rows = names.filter(([id]) => asset.metrics[id]).map(([id, label]) => {
      const m = asset.metrics[id];
      return [label, pct(m.cagr), num(m.sharpe), pct(m.max_dd)];
    });
    try {
      const chart = await fetch(`data/chart/${ticker}.json`).then((r) => r.json());
      const m = chart.metrics && chart.metrics.conformal_rh;
      if (m) rows.push(["Conformal Rough-Hawkes", pct(m.cagr), num(m.sharpe), pct(m.max_dd)]);
    } catch (err) { /* chart file may lag the summary */ }
    document.getElementById("results-table").innerHTML = table(["Strategy", "CAGR", "Sharpe", "Max DD"], rows);
  }
  assetSelect.addEventListener("change", drawAsset);
  await drawAsset();

  const robust = [];
  for (const ticker of Object.keys(summary.assets)) {
    const b = summary.assets[ticker].metrics.buy_hold;
    const r = summary.assets[ticker].metrics.rough_hawkes;
    robust.push([ticker, pct(b.cagr), num(b.sharpe), pct(b.max_dd), pct(r.cagr), num(r.sharpe), pct(r.max_dd)]);
  }
  document.getElementById("robust-table").innerHTML = table(
    ["Asset", "BH CAGR", "BH Sharpe", "BH DD", "RH CAGR", "RH Sharpe", "RH DD"],
    robust,
  );

  const spy = summary.assets.SPY;
  document.getElementById("param-table").innerHTML = table(
    ["Module", "Parameters"],
    [["Neural SDE", summary.parameters.sde], ["Exposure policy", summary.parameters.policy], ["Combined", summary.parameters.combined]],
  );
  const abl = names.filter(([id]) => spy.metrics[id]).map(([id, label]) => {
    const m = spy.metrics[id];
    return [label, pct(m.cagr), num(m.sharpe), pct(m.max_dd)];
  });
  document.getElementById("ablation-table").innerHTML = table(["SPY", "CAGR", "Sharpe", "Max DD"], abl);
  if (summary.wide_diagnostic) {
    const w = summary.wide_diagnostic;
    document.getElementById("wide-note").textContent =
      `Wide diagnostic Sharpe ${num(w.metrics.sharpe)} versus base neural Sharpe ${num(w.base_sharpe)}.`;
  }
  const mon = spy.monitoring || {};
  const ks = mon.hawkes_ks || {};
  document.getElementById("monitor-stats").innerHTML = table(
    ["Check", "Value"],
    [
      ["90% interval coverage", num(mon.coverage_90, 3)],
      ["Hawkes KS p-value", num(ks.pvalue, 4)],
      ["Conformal coverage, SPY", conformal ? "see chart file" : "—"],
    ],
  );
  document.getElementById("decision-table").innerHTML = table(
    ["Date", "Decision", "p-value"],
    (mon.decisions || []).map((d) => [d.date, d.reason, num(d.pvalue, 3)]),
  );

  if (summary.execution) {
    const sav = summary.execution.savings_vs_twap_bps || {};
    document.getElementById("exec-research").textContent =
      `Simulation savings versus TWAP: Hawkes DP ${num(sav.hawkes_dp)} bps, Almgren-Chriss ${num(sav.almgren_chriss)} bps, VWAP ${num(sav.vwap)} bps.`;
  }
  function runExec() {
    const shares = Number(document.getElementById("ex-shares").value);
    const sigma = Number(document.getElementById("ex-sigma").value);
    const risk = Number(document.getElementById("ex-risk").value);
    const mu = Number(document.getElementById("ex-mu").value);
    const alpha = Number(document.getElementById("ex-alpha").value);
    const beta = Number(document.getElementById("ex-beta").value);
    const n = 26;
    const intensity = RoughEdgeExecution.simulateIntensity(n, mu, alpha, beta, 7);
    const eta = 2.5e-6;
    const schedules = {
      TWAP: RoughEdgeExecution.twap(shares, n),
      "Hawkes DP": RoughEdgeExecution.hawkesDp(shares, intensity, sigma, risk, eta, mu),
    };
    document.getElementById("exec-stats").innerHTML = table(
      ["Schedule", "Cost (bps)"],
      Object.entries(schedules).map(([name, trades]) => [name, num(RoughEdgeExecution.costBps(trades, intensity, sigma, eta, mu, 2.5e-7), 2)]),
    );
    const dates = intensity.map((_, i) => `2024-01-${String(i + 1).padStart(2, "0")}`);
    RoughEdgeCharts.lineChart(document.getElementById("exec-chart"), [
      { data: dates.map((t, i) => ({ time: t, value: schedules["Hawkes DP"][i] })), color: "#ffffff" },
      { data: dates.map((t, i) => ({ time: t, value: schedules.TWAP[i] })), color: "#6f6f6f" },
    ]);
  }
  document.getElementById("ex-run").addEventListener("click", runExec);
  runExec();
}

main().catch((err) => console.error(err));
