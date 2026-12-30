const STRATEGIES = [
  ["buy_hold", "Buy and hold"],
  ["vol_target", "Vol target"],
  ["rough_only", "Rough only"],
  ["hawkes_only", "Hawkes only"],
  ["rough_hawkes", "Rough-Hawkes"],
  ["rough_hawkes_lev", "Rough-Hawkes 1.5×"],
  ["neural_policy", "Neural policy"],
  ["neural_policy_lev", "Neural 1.5×"],
];

function pct(x) {
  if (x === null || x === undefined || !Number.isFinite(x)) return "—";
  return (100 * x).toFixed(1) + "%";
}
function num(x, d = 2) {
  if (x === null || x === undefined || !Number.isFinite(x)) return "—";
  return Number(x).toFixed(d);
}

function renderKatex() {
  const eqs = {
    "eq-hurst": String.raw`\mathbb{E}|X_{t+k}-X_t|^2 \sim k^{2H},\qquad \hat\sigma_{t+1}=\exp\!\Big(\sum_{k=1}^{K} w_k \log\sigma_{t-k+1}\Big),\quad w_k\propto k^{H-1}`,
    "eq-hawkes": String.raw`\lambda_t=\mu+\sum_{t_i\le t}\alpha e^{-\beta(t-t_i)},\qquad \alpha<\beta`,
    "eq-kelly": String.raw`m_t^2=\hat\sigma_t^2+\kappa\lambda_t\nu_t^2,\qquad w_t=\mathrm{clip}\!\left(\frac{\tilde\mu_t}{\gamma m_t^2},0,w_{\max}\right)`,
    "eq-sde": String.raw`dX_t=\mu_\theta(h_t)\,dt+\sigma_\theta(h_t)\,dW_t,\qquad \sigma_t=\mathrm{softplus}\!\big(v_\theta(h_t)+c\sum_k k^{H-1}\log\sigma_{t-k}\big)`,
    "eq-loss": String.raw`\mathcal L=\underbrace{\tfrac12\log(2\pi\sigma_t^2)+\tfrac{(r_{t+1}-\mu_t)^2}{2\sigma_t^2}}_{\text{Euler–Maruyama}}+\underbrace{-\log p(e_{t+1}\mid\lambda_t)}_{\text{point process}}+\eta\,\mathrm{MMD}(S_{\text{real}},S_{\text{sim}})`,
    "eq-policy": String.raw`w_t=\mathrm{clip}\big(w_t^{\mathrm{RH}}+s\tanh f_\theta(h_t),0,w_{\max}\big),\qquad \max\ \mathbb E[\log(1+w_t r_{t+1}-c|\Delta w_t|)]-\rho\,\mathrm{CVaR}_{5\%}`,
    "eq-exec": String.raw`\eta(\lambda)=\eta_0(\mu/\lambda)^{0.7},\qquad V_t(q)=\min_{0\le v\le q}\big[\eta(\lambda_t)v^2+\phi\,(q-v)^2\sigma^2(\lambda_t)+V_{t+1}(q-v)\big]`,
  };
  Object.entries(eqs).forEach(([id, tex]) => {
    const el = document.getElementById(id);
    if (el && window.katex) katex.render(tex, el, { throwOnError: false, displayMode: true });
  });
}

function table(headers, rows) {
  const head = "<tr>" + headers.map((h) => `<th>${h}</th>`).join("") + "</tr>";
  const body = rows.map((r) => "<tr>" + r.map((c) => `<td>${c}</td>`).join("") + "</tr>").join("");
  return `<table>${head}${body}</table>`;
}

async function main() {
  renderKatex();
  const summary = await fetch("data/summary.json").then((r) => r.json());
  document.getElementById("asof").textContent = "Prices through " + summary.asof + ". " + summary.disclaimer;
  const spy = summary.assets.SPY;
  const rh = spy.metrics.rough_hawkes;
  const bh = spy.metrics.buy_hold;
  const lev = spy.metrics.rough_hawkes_lev;
  const hero = [
    ["SPY buy-and-hold CAGR", pct(bh.cagr)],
    ["Rough-Hawkes Sharpe", num(rh.sharpe)],
    ["Rough-Hawkes max DD", pct(rh.max_dd)],
    ["1.5× Rough-Hawkes CAGR", pct(lev.cagr)],
  ];
  document.getElementById("hero-metrics").innerHTML = hero.map(([l, v]) => `<div class="metric"><div class="label">${l}</div><div class="value">${v}</div></div>`).join("");

  const assetSelect = document.getElementById("asset-select");
  const stratSelect = document.getElementById("strategy-select");
  Object.keys(summary.assets).forEach((a) => {
    const opt = document.createElement("option");
    opt.value = a; opt.textContent = a;
    assetSelect.appendChild(opt);
  });
  STRATEGIES.forEach(([id, label]) => {
    const opt = document.createElement("option");
    opt.value = id; opt.textContent = label;
    stratSelect.appendChild(opt);
  });
  stratSelect.value = "rough_hawkes";

  function drawAsset() {
    const asset = summary.assets[assetSelect.value];
    const rows = STRATEGIES.filter(([id]) => asset.metrics[id]).map(([id, label]) => {
      const m = asset.metrics[id];
      const ci = m.bootstrap ? `${num(m.bootstrap.ci_low)}–${num(m.bootstrap.ci_high)}` : "—";
      return [label, pct(m.cagr), num(m.sharpe), pct(m.max_dd), num(m.avg_exposure), ci, m.dsr ? num(m.dsr.dsr, 3) : "—"];
    });
    document.getElementById("results-table").innerHTML = table(
      ["Strategy", "CAGR", "Sharpe", "Max DD", "Avg exposure", "Sharpe 95% CI", "DSR"],
      rows,
    );
    const curve = asset.curves[stratSelect.value] || asset.curves.rough_hawkes;
    const bhCurve = asset.curves.buy_hold;
    RoughEdgeCharts.lineChart(document.getElementById("equity-chart"), [
      { data: RoughEdgeCharts.toPoints(bhCurve.equity), color: "#6f6f6f" },
      { data: RoughEdgeCharts.toPoints(curve.equity), color: "#ffffff" },
    ]);
    RoughEdgeCharts.lineChart(document.getElementById("dd-chart"), [
      { data: RoughEdgeCharts.toPoints(curve.drawdown), color: "#ffffff" },
    ]);
    RoughEdgeCharts.lineChart(document.getElementById("exposure-chart"), [
      { data: RoughEdgeCharts.toPoints(curve.exposure), color: "#d8d2c4" },
    ]);
    const sub = (asset.metrics[stratSelect.value] || asset.metrics.rough_hawkes).subperiods || [];
    document.getElementById("subperiod-table").innerHTML = table(
      ["Start", "End", "CAGR", "Sharpe", "Max DD"],
      sub.map((r) => [r.start, r.end, pct(r.cagr), num(r.sharpe), pct(r.max_dd)]),
    );
  }
  assetSelect.addEventListener("change", drawAsset);
  stratSelect.addEventListener("change", drawAsset);
  drawAsset();

  if (summary.sensitivity) {
    const s = summary.sensitivity;
    const rows = s.sharpe.map((row, i) => [String(s.event_sigma[i]), ...row.map((v) => num(v))]);
    document.getElementById("heatmap").innerHTML = table(["Event k \\ kappa", ...s.kappas.map(String)], rows);
  }

  const params = summary.parameters || {};
  document.getElementById("param-table").innerHTML = table(
    ["Module", "Trainable parameters"],
    [["Neural SDE", params.sde ?? "—"], ["Exposure policy", params.policy ?? "—"], ["Combined", params.combined ?? "—"]],
  );

  const monitor = spy.monitoring || {};
  const curves = (monitor.training_curves || []).slice(-1)[0];
  if (curves) {
    const toSeries = (arr) => arr.map((v, i) => ({ time: i + 1, value: v }));
    // Lightweight charts wants business-day strings or timestamps; use synthetic dates.
    const dated = (arr) => arr.map((v, i) => ({ time: `2020-01-${String(i + 1).padStart(2, "0")}`, value: v }));
    RoughEdgeCharts.lineChart(document.getElementById("train-chart"), [
      { data: dated(curves.policy_train || []), color: "#ffffff" },
      { data: dated(curves.policy_val || []), color: "#8d8d8d" },
    ]);
  }

  const abl = STRATEGIES.filter(([id]) => spy.metrics[id]).map(([id, label]) => {
    const m = spy.metrics[id];
    return [label, pct(m.cagr), num(m.sharpe), pct(m.max_dd)];
  });
  document.getElementById("ablation-table").innerHTML = table(["SPY ablation", "CAGR", "Sharpe", "Max DD"], abl);
  if (summary.wide_diagnostic) {
    const w = summary.wide_diagnostic;
    document.getElementById("wide-note").textContent =
      `Wide diagnostic Sharpe ${num(w.metrics.sharpe)} versus base neural Sharpe ${num(w.base_sharpe)}. ` +
      `Wide parameter count ${(w.parameters.sde || 0) + (w.parameters.policy || 0)}. ${w.note}`;
  }

  const drift = monitor.weight_drift || [];
  if (drift.length) {
    RoughEdgeCharts.lineChart(document.getElementById("drift-chart"), [
      { data: drift.map((d) => ({ time: d.date, value: d.rel_l2 })), color: "#ffffff" },
    ]);
  }
  const layers = (((monitor.parameters || {}).policy) || []);
  document.getElementById("layer-table").innerHTML = table(
    ["Policy tensor", "Parameters"],
    layers.map((r) => [r.name, r.n_params]),
  );
  const ks = monitor.hawkes_ks || {};
  document.getElementById("monitor-stats").innerHTML = table(
    ["Check", "Value"],
    [
      ["90% interval coverage", num(monitor.coverage_90, 3)],
      ["Vol rank IC", num(monitor.vol_ic, 3)],
      ["Hawkes KS p-value", num(ks.pvalue, 4)],
      ["PSI of rough vol", num(monitor.psi_rough_vol, 3)],
      ["CUSUM alarm", monitor.cusum && monitor.cusum.alarm ? "yes" : "no"],
      ["Page-Hinkley alarm", monitor.page_hinkley && monitor.page_hinkley.alarm ? "yes" : "no"],
    ],
  );
  if (monitor.rolling_ic) {
    RoughEdgeCharts.lineChart(document.getElementById("ic-chart"), [
      { data: RoughEdgeCharts.toPoints(monitor.rolling_ic), color: "#ffffff" },
    ]);
  }
  const attr = monitor.attributions || {};
  const attrRows = Object.entries(attr);
  if (attrRows.length) {
    RoughEdgeCharts.lineChart(document.getElementById("attr-chart"), [
      { data: attrRows.map((pair, i) => ({ time: `2021-01-${String(i + 1).padStart(2, "0")}`, value: pair[1] })), color: "#d8d2c4" },
    ]);
  }
  const decisions = monitor.decisions || [];
  document.getElementById("decision-table").innerHTML = table(
    ["Date", "Decision", "p-value", "Relative L2", "Changed"],
    decisions.map((d) => [d.date, d.reason, num(d.pvalue, 3), num(d.rel_l2, 3), d.n_changed ?? "—"]),
  );

  const robustRows = [];
  Object.entries(summary.assets).forEach(([ticker, asset]) => {
    const b = asset.metrics.buy_hold;
    const r = asset.metrics.rough_hawkes;
    const l = asset.metrics.rough_hawkes_lev;
    robustRows.push([ticker, pct(b.cagr), num(b.sharpe), pct(b.max_dd), pct(r.cagr), num(r.sharpe), pct(r.max_dd), pct(l.cagr), num(l.sharpe)]);
  });
  document.getElementById("robust-table").innerHTML = table(
    ["Asset", "BH CAGR", "BH Sharpe", "BH DD", "RH CAGR", "RH Sharpe", "RH DD", "RH 1.5× CAGR", "RH 1.5× Sharpe"],
    robustRows,
  );

  if (summary.execution) {
    const sav = summary.execution.savings_vs_twap_bps || {};
    document.getElementById("exec-research").textContent =
      `Simulation, ${summary.execution.n_paths} paths. Savings versus TWAP: Hawkes DP ${num(sav.hawkes_dp)} bps, Almgren-Chriss ${num(sav.almgren_chriss)} bps, VWAP ${num(sav.vwap)} bps. Deep BSDE diagnostic cost ${num(summary.execution.bsde && summary.execution.bsde.dp_cost_bps)} bps on the reference path.`;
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
      VWAP: RoughEdgeExecution.vwap(shares, intensity),
      "Almgren-Chriss": RoughEdgeExecution.almgren(shares, n, sigma, risk, eta),
      "Hawkes DP": RoughEdgeExecution.hawkesDp(shares, intensity, sigma, risk, eta, mu),
    };
    const rows = Object.entries(schedules).map(([name, trades]) => {
      const bps = RoughEdgeExecution.costBps(trades, intensity, sigma, eta, mu, 2.5e-7);
      return [name, num(bps, 2), RoughEdgeExecution.waiting(trades).join(", ") || "—"];
    });
    document.getElementById("exec-stats").innerHTML = table(["Schedule", "Cost (bps)", "Waiting gaps"], rows);
    const dates = intensity.map((_, i) => `2024-01-${String(i + 1).padStart(2, "0")}`);
    RoughEdgeCharts.lineChart(document.getElementById("exec-chart"), [
      { data: dates.map((t, i) => ({ time: t, value: schedules["Hawkes DP"][i] })), color: "#ffffff" },
      { data: dates.map((t, i) => ({ time: t, value: schedules.TWAP[i] })), color: "#6f6f6f" },
    ]);
  }
  document.getElementById("ex-run").addEventListener("click", runExec);
  runExec();
}

main().then(() => {
  if (location.hash) document.querySelector(location.hash)?.scrollIntoView();
}).catch((err) => {
  document.getElementById("asof").textContent = "Results file is not available yet.";
  console.error(err);
});
