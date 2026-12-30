/* Closed-form Rough-Hawkes engine. Mirrors src/roughedge for the static tester. */
(function (root) {
  const FEATURES = ["ret", "abs_ret", "log_ewma", "event", "log_rough", "hawkes", "hurst", "w_closed", "drift"];

  function returnsFromCloses(closes) {
    const r = [];
    for (let i = 1; i < closes.length; i++) r.push(closes[i] / closes[i - 1] - 1);
    return r;
  }

  function rollingStd(x, window, minPeriods) {
    const out = new Array(x.length).fill(NaN);
    for (let t = 0; t < x.length; t++) {
      const start = Math.max(0, t - window + 1);
      const n = t - start + 1;
      if (n < minPeriods) continue;
      let mean = 0;
      for (let i = start; i <= t; i++) mean += x[i];
      mean /= n;
      let ss = 0;
      for (let i = start; i <= t; i++) ss += (x[i] - mean) ** 2;
      out[t] = Math.sqrt(ss / (n - 1));
    }
    return out;
  }

  function ewmaVol(x, span) {
    const alpha = 2 / (span + 1);
    const out = new Array(x.length).fill(NaN);
    let variance = null;
    let seen = 0;
    for (let t = 0; t < x.length; t++) {
      const sq = x[t] * x[t];
      if (variance === null) variance = sq;
      else variance = alpha * sq + (1 - alpha) * variance;
      seen += 1;
      if (seen >= span) out[t] = Math.sqrt(variance);
    }
    return out;
  }

  function estimateHurst(logVol, maxLag) {
    const x = logVol.filter((v) => Number.isFinite(v));
    if (x.length < maxLag + 30) return 0.10;
    const xs = [];
    const ys = [];
    for (let lag = 1; lag <= maxLag; lag++) {
      let sum = 0;
      let n = 0;
      for (let i = lag; i < x.length; i++) {
        const d = x[i] - x[i - lag];
        sum += d * d;
        n += 1;
      }
      const m = sum / n;
      if (!(m > 0)) return 0.10;
      xs.push(Math.log(lag));
      ys.push(Math.log(m));
    }
    const n = xs.length;
    let sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (let i = 0; i < n; i++) {
      sx += xs[i]; sy += ys[i]; sxx += xs[i] * xs[i]; sxy += xs[i] * ys[i];
    }
    const slope = (n * sxy - sx * sy) / (n * sxx - sx * sx);
    const h = slope / 2;
    if (!Number.isFinite(h)) return 0.10;
    return Math.min(0.49, Math.max(0.05, h));
  }

  function roughForecast(logVol, hurst, window) {
    const out = new Array(logVol.length).fill(NaN);
    for (let t = 0; t < logVol.length; t++) {
      if (t + 1 < window || !Number.isFinite(hurst[t])) continue;
      let ok = true;
      const weights = [];
      let wsum = 0;
      for (let k = 1; k <= window; k++) {
        const w = Math.pow(k, hurst[t] - 1);
        weights.push(w);
        wsum += w;
      }
      let acc = 0;
      for (let k = 1; k <= window; k++) {
        const v = logVol[t - k + 1];
        if (!Number.isFinite(v)) { ok = false; break; }
        acc += (weights[k - 1] / wsum) * v;
      }
      if (ok) out[t] = acc;
    }
    return out;
  }

  function hawkesNll(mu, alpha, beta, times, tEnd) {
    if (!(mu > 0) || alpha < 0 || !(beta > 0) || alpha >= beta) return 1e12;
    if (!times.length) return mu * tEnd;
    let ll = 0;
    let decaySum = 0;
    let prev = 0;
    let compensator = mu * tEnd;
    for (let i = 0; i < times.length; i++) {
      const ti = times[i];
      let intensity;
      if (i === 0) intensity = mu;
      else {
        decaySum = Math.exp(-beta * (ti - prev)) * (1 + decaySum);
        intensity = mu + alpha * decaySum;
      }
      if (intensity <= 1e-12) return 1e12;
      ll += Math.log(intensity);
      compensator += (alpha / beta) * (1 - Math.exp(-beta * (tEnd - ti)));
      prev = ti;
    }
    return -(ll - compensator);
  }

  function fitHawkes(times, tEnd) {
    const rate = Math.max(times.length / Math.max(tEnd, 1), 1e-3);
    let best = { mu: 0.5 * rate, alpha: 0.2, beta: 1.0, nll: Infinity };
    const betas = [0.05, 0.08, 0.12, 0.2, 0.4, 0.8, 1.2];
    const branches = [0, 0.2, 0.4, 0.55, 0.7, 0.85];
    for (const beta of betas) {
      for (const br of branches) {
        const alpha = br * beta;
        const mu = Math.max(rate * (1 - br), 1e-4);
        const nll = hawkesNll(mu, alpha, beta, times, tEnd);
        if (nll < best.nll) best = { mu, alpha, beta, nll };
      }
    }
    // Local refinement around the grid winner.
    for (let iter = 0; iter < 25; iter++) {
      const step = 0.15 / (1 + iter / 8);
      const candidates = [
        [best.mu * (1 + step), best.alpha, best.beta],
        [best.mu * (1 - step), best.alpha, best.beta],
        [best.mu, Math.max(0, best.alpha + step * best.beta), best.beta],
        [best.mu, Math.max(0, best.alpha - step * best.beta), best.beta],
        [best.mu, best.alpha, best.beta * (1 + step)],
        [best.mu, best.alpha, Math.max(1e-3, best.beta * (1 - step))],
      ];
      for (const c of candidates) {
        if (c[1] >= 0.98 * c[2]) continue;
        const nll = hawkesNll(c[0], c[1], c[2], times, tEnd);
        if (nll < best.nll) best = { mu: c[0], alpha: c[1], beta: c[2], nll };
      }
    }
    return best;
  }

  function median(values) {
    const v = values.filter((x) => Number.isFinite(x)).slice().sort((a, b) => a - b);
    if (!v.length) return NaN;
    const mid = Math.floor(v.length / 2);
    return v.length % 2 ? v[mid] : 0.5 * (v[mid - 1] + v[mid]);
  }

  function runController(dates, closes, meta) {
    const cfg = Object.assign({
      cost_bps: 5,
      initial_train: 756,
      event_sigma: 2,
      event_vol_window: 252,
      rv_window: 5,
      rough_window: 64,
      hurst_window: 252,
      ewma_span: 20,
      jump_kappa: 1,
      drift_shrink_n0: 252,
      w_max: 1,
      hawkes_refit: 63,
    }, meta || {});
    const rets = returnsFromCloses(closes);
    const n = rets.length;
    const rv = rollingStd(rets, cfg.rv_window, cfg.rv_window);
    const logRv = rv.map((v) => (Number.isFinite(v) ? Math.log(Math.max(v, 1e-8)) : NaN));
    const hurst = new Array(n).fill(NaN);
    for (let t = cfg.hurst_window - 1; t < n; t++) {
      const segment = logRv.slice(t - cfg.hurst_window + 1, t + 1);
      if (segment.filter(Number.isFinite).length < cfg.hurst_window / 2) continue;
      hurst[t] = estimateHurst(segment, 20);
    }
    const roughLog = roughForecast(logRv, hurst, cfg.rough_window);
    const roughVol = roughLog.map((v) => (Number.isFinite(v) ? Math.exp(v) : NaN));
    const ewma = ewmaVol(rets, cfg.ewma_span);
    const slow = rollingStd(rets, cfg.event_vol_window, 60);
    const events = new Array(n).fill(0);
    for (let t = 1; t < n; t++) {
      if (Number.isFinite(slow[t - 1]) && Math.abs(rets[t]) > cfg.event_sigma * slow[t - 1]) events[t] = 1;
    }
    const hawkes = new Array(n).fill(NaN);
    let params = { mu: 0.05, alpha: 0.3, beta: 1.0 };
    let excitation = 0;
    let lastFit = -1;
    const warmup = 252;
    for (let t = 0; t < n; t++) {
      if (t >= warmup && (lastFit < 0 || t - lastFit >= cfg.hawkes_refit)) {
        const times = [];
        for (let s = 0; s <= t; s++) if (events[s] > 0) times.push(s);
        if (times.length >= 12) {
          params = fitHawkes(times, t + 1);
          lastFit = t;
          excitation = 0;
          const decay = Math.exp(-params.beta);
          for (let s = 0; s <= t; s++) {
            excitation *= decay;
            if (events[s] > 0) excitation += params.alpha;
          }
          hawkes[t] = params.mu + excitation;
          continue;
        }
      }
      excitation = excitation * Math.exp(-params.beta) + (events[t] > 0 ? params.alpha : 0);
      if (t >= warmup) hawkes[t] = params.mu + excitation;
    }
    const nu = new Array(n).fill(NaN);
    for (let t = 0; t < n; t++) {
      let sum = 0, c = 0;
      const start = Math.max(0, t - 251);
      for (let i = start; i <= t; i++) {
        if (events[i] > 0) { sum += rets[i] * rets[i]; c += 1; }
      }
      if (c >= 5) nu[t] = Math.sqrt(sum / c);
    }
    const vol20 = rollingStd(rets, 20, 20);
    for (let t = 0; t < n; t++) {
      if (!Number.isFinite(nu[t]) && Number.isFinite(vol20[t])) nu[t] = 2 * vol20[t];
    }
    const drift = new Array(n).fill(NaN);
    let run = 0;
    for (let t = 0; t < n; t++) {
      run += rets[t];
      if (t + 1 >= 20) {
        const mu = run / (t + 1);
        drift[t] = mu * ((t + 1) / (t + 1 + cfg.drift_shrink_n0));
      }
    }
    const rawKelly = new Array(n).fill(NaN);
    for (let t = 0; t < n; t++) {
      if (![roughVol[t], hawkes[t], nu[t], drift[t]].every(Number.isFinite)) continue;
      const m2 = roughVol[t] ** 2 + cfg.jump_kappa * Math.max(hawkes[t], 0) * nu[t] ** 2;
      if (m2 > 0) rawKelly[t] = drift[t] / m2;
    }
    const trainRaw = [];
    for (let t = 0; t < Math.min(cfg.initial_train, n); t++) {
      if (rawKelly[t] > 0) trainRaw.push(rawKelly[t]);
    }
    let gamma = median(trainRaw);
    if (!Number.isFinite(gamma)) gamma = 1;
    gamma = Math.max(gamma, 1);
    const wClosed = new Array(n).fill(0);
    for (let t = 0; t < n; t++) {
      if (!Number.isFinite(rawKelly[t])) continue;
      wClosed[t] = Math.min(cfg.w_max, Math.max(0, rawKelly[t] / gamma));
    }
    return {
      dates: dates.slice(1),
      rets, rv, roughVol, ewma, hurst, events, hawkes, nu, drift, wClosed, gamma,
      features: FEATURES,
    };
  }

  function backtest(rets, weights, costBps) {
    const net = [];
    const held = [];
    const equity = [1];
    let prevW = 0;
    for (let t = 1; t < rets.length; t++) {
      const w = weights[t - 1];
      const turnover = Math.abs(w - prevW);
      const r = w * rets[t] - turnover * costBps * 1e-4;
      net.push(r);
      held.push(w);
      equity.push(equity[equity.length - 1] * (1 + r));
      prevW = w;
    }
    return { net, held, equity };
  }

  function summarize(net, periods) {
    if (net.length < 3) return {};
    const mean = net.reduce((a, b) => a + b, 0) / net.length;
    const varr = net.reduce((a, b) => a + (b - mean) ** 2, 0) / (net.length - 1);
    const vol = Math.sqrt(varr);
    let wealth = 1;
    let peak = 1;
    let maxDd = 0;
    for (const r of net) {
      wealth *= 1 + r;
      peak = Math.max(peak, wealth);
      maxDd = Math.min(maxDd, wealth / peak - 1);
    }
    const years = net.length / periods;
    return {
      cagr: wealth > 0 ? wealth ** (1 / years) - 1 : NaN,
      sharpe: vol > 0 ? (mean / vol) * Math.sqrt(periods) : NaN,
      max_dd: maxDd,
      growth_10k: 10000 * wealth,
      vol: vol * Math.sqrt(periods),
    };
  }

  function featureWindows(ctrl, lookback) {
    const rows = [];
    const index = [];
    for (let t = lookback - 1; t < ctrl.rets.length; t++) {
      const window = [];
      let ok = true;
      for (let i = t - lookback + 1; i <= t; i++) {
        const logEwma = Number.isFinite(ctrl.ewma[i]) ? Math.log(Math.max(ctrl.ewma[i], 1e-8)) : NaN;
        const logRough = Number.isFinite(ctrl.roughVol[i]) ? Math.log(Math.max(ctrl.roughVol[i], 1e-8)) : NaN;
        const row = [
          ctrl.rets[i], Math.abs(ctrl.rets[i]), logEwma, ctrl.events[i], logRough,
          ctrl.hawkes[i], ctrl.hurst[i], ctrl.wClosed[i], ctrl.drift[i],
        ];
        if (!row.every(Number.isFinite)) { ok = false; break; }
        window.push(row);
      }
      if (ok) { rows.push(window); index.push(t); }
    }
    return { rows, index };
  }

  root.RoughEdgeEngine = {
    FEATURES, returnsFromCloses, runController, backtest, summarize, featureWindows, estimateHurst,
  };
})(typeof window !== "undefined" ? window : globalThis);
