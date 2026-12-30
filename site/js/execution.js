(function (root) {
  function simulateIntensity(n, mu, alpha, beta, seed) {
    let s = seed || 1;
    const rand = () => {
      s = (s * 1664525 + 1013904223) % 4294967296;
      return s / 4294967296;
    };
    const lam = [];
    let excitation = 0;
    const decay = Math.exp(-beta / n);
    for (let t = 0; t < n; t++) {
      const intensity = mu + excitation;
      lam.push(intensity);
      const expected = Math.max(intensity, 0) / n * 8;
      let events = 0;
      let p = Math.exp(-expected);
      let cdf = p;
      const u = rand();
      while (u > cdf && events < 20) {
        events += 1;
        p *= expected / events;
        cdf += p;
      }
      excitation = excitation * decay + alpha * events;
    }
    return lam;
  }

  function impact(intensity, mu, eta, liq) {
    const scale = Math.pow(mu / Math.max(intensity, 1e-6), liq);
    return eta * Math.min(4, Math.max(0.25, scale));
  }

  function twap(shares, n) {
    return new Array(n).fill(shares / n);
  }

  function vwap(shares, intensity) {
    const sum = intensity.reduce((a, b) => a + b, 0);
    return intensity.map((v) => shares * v / sum);
  }

  function almgren(shares, n, sigma, risk, eta) {
    const kappa = Math.sqrt(Math.max(risk, 1e-12) * sigma * sigma / Math.max(eta, 1e-16));
    const kappaBin = Math.min(2.5, Math.max(0.05, kappa * shares / 5e6 * 40));
    const remaining = [];
    for (let t = 0; t <= n; t++) {
      remaining.push(shares * Math.sinh(kappaBin * (n - t)) / Math.sinh(kappaBin * n));
    }
    const trades = [];
    for (let t = 0; t < n; t++) trades.push(Math.max(0, remaining[t] - remaining[t + 1]));
    const sum = trades.reduce((a, b) => a + b, 0);
    return trades.map((v) => v * shares / sum);
  }

  function hawkesDp(shares, intensity, sigma, risk, eta, mu) {
    const n = intensity.length;
    const buckets = 52;
    const unit = shares / buckets;
    const value = Array.from({ length: n + 1 }, () => new Array(buckets + 1).fill(0));
    const policy = Array.from({ length: n }, () => new Array(buckets + 1).fill(0));
    for (let t = n - 1; t >= 0; t--) {
      const etaT = impact(intensity[t], mu, eta, 0.7);
      const holdVar = (sigma * sigma) / n * (1 + 0.15 * intensity[t]);
      for (let q = 0; q <= buckets; q++) {
        let best = Infinity;
        let bestA = 0;
        for (let a = 0; a <= q; a++) {
          const trade = a * unit;
          const qLeft = q - a;
          let cand = etaT * trade * trade + risk * (qLeft * unit) ** 2 * holdVar + value[t + 1][qLeft];
          if (t === n - 1 && qLeft > 0) cand += 50 * etaT * (qLeft * unit) ** 2;
          if (cand < best) { best = cand; bestA = a; }
        }
        value[t][q] = best;
        policy[t][q] = bestA;
      }
    }
    const trades = new Array(n).fill(0);
    let q = buckets;
    for (let t = 0; t < n; t++) {
      const a = policy[t][q];
      trades[t] = a * unit;
      q -= a;
    }
    const leftover = shares - trades.reduce((a, b) => a + b, 0);
    trades[n - 1] += leftover;
    return trades;
  }

  function costBps(trades, intensity, sigma, eta, mu, gammaPerm) {
    let remaining = trades.reduce((a, b) => a + b, 0);
    let cost = 0;
    for (let t = 0; t < trades.length; t++) {
      const trade = trades[t];
      const etaT = impact(intensity[t], mu, eta, 0.7);
      cost += etaT * trade * trade + gammaPerm * trade * remaining;
      remaining -= trade;
    }
    const shares = trades.reduce((a, b) => a + b, 0);
    return 1e4 * cost / shares;
  }

  function waiting(trades) {
    const idx = [];
    trades.forEach((v, i) => { if (v > 1e-8) idx.push(i); });
    const gaps = [];
    for (let i = 1; i < idx.length; i++) gaps.push(idx[i] - idx[i - 1]);
    return gaps;
  }

  root.RoughEdgeExecution = { simulateIntensity, twap, vwap, almgren, hawkesDp, costBps, waiting };
})(window);
