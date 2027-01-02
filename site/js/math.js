(function (root) {
  const GLOSSARY = {
    E: { name: "Expectation", symbol: "E", role: "Averages the squared volatility change across the sample.", text: "An expectation is an average over the outcomes the estimate uses.", fitted: "Estimated from the trailing year of log volatility." },
    X: { name: "Log volatility", symbol: "X", role: "The series whose roughness is measured.", text: "X is log realized volatility. The log makes a doubling of volatility the same size move at any level.", fitted: "Built from a 5-day realized volatility." },
    k: { name: "Lag", symbol: "k", role: "Sets how far apart the two volatility readings are.", text: "k is the gap, in days, between two readings of log volatility.", fitted: "Lags 1 through 20 enter the Hurst fit." },
    H: { name: "Hurst exponent", symbol: "H", role: "Sets how sharply the forecast weights recent days.", text: "H measures roughness. Below 0.5, volatility is rougher than a random walk.", fitted: "SPY median walk-forward H is about 0.25." },
    sigmahat: { name: "Volatility forecast", symbol: "σ̂", role: "The risk input to position size.", text: "The forecast of the next volatility, from recent realized volatility and the rough kernel.", fitted: "Updated every day from data through that close." },
    sum: { name: "Summation", symbol: "Σ", role: "Adds every term in the sum.", text: "The summation adds up the effect of every past jump, or every weighted past volatility reading.", fitted: "Only observations on or before today are included." },
    w_k: { name: "Kernel weight", symbol: "w_k", role: "Decides how much a past day counts in the forecast.", text: "The weight on the reading k days ago. It is proportional to k to the power H−1, so recent days count more.", fitted: "Weights are normalized to sum to 1 over 64 days." },
    lambda: { name: "Hawkes intensity", symbol: "λ(t)", role: "Raises the risk charge when large moves are clustering.", text: "λ(t) is the intensity of large-move events. It jumps up after a large move and then decays.", fitted: "Latest SPY baseline is about 0.018 events per day." },
    mu: { name: "Baseline intensity", symbol: "μ", role: "The background event rate before recent jumps are added.", text: "μ is the baseline intensity of large moves.", fitted: "Latest SPY fit μ ≈ 0.018." },
    alpha: { name: "Jump boost", symbol: "α", role: "How much one large move raises the intensity.", text: "α is the jump in intensity caused by one event.", fitted: "Latest SPY fit α ≈ 0.072." },
    beta: { name: "Decay rate", symbol: "β", role: "How fast the extra intensity fades.", text: "β is the decay rate of the jump boost. Larger β means the boost dies faster.", fitted: "Latest SPY fit β ≈ 0.100 per day." },
    t_i: { name: "Jump time", symbol: "t_i", role: "Marks which past day produced a jump in intensity.", text: "t_i is the day of a past large move.", fitted: "An event is a move larger than twice the slow volatility." },
    m2: { name: "Jump-augmented risk", symbol: "m²", role: "The denominator risk in the Kelly weight.", text: "m² is forecast variance plus the extra variance from clustered jumps.", fitted: "Uses the same-day forecast and intensity." },
    kappa: { name: "Jump weight", symbol: "κ", role: "Scales how much Hawkes intensity adds to risk.", text: "κ multiplies the jump term λν².", fitted: "Locked at 1 before the test period." },
    nu: { name: "Jump size", symbol: "ν", role: "Typical size of a large-move day.", text: "ν is the root-mean-square return on past event days.", fitted: "Estimated from past events only." },
    w: { name: "Exposure", symbol: "w", role: "The position held into the next day.", text: "w is the fraction of the portfolio in the asset. 1 means fully invested.", fitted: "Unlevered cap is 1. The leverage rule may use 1.5." },
    mutilde: { name: "Shrunk drift", symbol: "μ̃", role: "The numerator edge in the Kelly weight.", text: "The expanding average return, shrunk toward zero.", fitted: "Shrinkage uses 252 as the prior sample size." },
    gamma: { name: "Kelly multiplier", symbol: "γ", role: "Scales full Kelly down to a usable exposure.", text: "γ is frozen from the initial training window.", fitted: "SPY γ is about 3.9." },
    clip: { name: "Clip", symbol: "clip", role: "Enforces the long-only cap.", text: "Clipping keeps exposure between 0 and the maximum.", fitted: "No short positions." },
    wmax: { name: "Exposure cap", symbol: "w_max", role: "The largest allowed position.", text: "w_max is the exposure ceiling.", fitted: "1 unlevered, 1.5 levered." },
    q: { name: "Conformal width", symbol: "q", role: "Shrinks exposure when recent forecast errors are large.", text: "q is the conformal error band of the volatility forecast.", fitted: "252-day window, 90% design level." },
    dX: { name: "Price increment", symbol: "dX", role: "The next change in log price.", text: "dX is the change in log price over one step.", fitted: "Daily step in this study." },
    dt: { name: "Time step", symbol: "dt", role: "The length of one model step.", text: "dt is one time step.", fitted: "One trading day." },
    dW: { name: "Diffusion shock", symbol: "dW", role: "The random part of the price move.", text: "dW is the Brownian shock, scaled by volatility.", fitted: "Not observed directly; inferred in the likelihood." },
    theta: { name: "Network parameters", symbol: "θ", role: "The trained weights of the neural model.", text: "θ stands for the network parameters.", fitted: "49,287 trainable parameters in the reported networks." },
    L: { name: "Training loss", symbol: "L", role: "The objective minimized in training.", text: "The loss adds the Gaussian forecast error and the jump-event likelihood.", fitted: "Walk-forward, past data only." },
    eta: { name: "Temporary impact", symbol: "η", role: "The cost of trading a given size now.", text: "η is temporary market impact. It falls when intensity is high.", fitted: "Simulation coefficient, not a live estimate." },
    V: { name: "Value function", symbol: "V", role: "Remaining execution cost from here.", text: "V is the cost-to-go of the remaining order.", fitted: "Solved by dynamic programming on the simulated day." },
    Pi: { name: "Crowd position", symbol: "P", role: "The field's implied exposure.", text: "P is the prior-weighted average exposure of the 536 probes.", fitted: "Style prior is locked: momentum 0.22, moving averages 0.16, vol targeting 0.24, deleveraging 0.14, calendar 0.08, short-vol 0.16." },
    pi: { name: "Probe weight", symbol: "π", role: "How much one probe counts in the field.", text: "π_i is the locked prior weight of probe i. Probes in the same style share that style's prior equally.", fitted: "536 probes. The prior is not fit to out-of-sample returns." },
    wi: { name: "Probe exposure", symbol: "w", role: "One systematic rule's position.", text: "w_{i,t} is the exposure probe i wants at the close of day t, using only data through that close.", fitted: "Long-only probes sit in [0, 1] or [0, 1.5]. Long-short probes may be −1." },
    flow: { name: "Crowd flow", symbol: "F", role: "The rebalancing the field has to do.", text: "F is the change in the reconstructed crowd position from the previous close.", fitted: "Known at the close, before the next return." },
    muf: { name: "Flow forecast", symbol: "μ̂", role: "The return shift from predicted crowd flow.", text: "A ridge regression of the next return on style flows, crowd position, and crowding. It is refit every 21 days on past pairs only, with a 10-day embargo.", fitted: "On SPY the out-of-sample slope is not statistically significant." },
    crowd: { name: "Crowding", symbol: "C", role: "How one-sided the field is.", text: "C is 0 when the prior mass is split, and 1 when the field is entirely on one side.", fitted: "It enters the risk charge, scaled by a coefficient chosen on the training window only." },
    kc: { name: "Crowding charge", symbol: "κ_c", role: "How much one-sided crowding raises risk.", text: "κ_c multiplies crowding times forecast variance in the Kelly denominator.", fitted: "Chosen from {0, 0.5, 1, 1.5} on the initial training window, then frozen." },
  };

  function term(id, body) {
    return `\\htmlClass{math-term}{\\htmlData{term=${id}}{${body}}}`;
  }

  const EQUATIONS = {
    "eq-hurst": `${term("E", "\\mathbb{E}")}\\lvert ${term("X", "X")}_{t+${term("k", "k")}}-${term("X", "X")}_t\\rvert^2 \\sim ${term("k", "k")}^{2${term("H", "H")}}`,
    "eq-kernel": `${term("sigmahat", "\\hat\\sigma")}_{t+1}=\\exp\\!\\Big(${term("sum", "\\sum")}_{${term("k", "k")}=1}^{K} ${term("w_k", "w_k")}\\log\\sigma_{t-k+1}\\Big),\\quad ${term("w_k", "w_k")}\\propto ${term("k", "k")}^{${term("H", "H")}-1}`,
    "eq-hawkes": `${term("lambda", "\\lambda_t")}=${term("mu", "\\mu")}+${term("sum", "\\sum")}_{${term("t_i", "t_i")}\\le t}${term("alpha", "\\alpha")}\\,e^{-${term("beta", "\\beta")}(t-${term("t_i", "t_i")})},\\qquad ${term("alpha", "\\alpha")}<${term("beta", "\\beta")}`,
    "eq-kelly": `${term("m2", "m_t^2")}=${term("sigmahat", "\\hat\\sigma_t")}^2+${term("kappa", "\\kappa")}${term("lambda", "\\lambda_t")}${term("nu", "\\nu_t")}^2,\\qquad ${term("w", "w_t")}=${term("clip", "\\mathrm{clip}")}\\!\\left(\\frac{${term("mutilde", "\\tilde\\mu_t")}}{${term("gamma", "\\gamma")}\\,${term("m2", "m_t^2")}},0,${term("wmax", "w_{\\max}")}\\right)`,
    "eq-conformal": `${term("w", "w_t")}=${term("w", "w_t^{RH}")}\\cdot\\frac{${term("sigmahat", "\\hat\\sigma_t")}}{${term("sigmahat", "\\hat\\sigma_t")}+${term("q", "q_t")}}`,
    "eq-sde": `${term("dX", "dX_t")}=${term("theta", "\\mu_\\theta")}(h_t)\\,${term("dt", "dt")}+${term("sigmahat", "\\sigma_\\theta")}(h_t)\\,${term("dW", "dW_t")}`,
    "eq-loss": `${term("L", "\\mathcal L")}=\\tfrac12\\log(2\\pi ${term("sigmahat", "\\sigma_t")}^2)+\\tfrac{(r_{t+1}-${term("theta", "\\mu_t")})^2}{2${term("sigmahat", "\\sigma_t")}^2}-\\log p(e_{t+1}\\mid ${term("lambda", "\\lambda_t")})`,
    "eq-policy": `${term("w", "w_t")}=${term("clip", "\\mathrm{clip}")}\\big(${term("w", "w_t^{RH}")}+s\\tanh ${term("theta", "f_\\theta")}(h_t),0,${term("wmax", "w_{\\max}")}\\big)`,
    "eq-crowd-field": `${term("Pi", "P_t")}=${term("sum", "\\sum")}_{i}${term("pi", "\\pi_i")}${term("wi", "w_{i,t}")},\\qquad ${term("flow", "F_t")}=${term("Pi", "P_t")}-${term("Pi", "P_{t-1}")}`,
    "eq-crowd-br": `${term("w", "w_t")}=${term("clip", "\\mathrm{clip}")}\\!\\left(\\frac{${term("mutilde", "\\tilde\\mu_t")}+${term("muf", "\\hat\\mu^{flow}_t")}}{${term("gamma", "\\gamma")}\\big(${term("m2", "m_t^2")}+${term("kc", "\\kappa_c")}${term("crowd", "C_t")}${term("sigmahat", "\\hat\\sigma_t")}^2\\big)},0,${term("wmax", "w_{\\max}")}\\right)`,
    "eq-exec": `${term("eta", "\\eta")}(${term("lambda", "\\lambda")})=${term("eta", "\\eta_0")}(${term("mu", "\\mu")}/${term("lambda", "\\lambda")})^{0.7},\\qquad ${term("V", "V_t")}(q)=\\min_{0\\le v\\le q}\\big[${term("eta", "\\eta")}(${term("lambda", "\\lambda_t")})v^2+${term("V", "V_{t+1}")}(q-v)\\big]`,
  };

  function closePopover() {
    document.querySelectorAll(".math-term.active").forEach((el) => el.classList.remove("active"));
    const pop = document.getElementById("math-popover");
    if (pop) pop.hidden = true;
    const backdrop = document.getElementById("math-backdrop");
    if (backdrop) backdrop.hidden = true;
  }

  function openPopover(target, id, equationId) {
    const entry = GLOSSARY[id];
    if (!entry) return;
    closePopover();
    target.classList.add("active");
    const pop = document.getElementById("math-popover");
    const backdrop = document.getElementById("math-backdrop");
    backdrop.hidden = false;
    pop.hidden = false;
    pop.innerHTML = `<button type="button" class="pop-close">Close</button>
      <div class="pop-symbol">${entry.symbol}</div>
      <strong>${entry.name}</strong>
      <p>${entry.text}</p>
      <p><em>In this equation:</em> ${entry.role}</p>
      <p><em>Fitted value:</em> ${entry.fitted}</p>`;
    pop.querySelector(".pop-close").addEventListener("click", closePopover);
    backdrop.onclick = closePopover;
  }

  function renderAll() {
    if (!root.katex) return;
    Object.entries(EQUATIONS).forEach(([id, tex]) => {
      const el = document.getElementById(id);
      if (!el) return;
      katex.render(tex, el, { throwOnError: false, displayMode: true, trust: true, strict: false });
      el.querySelectorAll(".math-term").forEach((node) => {
        node.tabIndex = 0;
        node.setAttribute("role", "button");
        const open = (event) => {
          event.preventDefault();
          event.stopPropagation();
          const host = node.getAttribute("data-term") ? node : node.querySelector("[data-term]");
          openPopover(node, host ? host.getAttribute("data-term") : null, id);
        };
        node.addEventListener("click", open);
        node.addEventListener("keydown", (event) => {
          if (event.key === "Enter" || event.key === " ") open(event);
        });
      });
    });
  }

  root.RoughEdgeMath = { renderAll, closePopover };
})(window);
