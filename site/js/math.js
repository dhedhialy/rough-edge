(function (root) {
  const GLOSSARY = {
    E: { name: "Expectation", text: "An average over the random outcomes the model considers. Here it averages the squared change in log volatility across many days." },
    X: { name: "Log volatility", text: "X is the logarithm of realized volatility. Taking the log makes proportional volatility changes comparable." },
    k: { name: "Lag", text: "k is how many days apart two volatility readings are. The roughness estimate compares changes over several lags." },
    H: { name: "Hurst exponent", text: "H measures how rough the volatility path is. Values below 0.5 mean volatility is rougher than a random walk. On SPY the median walk-forward estimate is about 0.25." },
    sigmahat: { name: "Volatility forecast", text: "The model's forecast of the next volatility, built from recent realized volatility with rough-kernel weights." },
    sum: { name: "Summation", text: "The summation adds the listed terms. In the Hawkes equation it adds the effect of every past jump. In the rough-kernel forecast it adds weighted past log-volatility readings." },
    w_k: { name: "Kernel weight", text: "w_k is the weight on the volatility reading k days ago. Weights are proportional to k to the power H−1, so recent days count more, and a smaller H concentrates the weight even more tightly on the present." },
    lambda: { name: "Hawkes intensity", text: "λ(t) is the model's intensity of large-move events at time t. It rises after a jump and then decays. On the latest SPY fit, the baseline intensity is about 0.018 events per day." },
    mu: { name: "Baseline intensity", text: "μ is the background rate of large moves, before counting the extra intensity left by recent jumps. The latest SPY fit is about 0.018." },
    alpha: { name: "Jump boost", text: "α is how much one large move raises the intensity. The latest SPY fit is about 0.072." },
    beta: { name: "Decay rate", text: "β is how fast that extra intensity fades. The latest SPY fit is about 0.100 per day, so the boost halves in about a week. The branching ratio α/β is about 0.72, below 1, so the process stays stable." },
    t_i: { name: "Jump time", text: "t_i is the day of a past large move. Only jumps on or before today enter today's intensity." },
    m2: { name: "Jump-augmented risk", text: "m² is the variance used for sizing: ordinary forecast variance plus an extra term for clustered jumps." },
    kappa: { name: "Jump weight", text: "κ scales how much Hawkes intensity adds to risk. It is locked at 1 before the test period." },
    nu: { name: "Jump size", text: "ν is the typical size of a large-move day, measured from past event days only." },
    w: { name: "Exposure", text: "w is the fraction of the portfolio held in the asset. 1 means fully invested. The capped rule may go up to 1.5." },
    mutilde: { name: "Shrunk drift", text: "The expanding average daily return, pulled toward zero so a short history cannot imply a huge edge." },
    gamma: { name: "Kelly multiplier", text: "γ is a fractional-Kelly scale frozen from the initial training window. On SPY it is about 3.9, so full Kelly is scaled down before the long-only cap." },
    clip: { name: "Clip", text: "Clipping keeps the exposure between 0 and the maximum. The rule does not short, and the unlevered rule does not borrow." },
    wmax: { name: "Exposure cap", text: "w_max is 1 for the unlevered rules and 1.5 for the capped-leverage rules." },
    q: { name: "Conformal width", text: "q is the recent conformal error band of the volatility forecast. A wider band means the forecast has recently been less reliable." },
    dX: { name: "Price increment", text: "dX is the change in log price over the next instant in the neural stochastic-volatility model." },
    dt: { name: "Time step", text: "dt is one time step. In this daily study the step is one trading day." },
    dW: { name: "Brownian shock", text: "dW is the random diffusion shock. Its scale is set by the volatility forecast." },
    theta: { name: "Network parameters", text: "θ denotes the trained weights of the neural encoder and heads. The reported networks have 49,287 parameters in total." },
    L: { name: "Training loss", text: "The loss adds the Gaussian forecast error, the jump-event likelihood, and a small signature discrepancy." },
    eta: { name: "Temporary impact", text: "η is the temporary market-impact coefficient. In the execution model it falls when Hawkes order-flow intensity is high." },
    V: { name: "Value function", text: "V is the remaining execution cost from the current time and inventory. The dynamic program chooses the trade that minimizes it." },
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
    "eq-exec": `${term("eta", "\\eta")}(${term("lambda", "\\lambda")})=${term("eta", "\\eta_0")}(${term("mu", "\\mu")}/${term("lambda", "\\lambda")})^{0.7},\\qquad ${term("V", "V_t")}(q)=\\min_{0\\le v\\le q}\\big[${term("eta", "\\eta")}(${term("lambda", "\\lambda_t")})v^2+${term("V", "V_{t+1}")}(q-v)\\big]`,
  };

  function closePopover() {
    document.querySelectorAll(".math-term.active").forEach((el) => el.classList.remove("active"));
    const pop = document.getElementById("math-popover");
    if (pop) pop.hidden = true;
  }

  function openPopover(target, id) {
    const entry = GLOSSARY[id];
    if (!entry) return;
    closePopover();
    target.classList.add("active");
    const pop = document.getElementById("math-popover");
    pop.hidden = false;
    pop.innerHTML = `<button type="button" class="pop-close" aria-label="Close">Close</button><strong>${entry.name}</strong><p>${entry.text}</p>`;
    const rect = target.getBoundingClientRect();
    const top = Math.min(window.innerHeight - 180, rect.bottom + 8);
    const left = Math.min(window.innerWidth - 280, Math.max(12, rect.left));
    pop.style.top = `${Math.max(12, top)}px`;
    pop.style.left = `${left}px`;
    pop.querySelector(".pop-close").addEventListener("click", closePopover);
  }

  function renderAll() {
    if (!root.katex) return;
    Object.entries(EQUATIONS).forEach(([id, tex]) => {
      const el = document.getElementById(id);
      if (!el) return;
      katex.render(tex, el, { throwOnError: false, displayMode: true, trust: true, strict: false });
      el.querySelectorAll(".math-term").forEach((node) => {
        node.tabIndex = 0;
        const open = (event) => {
          event.preventDefault();
          event.stopPropagation();
          openPopover(node, node.dataset.term);
        };
        node.addEventListener("click", open);
        node.addEventListener("keydown", (event) => {
          if (event.key === "Enter" || event.key === " ") open(event);
        });
      });
    });
    document.addEventListener("click", (event) => {
      const pop = document.getElementById("math-popover");
      if (!pop || pop.hidden) return;
      if (pop.contains(event.target) || event.target.closest(".math-term")) return;
      closePopover();
    });
  }

  root.RoughEdgeMath = { renderAll, closePopover };
})(window);
