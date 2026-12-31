# RoughEdge: rough volatility, self-exciting jumps, and exposure

Aly Dhedhi  
Computational biology, with Mantis at MIT CSAIL

Research note. Simulated and historical backtests only. Not investment advice.

## Abstract

This note studies a long-only exposure rule that combines a rough-volatility forecast with a Hawkes intensity of clustered large moves. The closed-form weight maximizes a jump-augmented Kelly objective. A neural stochastic-volatility model and a residual exposure policy are trained walk-forward and compared with the closed form. A separate calculation studies child-order timing when liquidity is self-exciting.

## 1. Rough volatility

Let \(\sigma_t\) be a short realized volatility. The Hurst exponent of \(X_t=\log\sigma_t\) is estimated from

\[
\mathbb{E}|X_{t+k}-X_t|^2 \propto k^{2H}.
\]

The forecast is the normalized kernel smoother \(w_k\propto k^{H-1}\). Estimates at date \(t\) use observations through \(t\).

## 2. Hawkes intensity

An event occurs when \(|r_t|\) exceeds two times a slow volatility known at \(t-1\). The intensity is

\[
\lambda_t=\mu+\sum_{t_i\le t}\alpha e^{-\beta(t-t_i)},
\]

with \(\alpha<\beta\). Parameters are refit on past events. A time-rescaling Kolmogorov–Smirnov test is reported; rejection means the exponential specification is incomplete, even if the intensity is still a useful state variable.

## 3. Exposure

With shrunk drift \(\tilde\mu_t\), jump scale \(\nu_t\), and

\[
m_t^2=\hat\sigma_t^2+\kappa\lambda_t\nu_t^2,
\]

the unconstrained maximizer of \(\tilde\mu w-(\gamma/2)m^2 w^2\) is \(\tilde\mu/(\gamma m^2)\). The multiplier \(\gamma\) is the median full-Kelly ratio on the initial training window and is then frozen. The long-only weight is clipped to \([0,w_{\max}]\), with \(w_{\max}\in\{1,1.5\}\) reported separately.

## 4. Neural model

A recurrent encoder produces drift, rough diffusion, and intensity. The daily likelihood is the Euler–Maruyama Gaussian transition plus the point-process likelihood of the event indicator. A signature discrepancy term is added with a small weight. The policy outputs a residual on the closed-form weight and is trained by differentiable log growth with a CVaR penalty. Walk-forward folds use an embargo. Three seeds are averaged, and ensemble disagreement shrinks the residual.

## 5. Monitoring

Each retrain records parameter counts, gradient and update norms, and relative weight drift. A candidate is promoted only if a Diebold–Mariano test on held-out loss has \(p<0.05\) and a positive effect, and the weight change is material. Calibration, PSI, CUSUM, and Page–Hinkley statistics are logged.

## 6. Execution

Temporary impact declines with Hawkes order-flow intensity. The child-order schedule is solved by dynamic programming and compared with TWAP, VWAP, and Almgren–Chriss in simulation.

## 7. Results, stated without promotion

On SPY, from the post-training sample through 2026-12-30, buy-and-hold CAGR is 14.11% with Sharpe 0.868 and maximum drawdown -33.7%. Unlevered Rough-Hawkes CAGR is 10.83%, Sharpe 0.921, drawdown -18.3%. The 1.5× rule CAGR is 13.87%. The neural residual CAGR is 4.65% with drawdown -9.0%. QQQ is the one equity index where the capped-leverage rule slightly exceeds buy-and-hold CAGR (19.32% versus 18.95%), with a smaller drawdown. IWM, EFA, and GLD do not show a return edge. The Hawkes execution program saves about 8 bps versus TWAP in the reported simulation. VWAP and the Almgren-Chriss schedule used here are worse than TWAP in that simulation.

## 8. Limitations

Daily data, a small neural model, and a rejected or imperfect point-process fit are material limitations. Historical Sharpe ratios are not a promise of future returns. The wide network is an overfitting diagnostic, not a selected strategy.
