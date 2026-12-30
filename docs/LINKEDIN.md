# LinkedIn draft

Most of my work at MIT CSAIL is computational biology: single-cell data, and generative models that stay interpretable enough to say what the evidence can support. RoughEdge is a side project that uses the same habits on market data.

Volatility is rough, and large moves cluster. I combine a rough-kernel volatility forecast with a Hawkes intensity into one continuous exposure, from a jump-augmented Kelly objective, then let a small neural residual correct that baseline. The test is walk-forward, with costs, an embargo, and a retrain gate.

Three results, stated plainly:

- On SPY, buy-and-hold compounded at 14.1% with a -33.7% drawdown. Unlevered Rough-Hawkes compounded at 10.8%, with Sharpe 0.92 versus 0.87 and a -18.3% drawdown. That is a risk result, not a return edge.
- The neural residual did not beat the closed form on SPY CAGR. It cut the drawdown to -9.0% and the CAGR to 4.7%. A wider network did not improve out-of-sample Sharpe.
- In simulation, the Hawkes-aware execution schedule saved about 8 bps versus TWAP. VWAP and the Almgren-Chriss schedule used here did not.

Live note and tester: https://dhedhialy.github.io/rough-edge/

Research only. Not investment advice.
