# LinkedIn draft

Most of my work is computational biology at Tsinghua, and I work on Mantis at MIT CSAIL. RoughEdge is a side project that uses the same habits on market data: stochastic models, inspectable pieces, and tests that can reject a result.

Volatility is rough, and large moves cluster. I combine a rough-kernel volatility forecast with a Hawkes intensity into one continuous exposure, from a jump-augmented Kelly objective. A conformal overlay then shrinks that exposure when the volatility forecast has recently been wrong. The test is walk-forward, with costs.

Three results, stated plainly:

- On SPY, buy-and-hold compounded at 14.1% with a -33.7% drawdown. Unlevered Rough-Hawkes compounded at 10.8%, with Sharpe 0.92 versus 0.87 and a -18.3% drawdown. That is a risk result, not a return edge.
- The conformal overlay kept about 90% coverage of its error band, and it cut SPY CAGR to 4.6% with a -9.5% drawdown. It did not beat Rough-Hawkes.
- In simulation, the Hawkes-aware execution schedule saved about 8 bps versus TWAP. VWAP and the Almgren-Chriss schedule used here did not.

Live chart: https://dhedhialy.github.io/rough-edge/

Research only. Not investment advice.
