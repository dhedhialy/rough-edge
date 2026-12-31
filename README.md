# RoughEdge

Rough-volatility and Hawkes exposure control, with a neural residual and an order-timing calculator.

Live site: https://dhedhialy.github.io/rough-edge/

Research and simulation only. Not investment advice.

![SPY walk-forward equity](site/assets/readme-figure.png)

## Results

Daily prices through 2026-12-30. Costs are 5 bps per side. Evaluation starts after a 756-day training window. The unlevered Rough-Hawkes rule does not beat buy-and-hold on CAGR for SPY or QQQ. Its advantage, where it has one, is drawdown and Sharpe. Plain volatility targeting has a higher SPY Sharpe than Rough-Hawkes. The neural residual reduces exposure and drawdown and gives up CAGR.

| Asset | Buy-hold CAGR | Buy-hold Sharpe | Buy-hold max DD | Rough-Hawkes CAGR | Rough-Hawkes Sharpe | Rough-Hawkes max DD | 1.5× Rough-Hawkes CAGR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SPY | 14.11% | 0.868 | -33.7% | 10.83% | 0.921 | -18.3% | 13.87% |
| QQQ | 18.95% | 0.928 | -35.1% | 15.34% | 0.998 | -24.5% | 19.32% |
| IWM | 9.63% | 0.537 | -41.1% | 4.70% | 0.377 | -29.4% | 2.60% |
| EFA | 7.11% | 0.495 | -34.2% | 5.30% | 0.425 | -31.1% | 5.88% |
| TLT | -0.01% | 0.071 | -48.4% | 0.89% | 0.137 | -33.5% | 2.00% |
| GLD | 5.12% | 0.381 | -38.6% | 2.38% | 0.386 | -29.7% | 2.26% |
| BTC-USD | 52.91% | 0.972 | -83.4% | 45.92% | 0.932 | -80.7% | 50.22% |

Neural policy on SPY: CAGR 4.65%, Sharpe 0.862, max DD -9.0%. The base networks have 49,287 trainable parameters. A wide diagnostic with 417,799 parameters had SPY Sharpe 0.860, versus 0.862 for the base neural policy. The wider model did not generalize better.

Execution simulation, 30 Hawkes paths: TWAP 172.3 bps, VWAP 178.2 bps, Almgren-Chriss 185.3 bps, Hawkes dynamic program 164.1 bps. The dynamic program saves about 8.2 bps versus TWAP. VWAP and this Almgren-Chriss implementation do not beat TWAP under the simulated impact model.

The exponential Hawkes fit is rejected by a time-rescaling KS test on SPY (p = 0.0002). The intensity is still used as a causal state variable, and the rejection is reported on the site.

## Reproduce

```bash
python -m pip install -r requirements.txt
python scripts/run_pipeline.py
python scripts/export_universe.py
python -m pytest -q
python -m http.server 8000 --directory site
```

The browser tester is `site/try.html`. `tests/test_parity.py` checks that the JavaScript closed-form controller matches Python. `tests/test_onnx.py` checks the exported policy.

## Credits

- [TradingView Lightweight Charts](https://github.com/tradingview/lightweight-charts), Apache-2.0. Charts by TradingView: https://www.tradingview.com/
- [ONNX Runtime Web](https://github.com/microsoft/onnxruntime), MIT.
- [KaTeX](https://github.com/KaTeX/KaTeX), MIT.

## Author

Aly Dhedhi. Computational biology, including work with collaborators at Tsinghua, and Mantis at MIT CSAIL. [github.com/DHEDHiAly](https://github.com/DHEDHiAly) · [sites.mit.edu/alydhedhi](https://sites.mit.edu/alydhedhi)

## Conformal overlay

The conformal Rough-Hawkes rule shrinks exposure when the recent forecast-error band is wide. On the evaluation window it does not beat Rough-Hawkes. SPY: CAGR 4.6%, Sharpe 0.87, max DD -9.5%, coverage 89.8%. QQQ: CAGR 6.6%, Sharpe 0.95, max DD -12.8%, coverage 89.5%.
