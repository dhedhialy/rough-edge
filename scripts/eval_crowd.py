#!/usr/bin/env python3
"""Walk-forward evaluation of the crowd best-response strategy."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roughedge.backtest import equity_curve, strategy_returns
from roughedge.config import ANNUALIZATION, DEFAULT
from roughedge.crowd import build_crowd_strategy, flow_significance
from roughedge.data import asset_returns, load_closes
from roughedge.features import build_feature_panel
from roughedge.metrics import block_bootstrap_sharpe, deflated_sharpe, summarize

PRELOADED = ("SPY", "PLTR", "QQQ", "NVDA", "AAPL", "TSLA", "MSFT", "JPM", "BTC-USD")
# Previous headline count was 8. Conformal and crowd best-response are now reported rules.
N_TRIALS = 10


def periods_for(ticker: str) -> int:
    return ANNUALIZATION.get(ticker, 365 if ticker.endswith("-USD") else 252)


def load_close(ticker: str, research: pd.DataFrame) -> pd.Series:
    if ticker in research.columns and research[ticker].dropna().shape[0] >= 400:
        return research[ticker].dropna()
    payload = json.loads((ROOT / "site" / "data" / "universe" / f"{ticker}.json").read_text())
    return pd.Series(payload["c"], index=pd.to_datetime(payload["t"]), dtype=float).sort_index()


def evaluate(ticker: str, closes: pd.Series) -> dict:
    cfg = DEFAULT
    periods = periods_for(ticker)
    rets = asset_returns(closes)
    panel = build_feature_panel(rets, periods, cfg, w_max=1.0)
    crowd = build_crowd_strategy(rets, panel, periods, cfg.initial_train, cfg.embargo, kappa=cfg.jump_kappa)
    start = panel.index[min(cfg.initial_train, len(panel) - 2)]
    out = {"ticker": ticker, "kappa_crowd": crowd["kappa_crowd"], "n_probes": crowd["n_probes"], "strategies": {}}
    for name, weight in {
        "buy_hold": panel["w_bh"],
        "rough_hawkes": panel["w_closed"],
        "crowd_br": crowd["weight"],
    }.items():
        bt = strategy_returns(rets, weight, cost_bps=cfg.cost_bps)
        bt = bt.loc[bt.index >= start]
        stats = summarize(bt["net"], periods, bt["weight"])
        stats["final_10k"] = float(equity_curve(bt["net"], start=10000).iloc[-1])
        stats["bootstrap"] = block_bootstrap_sharpe(bt["net"], periods, cfg.bootstrap_samples, cfg.bootstrap_block, seed=7)
        stats["dsr"] = deflated_sharpe(bt["net"], periods, N_TRIALS)
        out["strategies"][name] = stats
    out["flow"] = flow_significance(crowd["forecast"], rets, start)
    out["start"] = str(pd.Timestamp(start).date())
    out["end"] = str(pd.Timestamp(rets.index[-1]).date())
    return out


def main() -> None:
    research = load_closes(ROOT / "data" / "raw" / "closes.csv")
    report = {"n_trials": N_TRIALS, "cost_bps": DEFAULT.cost_bps, "embargo": DEFAULT.embargo, "tickers": {}}
    for ticker in PRELOADED:
        closes = load_close(ticker, research)
        if closes.shape[0] < DEFAULT.initial_train + 120:
            print("skip", ticker, flush=True)
            continue
        print("eval", ticker, flush=True)
        report["tickers"][ticker] = evaluate(ticker, closes)
    path = ROOT / "results" / "crowd.json"
    path.write_text(json.dumps(report, indent=2))
    (ROOT / "site" / "data" / "crowd.json").write_text(json.dumps(report))
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
