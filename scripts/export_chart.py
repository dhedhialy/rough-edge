#!/usr/bin/env python3
"""Export daily walk-forward returns and positions for the homepage chart."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roughedge.backtest import strategy_returns
from roughedge.config import ANNUALIZATION, DEFAULT
from roughedge.crowd import build_crowd_strategy
from roughedge.conformal import (
    conformal_rough_hawkes_weight,
    empirical_coverage,
    forecast_error_scores,
    rolling_conformal_width,
)
from roughedge.data import asset_returns, load_closes
from roughedge.features import build_feature_panel
from roughedge.metrics import summarize
from roughedge.research import run_neural_asset

PRELOADED = ("SPY", "PLTR", "QQQ", "NVDA", "AAPL", "TSLA", "MSFT", "JPM", "BTC-USD")
RESEARCH = ("SPY", "QQQ", "IWM", "EFA", "TLT", "GLD", "BTC-USD")

STRATEGIES = (
    "buy_hold",
    "vol_target",
    "rough_only",
    "hawkes_only",
    "rough_hawkes",
    "rough_hawkes_lev",
    "conformal_rh",
    "neural_policy",
    "crowd_br",
)


def _round_list(values: pd.Series, digits: int = 6) -> list[float | None]:
    out: list[float | None] = []
    for value in values.to_numpy(dtype=float):
        out.append(None if not np.isfinite(value) else round(float(value), digits))
    return out


def periods_for(ticker: str) -> int:
    return ANNUALIZATION.get(ticker, 365 if ticker.endswith("-USD") else 252)


def load_universe_close(ticker: str) -> pd.Series:
    path = ROOT / "site" / "data" / "universe" / f"{ticker}.json"
    payload = json.loads(path.read_text())
    series = pd.Series(payload["c"], index=pd.to_datetime(payload["t"]), name=ticker, dtype=float)
    return series.sort_index()


def export_ticker(ticker: str, closes: pd.Series, include_neural: bool) -> dict:
    cfg = DEFAULT
    periods = periods_for(ticker)
    rets = asset_returns(closes)
    panel = build_feature_panel(rets, periods, cfg, w_max=1.0)
    panel_lev = build_feature_panel(rets, periods, cfg, w_max=cfg.w_max_levered)
    scores = forecast_error_scores(rets, panel["rough_vol"])
    width = rolling_conformal_width(scores, window=252, alpha=0.10)
    weights = {
        "buy_hold": panel["w_bh"],
        "vol_target": panel["w_vol"],
        "rough_only": panel["w_rough"],
        "hawkes_only": panel["w_hawkes"],
        "rough_hawkes": panel["w_closed"],
        "rough_hawkes_lev": panel_lev["w_closed"],
        "conformal_rh": conformal_rough_hawkes_weight(panel["w_closed"], panel["rough_vol"], width),
    }
    crowd = build_crowd_strategy(rets, panel, periods, cfg.initial_train, cfg.embargo, kappa=cfg.jump_kappa)
    weights["crowd_br"] = crowd["weight"]
    if include_neural:
        neural = run_neural_asset(
            panel, rets, ticker, cfg, w_max=1.0,
            hidden=cfg.neural_hidden, layers=cfg.neural_layers,
            seeds=cfg.seeds, record_monitor=False,
        )
        weights["neural_policy"] = neural["weights"]
    start = panel.index[min(cfg.initial_train, len(panel) - 2)]
    payload = {
        "ticker": ticker,
        "periods": periods,
        "start": str(pd.Timestamp(start).date()),
        "dates": [],
        "strategies": {},
        "coverage": empirical_coverage(rets, panel["rough_vol"], width),
        "gamma": float(panel["gamma_rh"].iloc[-1]),
        "hurst_median": float(panel["hurst"].median(skipna=True)),
    }
    fits = panel.attrs.get("hawkes_fits", pd.DataFrame())
    if isinstance(fits, pd.DataFrame) and len(fits):
        last = fits.iloc[-1]
        payload["hawkes"] = {
            "mu": float(last["mu"]),
            "alpha": float(last["alpha"]),
            "beta": float(last["beta"]),
            "branching": float(last["branching"]),
        }
    aligned_index = None
    series_map = {}
    for name, weight in weights.items():
        bt = strategy_returns(rets, weight, cost_bps=cfg.cost_bps)
        bt = bt.loc[bt.index >= start]
        series_map[name] = bt
        aligned_index = bt.index if aligned_index is None else aligned_index.intersection(bt.index)
    payload["dates"] = [str(pd.Timestamp(i).date()) for i in aligned_index]
    payload["close"] = _round_list(closes.reindex(aligned_index), 4)
    payload["rv"] = _round_list(panel["ewma_vol"].reindex(aligned_index), 6)
    payload["rough"] = _round_list(panel["rough_vol"].reindex(aligned_index), 6)
    payload["intensity"] = _round_list(panel["hawkes"].reindex(aligned_index), 6)
    payload["crowd_pos"] = _round_list(crowd["positioning"].reindex(aligned_index), 4)
    payload["crowd_crowd"] = _round_list(crowd["crowding"].reindex(aligned_index), 4)
    payload["kappa_crowd"] = crowd["kappa_crowd"]
    metrics = {}
    for name, bt in series_map.items():
        bt = bt.loc[aligned_index]
        payload["strategies"][name] = {
            "ret": _round_list(bt["net"]),
            "w": _round_list(bt["weight"], 4),
        }
        metrics[name] = summarize(bt["net"], periods, bt["weight"])
    payload["metrics"] = metrics
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-neural", action="store_true")
    parser.add_argument("--neural-only-preloaded", action="store_true")
    args = parser.parse_args()
    research = load_closes(ROOT / "data" / "raw" / "closes.csv")
    universe = json.loads((ROOT / "site" / "data" / "universe.json").read_text())
    tickers = list(dict.fromkeys([*PRELOADED, *RESEARCH, *universe.get("tickers", [])]))
    out_dir = ROOT / "site" / "data" / "chart"
    out_dir.mkdir(parents=True, exist_ok=True)
    index = {
        "tickers": [],
        "preloaded": list(PRELOADED),
        "strategies": list(STRATEGIES),
        "asof": None,
        "notes": {
            "PLTR": "Palantir listed on 2020-09-30, so its chart starts later than the 2010 histories."
        },
    }
    summary = {"conformal": {}}
    for ticker in tickers:
        if ticker in research.columns and research[ticker].dropna().shape[0] >= 400:
            closes = research[ticker]
        else:
            path = ROOT / "site" / "data" / "universe" / f"{ticker}.json"
            if not path.exists():
                continue
            closes = load_universe_close(ticker)
        if closes.dropna().shape[0] < DEFAULT.initial_train + 120:
            print(f"skip {ticker}: history too short", flush=True)
            continue
        include_neural = (not args.skip_neural) and (
            ticker in PRELOADED or not args.neural_only_preloaded
        )
        if args.skip_neural:
            include_neural = False
        print(f"chart {ticker} neural={include_neural}", flush=True)
        payload = export_ticker(ticker, closes, include_neural=include_neural)
        existing = out_dir / f"{ticker}.json"
        if not include_neural and existing.exists():
            previous = json.loads(existing.read_text())
            if "neural_policy" in previous.get("strategies", {}):
                payload["strategies"]["neural_policy"] = previous["strategies"]["neural_policy"]
                if "neural_policy" in previous.get("metrics", {}):
                    payload["metrics"]["neural_policy"] = previous["metrics"]["neural_policy"]
        (out_dir / f"{ticker}.json").write_text(json.dumps(payload, separators=(",", ":")))
        index["tickers"].append(ticker)
        index["asof"] = payload["dates"][-1]
        summary["conformal"][ticker] = {
            "coverage": payload["coverage"],
            "metrics": payload["metrics"].get("conformal_rh"),
            "gamma": payload["gamma"],
            "hurst_median": payload["hurst_median"],
            "hawkes": payload.get("hawkes"),
        }
    (ROOT / "site" / "data" / "chart" / "index.json").write_text(json.dumps(index))
    spy = json.loads((ROOT / "site" / "data" / "chart" / "SPY.json").read_text())
    demo = {
        "ticker": "SPY",
        "periods": spy["periods"],
        "dates": spy["dates"],
        "close": spy.get("close"),
        "rv": spy.get("rv"),
        "rough": spy.get("rough"),
        "intensity": spy.get("intensity"),
        "crowd_pos": spy.get("crowd_pos"),
        "crowd_crowd": spy.get("crowd_crowd"),
        "strategies": {
            "buy_hold": spy["strategies"]["buy_hold"],
            "rough_hawkes": spy["strategies"]["rough_hawkes"],
            "crowd_br": spy["strategies"].get("crowd_br"),
        },
    }
    (ROOT / "site" / "data" / "spy-demo.js").write_text("window.SPY_DEMO=" + json.dumps(demo, separators=(",", ":")) + ";\n")
    (ROOT / "results" / "conformal.json").write_text(json.dumps(summary, indent=2))
    print("wrote chart data", flush=True)


if __name__ == "__main__":
    main()
