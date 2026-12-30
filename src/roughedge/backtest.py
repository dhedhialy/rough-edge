"""Causal backtest with proportional transaction costs."""

from __future__ import annotations

import numpy as np
import pandas as pd


def strategy_returns(
    asset_returns: pd.Series,
    weights: pd.Series,
    cost_bps: float = 5.0,
) -> pd.DataFrame:
    """Apply weights decided at the previous close.

    ``weights[t]`` is the exposure chosen at the close of day t and held
    over day t+1. Cost is charged on the absolute change in weight at the
    decision close, in return units (5 bps = 0.0005 per unit turnover).
    """
    aligned = pd.concat(
        [asset_returns.rename("asset"), weights.rename("weight")],
        axis=1,
    ).dropna()
    held = aligned["weight"].shift(1)
    turnover = aligned["weight"].diff().abs().shift(1)
    cost = turnover.fillna(0.0) * (cost_bps * 1.0e-4)
    gross = held * aligned["asset"]
    net = gross - cost.fillna(0.0)
    out = pd.DataFrame(
        {
            "asset": aligned["asset"],
            "weight": held,
            "turnover": turnover.fillna(0.0),
            "gross": gross,
            "cost": cost.fillna(0.0),
            "net": net,
        },
        index=aligned.index,
    )
    return out.dropna(subset=["net"])


def equity_curve(net_returns: pd.Series, start: float = 1.0) -> pd.Series:
    return start * (1.0 + net_returns.fillna(0.0)).cumprod()


def drawdown(equity: pd.Series) -> pd.Series:
    peak = equity.cummax()
    return equity / peak - 1.0
