"""Performance metrics, block bootstrap, and the deflated Sharpe ratio."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from roughedge.backtest import drawdown, equity_curve


def _ann_factor(periods: int) -> float:
    return float(periods)


def cagr(net: pd.Series, periods: int) -> float:
    net = net.dropna()
    if net.empty:
        return float("nan")
    wealth = float((1.0 + net).prod())
    years = len(net) / float(periods)
    if years <= 0 or wealth <= 0:
        return float("nan")
    return wealth ** (1.0 / years) - 1.0


def sharpe(net: pd.Series, periods: int) -> float:
    net = net.dropna()
    if len(net) < 3 or float(net.std(ddof=1)) == 0.0:
        return float("nan")
    return float(net.mean() / net.std(ddof=1) * math.sqrt(periods))


def sortino(net: pd.Series, periods: int) -> float:
    net = net.dropna()
    downside = net[net < 0]
    if len(downside) < 2 or float(downside.std(ddof=1)) == 0.0:
        return float("nan")
    return float(net.mean() / downside.std(ddof=1) * math.sqrt(periods))


def max_drawdown(net: pd.Series) -> float:
    eq = equity_curve(net)
    return float(drawdown(eq).min())


def calmar(net: pd.Series, periods: int) -> float:
    dd = abs(max_drawdown(net))
    if dd == 0:
        return float("nan")
    return cagr(net, periods) / dd


def summarize(net: pd.Series, periods: int, weights: pd.Series | None = None) -> dict[str, float]:
    out = {
        "cagr": cagr(net, periods),
        "sharpe": sharpe(net, periods),
        "sortino": sortino(net, periods),
        "max_dd": max_drawdown(net),
        "calmar": calmar(net, periods),
        "vol": float(net.dropna().std(ddof=1) * math.sqrt(periods)) if len(net.dropna()) > 2 else float("nan"),
        "n": int(net.dropna().shape[0]),
        "skew": float(net.dropna().skew()) if len(net.dropna()) > 3 else float("nan"),
        "kurtosis": float(net.dropna().kurtosis() + 3.0) if len(net.dropna()) > 3 else float("nan"),
    }
    if weights is not None:
        w = weights.reindex(net.index).dropna()
        out["avg_exposure"] = float(w.mean()) if len(w) else float("nan")
        out["turnover"] = float(w.diff().abs().mean()) if len(w) else float("nan")
    return out


def block_bootstrap_sharpe(
    net: pd.Series,
    periods: int,
    n_samples: int = 300,
    block: int = 21,
    seed: int = 0,
) -> dict[str, float]:
    """Stationary block bootstrap confidence interval for the Sharpe ratio."""
    x = net.dropna().to_numpy(dtype=float)
    n = x.size
    if n < block * 2:
        return {"sharpe": sharpe(net, periods), "ci_low": float("nan"), "ci_high": float("nan")}
    rng = np.random.default_rng(seed)
    stats_s = np.empty(n_samples)
    n_blocks = int(math.ceil(n / block))
    for i in range(n_samples):
        starts = rng.integers(0, n - block + 1, size=n_blocks)
        sample = np.concatenate([x[s : s + block] for s in starts])[:n]
        sd = sample.std(ddof=1)
        stats_s[i] = 0.0 if sd == 0 else sample.mean() / sd * math.sqrt(periods)
    return {
        "sharpe": sharpe(net, periods),
        "ci_low": float(np.quantile(stats_s, 0.025)),
        "ci_high": float(np.quantile(stats_s, 0.975)),
    }


def deflated_sharpe(
    net: pd.Series,
    periods: int,
    n_trials: int,
    sr_benchmark: float = 0.0,
) -> dict[str, float]:
    """Deflated Sharpe ratio of Bailey and Lopez de Prado (2014).

    ``n_trials`` is the number of strategy configurations inspected.
    The returned probability is the PSR evaluated at the expected maximum
    Sharpe under the null of zero skill across those trials.
    """
    x = net.dropna().to_numpy(dtype=float)
    n = x.size
    if n < 10:
        return {"dsr": float("nan"), "sr0": float("nan"), "sharpe_ann": float("nan")}
    sr = float(x.mean() / x.std(ddof=1))  # per-period Sharpe
    skew = float(stats.skew(x, bias=False))
    kurt = float(stats.kurtosis(x, fisher=False, bias=False))
    # Expected maximum Sharpe under the null, per period.
    euler = 0.5772156649
    n_trials = max(int(n_trials), 1)
    z1 = stats.norm.ppf(1.0 - 1.0 / n_trials)
    z2 = stats.norm.ppf(1.0 - 1.0 / n_trials * math.exp(-1.0))
    # Variance of the Sharpe estimator under normality is about 1/n;
    # the null Sharpe scale uses the observed non-normality adjustment below.
    sr_var = (1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr) / max(n - 1, 1)
    sr_var = max(sr_var, 1e-12)
    sr0 = math.sqrt(sr_var) * ((1.0 - euler) * z1 + euler * z2)
    # Compare annualized? Keep both in per-period units; report annualized Sharpe separately.
    denom = math.sqrt(max(1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr, 1e-12))
    z = (sr - sr0) * math.sqrt(n - 1) / denom
    dsr = float(stats.norm.cdf(z))
    return {
        "dsr": dsr,
        "sr0_ann": float(sr0 * math.sqrt(periods)),
        "sharpe_ann": float(sr * math.sqrt(periods)),
        "n_trials": float(n_trials),
        "skew": skew,
        "kurtosis": kurt,
    }


def subperiod_table(
    net: pd.Series,
    periods: int,
    edges: tuple[str, ...] = ("2013-01-01", "2017-01-01", "2020-01-01", "2023-01-01", "2027-01-01"),
) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    start = net.index.min()
    bounds = [start] + [pd.Timestamp(e) for e in edges]
    for a, b in zip(bounds[:-1], bounds[1:]):
        sl = net[(net.index >= a) & (net.index < b)]
        if len(sl) < 40:
            continue
        rows.append(
            {
                "start": str(pd.Timestamp(a).date()),
                "end": str(pd.Timestamp(sl.index.max()).date()),
                "cagr": cagr(sl, periods),
                "sharpe": sharpe(sl, periods),
                "max_dd": max_drawdown(sl),
            }
        )
    return rows
