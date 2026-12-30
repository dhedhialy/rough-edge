"""Truncated path signatures used as causal sequence features.

For a path with channels (time, cumulative return, log realized vol), the
depth-2 signature contains the increments and the pairwise Levy areas.
Only the trailing window ending at t is used, so the feature is causal.
"""

from __future__ import annotations

import numpy as np


def depth2_signature(path: np.ndarray) -> np.ndarray:
    """Depth-2 signature of a path with shape (T, d).

    Returns a vector of length d + d*d: level-1 increments followed by
    level-2 iterated integrals S^{ij} = sum_k X^i_k * dX^j_k, using the
    left Riemann sum (Chen identity, piecewise linear path).
    """
    x = np.asarray(path, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2:
        d = 1 if x.ndim < 2 else x.shape[1]
        return np.zeros(d + d * d)
    dx = np.diff(x, axis=0)
    level1 = x[-1] - x[0]
    # Left points of each segment, relative to the path start.
    left = x[:-1] - x[0]
    level2 = left.T @ dx
    return np.concatenate([level1, level2.reshape(-1)])


def rolling_signatures(
    returns: np.ndarray,
    log_vol: np.ndarray,
    window: int,
) -> np.ndarray:
    """Causal depth-2 signatures. Row t uses observations (t-window, t]."""
    n = returns.shape[0]
    d = 3
    out = np.full((n, d + d * d), np.nan)
    cum = np.cumsum(np.nan_to_num(returns, nan=0.0))
    lv = np.nan_to_num(log_vol, nan=0.0)
    for t in range(window, n):
        sl = slice(t - window, t + 1)
        time = np.linspace(0.0, 1.0, window + 1)
        path = np.column_stack([time, cum[sl] - cum[t - window], lv[sl]])
        out[t] = depth2_signature(path)
    return out
