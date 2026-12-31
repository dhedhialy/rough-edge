"""Causal conformal scaling of the Rough-Hawkes exposure.

The rough-volatility forecast made at the previous close is compared with
the absolute return realized today. The nonconformity score is the absolute
forecast error. At the close of day t, the calibration set is the previous
``window`` scores, all known at t. The conformal quantile uses the finite
sample rank ceil((n+1)(1-alpha)).

Exposure is then

    w_t = w_t^{RH} * sigma_t / (sigma_t + q_t),

so a wide recent error band shrinks the position. Daily returns are not
exchangeable, so the nominal 90% level is a design target. Realized coverage
is measured and reported rather than assumed.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def conformal_quantile(scores: np.ndarray, alpha: float = 0.10) -> float:
    """Finite-sample conformal quantile of absolute residuals."""
    clean = np.asarray(scores, dtype=float)
    clean = clean[np.isfinite(clean)]
    n = clean.size
    if n < 20:
        return float("nan")
    rank = int(math.ceil((n + 1) * (1.0 - alpha)))
    rank = min(max(rank, 1), n)
    return float(np.partition(clean, rank - 1)[rank - 1])


def forecast_error_scores(returns: pd.Series, rough_vol: pd.Series) -> pd.Series:
    """Score known at the close: | |r_t| - forecast made at t-1 |."""
    forecast_prev = rough_vol.shift(1)
    return (returns.abs() - forecast_prev).abs()


def rolling_conformal_width(
    scores: pd.Series,
    window: int = 252,
    alpha: float = 0.10,
) -> pd.Series:
    """Width at t uses scores through t only."""
    values = scores.to_numpy(dtype=float)
    out = np.full(values.shape, np.nan)
    for t in range(len(values)):
        start = max(0, t - window + 1)
        out[t] = conformal_quantile(values[start : t + 1], alpha=alpha)
    return pd.Series(out, index=scores.index, name="conformal_width")


def conformal_rough_hawkes_weight(
    base_weight: pd.Series,
    rough_vol: pd.Series,
    width: pd.Series,
    w_max: float = 1.0,
) -> pd.Series:
    """Shrink the Rough-Hawkes weight by forecast uncertainty."""
    scale = rough_vol / (rough_vol + width)
    weight = (base_weight * scale).clip(lower=0.0, upper=w_max)
    return weight.fillna(0.0)


def empirical_coverage(
    returns: pd.Series,
    rough_vol: pd.Series,
    width: pd.Series,
) -> float:
    """Fraction of next-day absolute-return errors inside the band set today."""
    future_error = (returns.shift(-1).abs() - rough_vol).abs()
    aligned = pd.concat([future_error.rename("e"), width.rename("q")], axis=1).dropna()
    if aligned.empty:
        return float("nan")
    return float((aligned["e"] <= aligned["q"]).mean())
