"""Causal rough-volatility features.

Realized volatility is the rolling standard deviation of close-to-close
returns. The Hurst exponent of log realized volatility is estimated from
the structure function

    E[|X_{t+k} - X_t|^2] ~ k^{2H}.

The one-step forecast is a normalized rough-kernel smoother with weights
proportional to k^{H-1}, the discrete analogue of a Volterra kernel with
a rough singularity. All estimates at date t use observations up to t.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def realized_vol(returns: pd.Series, window: int = 20) -> pd.Series:
    """Rolling close-to-close realized volatility, not annualized."""
    vol = returns.rolling(window, min_periods=window).std(ddof=1)
    return vol


def ewma_vol(returns: pd.Series, span: int = 20) -> pd.Series:
    """RiskMetrics-style EWMA volatility, causal, not annualized."""
    var = returns.pow(2).ewm(span=span, adjust=False, min_periods=span).mean()
    return np.sqrt(var)


def estimate_hurst(log_vol: np.ndarray, max_lag: int = 20) -> float:
    """Estimate H from the second-order structure function.

    Returns a value clipped to (0.05, 0.49) so the kernel remains rough
    and integrable in the usual rough-volatility range. If the regression
    is ill-conditioned, returns 0.10.
    """
    x = np.asarray(log_vol, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < max_lag + 30:
        return 0.10
    lags = np.arange(1, max_lag + 1)
    moments = []
    for lag in lags:
        diff = x[lag:] - x[:-lag]
        moments.append(float(np.mean(diff * diff)))
    moments_arr = np.asarray(moments)
    if np.any(moments_arr <= 0) or not np.all(np.isfinite(moments_arr)):
        return 0.10
    slope = np.polyfit(np.log(lags), np.log(moments_arr), 1)[0]
    hurst = float(slope / 2.0)
    if not np.isfinite(hurst):
        return 0.10
    return float(np.clip(hurst, 0.05, 0.49))


def rough_kernel_weights(hurst: float, window: int) -> np.ndarray:
    """Weights w_k ∝ k^{H-1} for lags k = 1..window, normalized to sum to 1.

    Lag 1 is the most recent observation. The exponent H-1 is negative, so
    recent observations dominate, and smaller H concentrates weight more
    sharply near the present — the rough-kernel property.
    """
    lags = np.arange(1, window + 1, dtype=float)
    raw = lags ** (hurst - 1.0)
    total = float(raw.sum())
    if total <= 0 or not np.isfinite(total):
        weights = np.zeros(window)
        weights[0] = 1.0
        return weights
    return raw / total


def rolling_hurst(log_vol: pd.Series, window: int = 252) -> pd.Series:
    """Causal rolling Hurst estimate of log realized volatility."""
    values = log_vol.to_numpy(dtype=float)
    out = np.full(values.shape, np.nan)
    for t in range(window, len(values) + 1):
        segment = values[t - window : t]
        if np.isfinite(segment).sum() < window // 2:
            continue
        out[t - 1] = estimate_hurst(segment)
    return pd.Series(out, index=log_vol.index, name="hurst")


def rough_vol_forecast(
    log_vol: pd.Series,
    hurst: pd.Series,
    window: int = 64,
) -> pd.Series:
    """Causal rough-kernel forecast of next-day log volatility.

    At index t the forecast uses log_vol[t-window+1 : t+1] and H_t.
    """
    lv = log_vol.to_numpy(dtype=float)
    hh = hurst.to_numpy(dtype=float)
    out = np.full(lv.shape, np.nan)
    for t in range(len(lv)):
        if t + 1 < window or not np.isfinite(hh[t]):
            continue
        segment = lv[t - window + 1 : t + 1]
        if not np.all(np.isfinite(segment)):
            continue
        weights = rough_kernel_weights(float(hh[t]), window)
        # weights[0] applies to the most recent point, segment[-1]
        out[t] = float(np.dot(weights, segment[::-1]))
    return pd.Series(out, index=log_vol.index, name="rough_log_vol")


def build_rough_features(
    returns: pd.Series,
    rv_window: int = 20,
    hurst_window: int = 252,
    rough_window: int = 64,
    ewma_span: int = 20,
) -> pd.DataFrame:
    """Assemble causal volatility features aligned to ``returns``."""
    rv = realized_vol(returns, window=rv_window)
    log_rv = np.log(rv.clip(lower=1e-8))
    # Hurst is estimated on the same short realized-vol series. A long
    # smoothing window mechanically raises the structure-function slope.
    hurst = rolling_hurst(log_rv, window=hurst_window)
    rough_log = rough_vol_forecast(log_rv, hurst, window=rough_window)
    rough_vol = np.exp(rough_log)
    ewma = ewma_vol(returns, span=ewma_span)
    return pd.DataFrame(
        {
            "rv": rv,
            "log_rv": log_rv,
            "hurst": hurst,
            "rough_vol": rough_vol,
            "ewma_vol": ewma,
        },
        index=returns.index,
    )
