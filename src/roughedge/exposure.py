"""Closed-form Rough-Hawkes exposure.

Objective. Over the next day the strategy holds exposure w in the risky
asset and 1-w in cash. With daily drift mu, diffusive variance sigma^2,
jump intensity lambda and jump second-moment nu^2, the jump-augmented
second moment is

    m2 = sigma^2 + kappa * lambda * nu^2.

The mean-variance / Kelly objective for log growth is

    g(w) = w * mu - (gamma / 2) * w^2 * m2.

The unconstrained maximizer is w = mu / (gamma * m2). Long-only exposure
is clipped to [0, w_max]. All inputs at date t are causal, and the
resulting weight earns the return of day t+1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def jump_scale(returns: pd.Series, events: pd.Series, window: int = 252) -> pd.Series:
    """Causal RMS of event-day returns. Falls back to 2 * rolling vol."""
    masked = returns.where(events > 0)
    rms = masked.pow(2).rolling(window, min_periods=5).mean().pow(0.5)
    fallback = returns.rolling(20, min_periods=20).std(ddof=1) * 2.0
    return rms.fillna(fallback)


def shrunk_drift(returns: pd.Series, n0: int = 252) -> pd.Series:
    """Expanding mean return, shrunk toward zero by n / (n + n0)."""
    n = np.arange(1, len(returns) + 1, dtype=float)
    mu = returns.expanding(min_periods=20).mean()
    shrink = n / (n + float(n0))
    return mu * shrink


def effective_second_moment(
    sigma: pd.Series,
    intensity: pd.Series,
    nu: pd.Series,
    kappa: float = 1.0,
) -> pd.Series:
    """Daily jump-augmented second moment."""
    return sigma.pow(2) + kappa * intensity.clip(lower=0) * nu.pow(2)


def calibrate_gamma(
    mu: pd.Series,
    sigma: pd.Series,
    intensity: pd.Series,
    nu: pd.Series,
    train_end: int,
    kappa: float = 1.0,
    target_weight: float = 1.0,
) -> float:
    """Fractional-Kelly multiplier frozen from the initial training window.

    Full Kelly, mu / m2, is typically well above 1 for equity indices, so a
    long-only cap of 1 would leave the rule fully invested almost always.
    Gamma is the training-window median of mu / m2, divided by the target
    weight, and is never below 1. It is not refit on the test period.
    """
    m2 = effective_second_moment(sigma, intensity, nu, kappa=kappa)
    raw = (mu / m2.replace(0, np.nan)).iloc[:train_end].replace([np.inf, -np.inf], np.nan).dropna()
    raw = raw[raw > 0]
    if raw.empty:
        return 1.0
    gamma = float(raw.median()) / float(target_weight)
    if not np.isfinite(gamma):
        return 1.0
    return max(gamma, 1.0)


def kelly_exposure(
    mu: pd.Series,
    sigma: pd.Series,
    intensity: pd.Series,
    nu: pd.Series,
    gamma: float = 1.0,
    kappa: float = 1.0,
    w_max: float = 1.0,
) -> pd.Series:
    """Closed-form long-only exposure w = clip(mu / (gamma * m2), 0, w_max)."""
    m2 = effective_second_moment(sigma, intensity, nu, kappa=kappa)
    raw = mu / (gamma * m2.replace(0, np.nan))
    weight = raw.clip(lower=0.0, upper=w_max)
    return weight.fillna(0.0)


def vol_target_exposure(
    sigma_daily: pd.Series,
    vol_target_ann: float,
    periods: int,
    w_max: float = 1.0,
) -> pd.Series:
    """Plain volatility targeting: w = min(w_max, sigma* / sigma_ann)."""
    sigma_ann = sigma_daily * np.sqrt(periods)
    weight = (vol_target_ann / sigma_ann.replace(0, np.nan)).clip(lower=0.0, upper=w_max)
    return weight.fillna(0.0)


def hawkes_only_exposure(
    mu: pd.Series,
    sigma: pd.Series,
    intensity: pd.Series,
    nu: pd.Series,
    gamma: float = 1.0,
    kappa: float = 1.0,
    w_max: float = 1.0,
) -> pd.Series:
    """Same Kelly map as Rough-Hawkes, but with EWMA volatility."""
    return kelly_exposure(mu, sigma, intensity, nu, gamma, kappa, w_max)


def rough_only_exposure(
    mu: pd.Series,
    rough_sigma: pd.Series,
    nu: pd.Series,
    gamma: float = 1.0,
    w_max: float = 1.0,
) -> pd.Series:
    """Kelly map with rough volatility and zero Hawkes intensity."""
    zero = pd.Series(0.0, index=rough_sigma.index)
    return kelly_exposure(mu, rough_sigma, zero, nu, gamma, kappa=0.0, w_max=w_max)
