"""Causal exponential Hawkes intensity of large-move events.

An event occurs on day t when |r_t| exceeds ``event_sigma`` times the
previous day's volatility. The intensity stored at t is the intensity
after the close of day t, so it may be used for the position held into
day t+1. Parameters are refit by maximum likelihood on past events only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize


@dataclass(frozen=True)
class HawkesParams:
    mu: float
    alpha: float
    beta: float

    @property
    def branching(self) -> float:
        if self.beta <= 0:
            return float("inf")
        return self.alpha / self.beta


def event_flags(returns: pd.Series, vol: pd.Series, k: float = 2.0) -> pd.Series:
    """Causal large-move flags.

    ``vol`` must be a slow volatility estimate known at t-1. A fast EWMA
    threshold absorbs clusters into the threshold itself and removes the
    self-excitation the Hawkes model is meant to measure. The slow window
    keeps the clustering in the event sequence.
    """
    thresh = k * vol.shift(1)
    flags = (returns.abs() > thresh) & thresh.notna() & returns.notna()
    return flags.astype(float)


def hawkes_nll(params: np.ndarray, event_times: np.ndarray, t_end: float) -> float:
    """Negative log-likelihood of an exponential Hawkes process."""
    mu, alpha, beta = (float(v) for v in params)
    if mu <= 0 or alpha < 0 or beta <= 0 or alpha >= beta:
        return 1e12
    times = np.asarray(event_times, dtype=float)
    n = times.size
    if n == 0:
        return float(mu * t_end)
    ll = 0.0
    decay_sum = 0.0
    prev = 0.0
    compensator = mu * t_end
    for i, ti in enumerate(times):
        if i == 0:
            intensity = mu
        else:
            decay_sum = np.exp(-beta * (ti - prev)) * (1.0 + decay_sum)
            intensity = mu + alpha * decay_sum
        if intensity <= 1e-12:
            return 1e12
        ll += np.log(intensity)
        compensator += (alpha / beta) * (1.0 - np.exp(-beta * (t_end - ti)))
        prev = ti
    return float(-(ll - compensator))


def fit_hawkes(event_times: np.ndarray, t_end: float) -> HawkesParams:
    """Deterministic Hawkes fit shared with the browser engine.

    A coarse grid over decay and branching ratio is refined by coordinate
    steps. The same search is implemented in ``site/js/engine.js`` so the
    static tester reproduces the Python intensity.
    """
    times = np.asarray(event_times, dtype=float)
    rate = max(times.size / max(t_end, 1.0), 1e-3)
    best = {"mu": 0.5 * rate, "alpha": 0.2, "beta": 1.0, "nll": float("inf")}
    for beta in (0.05, 0.08, 0.12, 0.2, 0.4, 0.8, 1.2):
        for branch in (0.0, 0.2, 0.4, 0.55, 0.7, 0.85):
            alpha = branch * beta
            mu = max(rate * (1.0 - branch), 1e-4)
            nll = hawkes_nll(np.array([mu, alpha, beta]), times, t_end)
            if nll < best["nll"]:
                best = {"mu": mu, "alpha": alpha, "beta": beta, "nll": nll}
    for iteration in range(25):
        step = 0.15 / (1.0 + iteration / 8.0)
        candidates = (
            (best["mu"] * (1.0 + step), best["alpha"], best["beta"]),
            (best["mu"] * (1.0 - step), best["alpha"], best["beta"]),
            (best["mu"], max(0.0, best["alpha"] + step * best["beta"]), best["beta"]),
            (best["mu"], max(0.0, best["alpha"] - step * best["beta"]), best["beta"]),
            (best["mu"], best["alpha"], best["beta"] * (1.0 + step)),
            (best["mu"], best["alpha"], max(1e-3, best["beta"] * (1.0 - step))),
        )
        for mu, alpha, beta in candidates:
            if alpha >= 0.98 * beta or mu <= 0:
                continue
            nll = hawkes_nll(np.array([mu, alpha, beta]), times, t_end)
            if nll < best["nll"]:
                best = {"mu": float(mu), "alpha": float(alpha), "beta": float(beta), "nll": nll}
    return HawkesParams(mu=float(best["mu"]), alpha=float(best["alpha"]), beta=float(best["beta"]))


def intensity_step(excitation: float, event: float, params: HawkesParams) -> tuple[float, float]:
    """Advance the Hawkes excitation by one day and return (intensity, excitation)."""
    excitation = excitation * float(np.exp(-params.beta))
    if event > 0:
        excitation += params.alpha
    return params.mu + excitation, excitation


def causal_hawkes_intensity(
    events: pd.Series,
    refit_every: int = 63,
    min_events: int = 12,
    warmup: int = 252,
) -> tuple[pd.Series, pd.DataFrame]:
    """Walk-forward Hawkes intensity with periodic refits on past events."""
    flags = events.to_numpy(dtype=float)
    n = flags.size
    intensity = np.full(n, np.nan)
    records: list[dict[str, float]] = []
    params = HawkesParams(mu=0.05, alpha=0.3, beta=1.0)
    excitation = 0.0
    last_fit = -1
    for t in range(n):
        if t >= warmup and (last_fit < 0 or (t - last_fit) >= refit_every):
            times = np.flatnonzero(flags[: t + 1] > 0).astype(float)
            if times.size >= min_events:
                params = fit_hawkes(times, t_end=float(t + 1))
                last_fit = t
                records.append(
                    {
                        "t": float(t),
                        "mu": params.mu,
                        "alpha": params.alpha,
                        "beta": params.beta,
                        "branching": float(params.branching),
                    }
                )
                # Rebuild excitation under the new parameters using only past events.
                excitation = 0.0
                decay = float(np.exp(-params.beta))
                for s in range(t + 1):
                    excitation *= decay
                    if flags[s] > 0:
                        excitation += params.alpha
                intensity[t] = params.mu + excitation
                continue
        inten, excitation = intensity_step(excitation, flags[t], params)
        if t >= warmup:
            intensity[t] = inten
    series = pd.Series(intensity, index=events.index, name="hawkes_intensity")
    return series, pd.DataFrame.from_records(records)
