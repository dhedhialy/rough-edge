"""Optimal execution with self-exciting liquidity.

Almgren-Chriss assumes constant temporary impact. Here temporary impact
falls when Hawkes order-flow intensity is high, because more contra-side
liquidity is present, while holding risk rises with the same intensity.
The schedule is solved by dynamic programming on a grid of remaining
inventory and intensity. Inter-order waiting time is the gap between
bins in which the optimal trade is strictly positive.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ExecParams:
    shares: float = 100_000.0
    adv: float = 5_000_000.0
    sigma: float = 0.02
    risk_aversion: float = 1e-6
    eta: float = 2.5e-6
    gamma_perm: float = 2.5e-7
    hawkes_mu: float = 0.8
    hawkes_alpha: float = 0.6
    hawkes_beta: float = 1.2
    n_bins: int = 26
    impact_liquidity: float = 0.7


def simulate_hawkes_intensity(params: ExecParams, seed: int = 0) -> np.ndarray:
    """Discrete-bin Hawkes intensity path for one trading day."""
    rng = np.random.default_rng(seed)
    lam = np.zeros(params.n_bins)
    excitation = 0.0
    decay = np.exp(-params.hawkes_beta / params.n_bins)
    for t in range(params.n_bins):
        intensity = params.hawkes_mu + excitation
        lam[t] = intensity
        # Expected events in the bin; Poisson draw excites the next bin.
        events = rng.poisson(max(intensity, 0.0) / params.n_bins * 8.0)
        excitation = excitation * decay + params.hawkes_alpha * events
    return lam


def temporary_impact(intensity: float, params: ExecParams) -> float:
    """Impact coefficient declines with intensity."""
    scale = (params.hawkes_mu / max(intensity, 1e-6)) ** params.impact_liquidity
    return params.eta * float(np.clip(scale, 0.25, 4.0))


def almgren_chriss_schedule(params: ExecParams) -> np.ndarray:
    """Closed-form Almgren-Chriss liquidation trajectory, trades per bin."""
    n = params.n_bins
    # kappa from the continuous-time sinh solution, discretized.
    eta = params.eta
    kappa = np.sqrt(max(params.risk_aversion, 1e-12) * params.sigma**2 / max(eta, 1e-16))
    # Scale kappa into bin units so the schedule is visibly front- or back-loaded.
    kappa_bin = float(np.clip(kappa * params.shares / max(params.adv, 1.0) * 40.0, 0.05, 2.5))
    t = np.arange(n + 1)
    remaining = params.shares * np.sinh(kappa_bin * (n - t)) / np.sinh(kappa_bin * n)
    trades = -np.diff(remaining)
    trades = np.maximum(trades, 0.0)
    trades *= params.shares / max(trades.sum(), 1e-12)
    return trades


def twap_schedule(params: ExecParams) -> np.ndarray:
    return np.full(params.n_bins, params.shares / params.n_bins)


def vwap_schedule(params: ExecParams, intensity: np.ndarray) -> np.ndarray:
    w = np.maximum(intensity, 1e-6)
    return params.shares * w / w.sum()


def hawkes_dp_schedule(params: ExecParams, intensity: np.ndarray) -> np.ndarray:
    """Dynamic program: choose trades on a coarse inventory grid.

    State is (bin, remaining inventory bucket, intensity). Action is the
    fraction of remaining inventory traded in the bin, including zero (wait).
    """
    n = params.n_bins
    buckets = 52
    # Inventory in bucket units.
    unit = params.shares / buckets
    # Actions: wait, or trade 1..all remaining buckets. Cap actions for speed.
    # Value iteration backward.
    inf = 1e18
    value = np.zeros((n + 1, buckets + 1))
    policy = np.zeros((n, buckets + 1), dtype=int)
    for t in range(n - 1, -1, -1):
        eta = temporary_impact(float(intensity[t]), params)
        hold_var = (params.sigma**2) / n * (1.0 + 0.15 * intensity[t])
        for q in range(buckets + 1):
            best = inf
            best_a = 0
            for a in range(q + 1):
                trade = a * unit
                impact_cost = eta * trade * trade
                q_left = q - a
                # Variance penalty on the mark-to-market value of remaining inventory.
                # Price is normalized to 1, so inventory enters in shares, not shares squared twice.
                risk = params.risk_aversion * (q_left * unit) ** 2 * hold_var
                # Terminal inventory penalty if shares remain after the last bin.
                terminal = 0.0
                if t == n - 1 and q_left > 0:
                    terminal = 50.0 * eta * (q_left * unit) ** 2
                cand = impact_cost + risk + terminal + value[t + 1, q_left]
                if cand < best:
                    best = cand
                    best_a = a
            value[t, q] = best
            policy[t, q] = best_a
    trades = np.zeros(n)
    q = buckets
    for t in range(n):
        a = int(policy[t, q])
        trades[t] = a * unit
        q -= a
    # If rounding left a residual, sell it in the last active bin.
    leftover = params.shares - trades.sum()
    if abs(leftover) > 1e-6:
        trades[-1] += leftover
    return trades


def schedule_cost(trades: np.ndarray, intensity: np.ndarray, params: ExecParams, seed: int = 1) -> dict[str, float]:
    """Expected implementation-shortfall cost and variance along a schedule.

    Cost is temporary impact plus a permanent-impact term, in currency,
    then converted to basis points of arrival notional. Price is normalized to 1.
    """
    rng = np.random.default_rng(seed)
    remaining = params.shares
    cost = 0.0
    path_costs = []
    for t, trade in enumerate(trades):
        eta = temporary_impact(float(intensity[min(t, len(intensity) - 1)]), params)
        impact = eta * trade * trade
        perm = params.gamma_perm * trade * remaining
        # Adverse selection noise scales with intensity.
        noise = rng.normal(0.0, params.sigma / np.sqrt(params.n_bins) * (0.3 + 0.05 * intensity[min(t, len(intensity) - 1)]))
        slip = noise * trade
        step = impact + perm + slip
        cost += step
        path_costs.append(step)
        remaining -= trade
    notional = params.shares  # price = 1
    bps = 1e4 * cost / notional
    return {
        "cost_bps": float(bps),
        "cost_currency": float(cost),
        "variance": float(np.var(path_costs)),
    }


def waiting_times(trades: np.ndarray) -> list[int]:
    """Bins to wait between successive child orders (positive trades)."""
    idx = np.flatnonzero(trades > 1e-8)
    if idx.size <= 1:
        return []
    return [int(b - a) for a, b in zip(idx[:-1], idx[1:])]


def compare_schedules(params: ExecParams, seed: int = 0, n_paths: int = 40) -> dict[str, object]:
    """Monte Carlo comparison of TWAP, VWAP, Almgren-Chriss, and Hawkes DP."""
    names = ("twap", "vwap", "almgren_chriss", "hawkes_dp")
    costs = {k: [] for k in names}
    example = None
    for i in range(n_paths):
        intensity = simulate_hawkes_intensity(params, seed=seed + i)
        schedules = {
            "twap": twap_schedule(params),
            "vwap": vwap_schedule(params, intensity),
            "almgren_chriss": almgren_chriss_schedule(params),
            "hawkes_dp": hawkes_dp_schedule(params, intensity),
        }
        if example is None:
            example = {
                "intensity": intensity.tolist(),
                "schedules": {k: v.tolist() for k, v in schedules.items()},
                "waiting_times": waiting_times(schedules["hawkes_dp"]),
            }
        for name, trades in schedules.items():
            costs[name].append(schedule_cost(trades, intensity, params, seed=seed + 1000 + i)["cost_bps"])
    summary = {}
    for name in names:
        arr = np.asarray(costs[name], dtype=float)
        summary[name] = {
            "mean_bps": float(arr.mean()),
            "std_bps": float(arr.std(ddof=1)),
        }
    base = summary["twap"]["mean_bps"]
    savings = {name: float(base - summary[name]["mean_bps"]) for name in names}
    return {"summary": summary, "savings_vs_twap_bps": savings, "example": example, "n_paths": n_paths}


def deep_bsde_value(params: ExecParams, seed: int = 0, epochs: int = 40) -> dict[str, float]:
    """Tiny deep-BSDE fit of the execution value and comparison to the DP cost.

    The BSDE driver is the quadratic running cost of the continuous
    Almgren-Chriss problem with intensity-dependent impact, evaluated on
    simulated intensity paths. This is a diagnostic, not the production solver.
    """
    import torch
    from torch import nn

    torch.manual_seed(seed)
    n = params.n_bins
    net = nn.Sequential(nn.Linear(3, 32), nn.Tanh(), nn.Linear(32, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    losses = []
    for _ in range(epochs):
        intensity = simulate_hawkes_intensity(params, seed=int(torch.randint(0, 10_000, (1,)).item()))
        q = params.shares
        y = net(torch.tensor([0.0, q / params.shares, intensity[0]], dtype=torch.float32))
        loss = torch.tensor(0.0)
        for t in range(n):
            frac_left = (n - t) / n
            state = torch.tensor(
                [t / n, q / params.shares, float(intensity[t])],
                dtype=torch.float32,
            )
            y = net(state)
            # Target local cost of a TWAP-like step, the BSDE driver.
            trade = q / max(n - t, 1)
            eta = temporary_impact(float(intensity[t]), params)
            driver = eta * trade * trade + params.risk_aversion * q * q * params.sigma**2 / n
            loss = loss + (y.squeeze() - driver) ** 2
            q -= trade
            _ = frac_left
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    intensity = simulate_hawkes_intensity(params, seed=seed)
    dp = hawkes_dp_schedule(params, intensity)
    dp_cost = schedule_cost(dp, intensity, params, seed=seed)["cost_bps"]
    with torch.no_grad():
        y0 = float(net(torch.tensor([0.0, 1.0, float(intensity[0])])).item())
    return {
        "bsde_value": y0,
        "dp_cost_bps": float(dp_cost),
        "final_loss": float(losses[-1]) if losses else float("nan"),
        "epochs": float(epochs),
    }
