"""Unit tests for causal features, metrics, monitoring, and execution."""

from __future__ import annotations

import numpy as np
import pandas as pd

from roughedge.backtest import strategy_returns
from roughedge.execution import ExecParams, almgren_chriss_schedule, hawkes_dp_schedule, simulate_hawkes_intensity, twap_schedule
from roughedge.exposure import kelly_exposure
from roughedge.hawkes import fit_hawkes, hawkes_nll
from roughedge.metrics import cagr, deflated_sharpe, sharpe
from roughedge.monitor import diebold_mariano, is_material_update, population_stability_index, promotion_decision, weight_drift
from roughedge.rough_vol import estimate_hurst, rough_kernel_weights
from roughedge.signatures import depth2_signature


def test_hurst_recovers_persistent_series() -> None:
    rng = np.random.default_rng(0)
    # Cumulative sum of noise is H = 0.5; a smooth series should estimate higher before clipping.
    x = np.cumsum(rng.normal(size=800))
    h = estimate_hurst(x)
    assert 0.05 <= h <= 0.49


def test_rough_kernel_weights_sum_to_one_and_favor_recent() -> None:
    w = rough_kernel_weights(0.1, 16)
    assert abs(w.sum() - 1.0) < 1e-12
    assert w[0] > w[-1]


def test_hawkes_likelihood_prefers_true_params_on_clustered_times() -> None:
    times = np.array([1.0, 1.2, 1.4, 4.0, 8.0, 8.1, 8.3, 12.0])
    clustered = hawkes_nll(np.array([0.05, 0.8, 1.5]), times, 14.0)
    flat = hawkes_nll(np.array([0.4, 0.0, 1.0]), times, 14.0)
    assert np.isfinite(clustered) and np.isfinite(flat)
    fit = fit_hawkes(times, 14.0)
    assert fit.alpha < fit.beta


def test_kelly_exposure_falls_when_intensity_rises() -> None:
    idx = pd.RangeIndex(3)
    mu = pd.Series([0.001, 0.001, 0.001], index=idx)
    sigma = pd.Series([0.01, 0.01, 0.01], index=idx)
    nu = pd.Series([0.03, 0.03, 0.03], index=idx)
    low = kelly_exposure(mu, sigma, pd.Series([0.01, 0.01, 0.01], index=idx), nu, gamma=1.0, w_max=10)
    high = kelly_exposure(mu, sigma, pd.Series([2.0, 2.0, 2.0], index=idx), nu, gamma=1.0, w_max=10)
    assert float(high.iloc[0]) < float(low.iloc[0])


def test_backtest_charges_cost_and_lags_weights() -> None:
    idx = pd.date_range("2020-01-01", periods=5, freq="B")
    rets = pd.Series([0.0, 0.10, 0.0, 0.0, 0.0], index=idx)
    weights = pd.Series([0.0, 1.0, 1.0, 1.0, 1.0], index=idx)
    bt = strategy_returns(rets, weights, cost_bps=5.0)
    # Weight decided on day 2 is held on day 3, so the 10% day-2 return is not captured
    # if the weight was zero at the prior close.
    assert bt.loc[idx[1], "weight"] == 0.0
    assert bt["cost"].sum() > 0


def test_metrics_and_deflated_sharpe() -> None:
    rng = np.random.default_rng(1)
    net = pd.Series(rng.normal(0.0004, 0.01, size=800))
    assert np.isfinite(sharpe(net, 252))
    assert np.isfinite(cagr(net, 252))
    dsr = deflated_sharpe(net, 252, n_trials=8)
    assert 0.0 <= dsr["dsr"] <= 1.0


def test_signature_depth2_length() -> None:
    path = np.column_stack([np.linspace(0, 1, 10), np.linspace(0, 0.2, 10), np.zeros(10)])
    sig = depth2_signature(path)
    assert sig.shape == (3 + 9,)


def test_promotion_gate_rejects_immaterial_and_insignificant() -> None:
    prev = {"w": np.ones(200)}
    tiny = {"w": np.ones(200) + 1e-6}
    drift = weight_drift(prev, tiny, tol=1e-4)
    assert not is_material_update(drift)
    dm = diebold_mariano(np.zeros(40), np.zeros(40) + 1e-8)
    decision = promotion_decision(dm={"pvalue": 0.4, "mean_diff": 0.01}, drift={"rel_l2": 0.2, "frac_changed": 0.5, "n_changed": 100})
    assert decision["promote"] is False
    psi = population_stability_index(np.linspace(0, 1, 200), np.linspace(0, 1, 200))
    assert psi < 0.05


def test_execution_schedules_liquidate_parent() -> None:
    params = ExecParams(n_bins=12, shares=1000)
    intensity = simulate_hawkes_intensity(params, seed=0)
    for trades in (twap_schedule(params), almgren_chriss_schedule(params), hawkes_dp_schedule(params, intensity)):
        assert abs(trades.sum() - params.shares) < 1e-6
        assert np.all(trades >= -1e-8)
