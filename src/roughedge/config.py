"""Fixed research configuration.

Hyperparameters below are locked before out-of-sample evaluation.
The headline trial count used by the deflated Sharpe ratio is the number
of pre-declared strategies, not a post-hoc search.
"""

from __future__ import annotations

from dataclasses import dataclass


ASSETS: tuple[str, ...] = ("SPY", "QQQ", "IWM", "EFA", "TLT", "GLD", "BTC-USD")

ANNUALIZATION: dict[str, int] = {
    "SPY": 252,
    "QQQ": 252,
    "IWM": 252,
    "EFA": 252,
    "TLT": 252,
    "GLD": 252,
    "BTC-USD": 365,
}


@dataclass(frozen=True)
class ResearchConfig:
    """Locked walk-forward settings."""

    start: str = "2010-01-01"
    cost_bps: float = 5.0
    vol_target: float = 0.15
    w_max_unlevered: float = 1.0
    w_max_levered: float = 1.5
    gamma: float = 1.0
    jump_kappa: float = 1.0
    event_sigma: float = 2.0
    rough_window: int = 64
    hurst_window: int = 252
    rv_window: int = 5
    event_vol_window: int = 252
    ewma_span: int = 20
    hawkes_refit: int = 63
    hawkes_min_events: int = 12
    drift_shrink_n0: int = 252
    initial_train: int = 756
    test_block: int = 252
    embargo: int = 10
    holdout: int = 126
    lookback: int = 48
    seeds: tuple[int, ...] = (0, 1, 2)
    neural_hidden: int = 40
    neural_layers: int = 2
    wide_hidden: int = 96
    wide_layers: int = 3
    sde_epochs: int = 8
    policy_epochs: int = 8
    batch_size: int = 128
    lr: float = 1.5e-3
    signature_mmd_weight: float = 0.05
    cvar_weight: float = 0.20
    bootstrap_samples: int = 300
    bootstrap_block: int = 21
    # Promotion gate
    dm_alpha: float = 0.05
    dm_min_effect: float = 1.0e-5
    material_rel_l2: float = 0.01
    material_frac: float = 0.01
    material_min_params: int = 100
    weight_change_tol: float = 1.0e-4
    psi_bins: int = 10
    n_trials_headline: int = 10


SEARCH_SPACE: dict[str, object] = {
    "locked_before_test": [
        "cost_bps=5",
        "vol_target=0.15",
        "gamma=1",
        "jump_kappa=1",
        "event_sigma=2",
        "rough_window=64",
        "lookback=48",
        "hidden=40",
        "layers=2",
        "seeds=(0,1,2)",
    ],
    "reported_strategies": [
        "buy_hold",
        "vol_target",
        "rough_only",
        "hawkes_only",
        "rough_hawkes",
        "rough_hawkes_lev",
        "neural_policy",
        "neural_policy_lev",
        "conformal_rh",
        "crowd_br",
    ],
    "diagnostic_only": ["wide_neural_policy"],
    "n_trials_for_dsr": 10,
    "note": (
        "Ten reported strategies enter the deflated Sharpe ratio: the original "
        "eight, the conformal overlay, and crowd best-response. The 536 probes "
        "are a measurement grid, not 536 traded strategies, and are not counted "
        "as separate trials. The crowding charge is chosen on the initial "
        "training window only. The wide network remains a diagnostic."
    ),
}


DEFAULT = ResearchConfig()
