"""Crowd probes and the best-response weight must stay causal."""

from __future__ import annotations

import numpy as np
import pandas as pd

from roughedge.crowd import (
    build_crowd_strategy,
    probe_specs,
    probe_weights,
    reconstruct_field,
    walk_forward_flow_forecast,
)
from roughedge.config import DEFAULT
from roughedge.features import build_feature_panel


def _returns(n: int = 900, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2012-01-02", periods=n)
    return pd.Series(rng.normal(0.0003, 0.01, size=n), index=idx, name="SPY")


def test_probe_grid_is_about_five_hundred() -> None:
    specs = probe_specs()
    assert 480 <= len(specs) <= 560
    assert len({spec.name for spec in specs}) == len(specs)


def test_probe_weights_ignore_future_returns() -> None:
    rets = _returns()
    base, _ = probe_weights(rets, 252)
    bumped = rets.copy()
    bumped.iloc[-1] = 0.25
    changed, _ = probe_weights(bumped, 252)
    # Every row before the last day must be unchanged.
    left = base.iloc[:-1].to_numpy()
    right = changed.iloc[:-1].to_numpy()
    both = np.isfinite(left) & np.isfinite(right)
    assert np.allclose(left[both], right[both])


def test_flow_forecast_does_not_use_the_next_return() -> None:
    rets = _returns()
    probes, specs = probe_weights(rets, 252)
    field = reconstruct_field(probes, specs)
    base = walk_forward_flow_forecast(field, rets, embargo=10)
    bumped = rets.copy()
    bumped.iloc[-1] = 0.2
    changed = walk_forward_flow_forecast(field, bumped, embargo=10)
    # The forecast on the previous close cannot see the final return.
    assert abs(float(base.iloc[-2]) - float(changed.iloc[-2])) < 1e-12


def test_crowd_weight_is_long_only_and_causal() -> None:
    rets = _returns(1000)
    panel = build_feature_panel(rets, 252, DEFAULT, w_max=1.0)
    built = build_crowd_strategy(rets, panel, 252, DEFAULT.initial_train, DEFAULT.embargo)
    weight = built["weight"]
    assert float(weight.min()) >= -1e-12
    assert float(weight.max()) <= 1.0 + 1e-12
    bumped = rets.copy()
    bumped.iloc[-1] = 0.3
    panel_b = build_feature_panel(bumped, 252, DEFAULT, w_max=1.0)
    built_b = build_crowd_strategy(bumped, panel_b, 252, DEFAULT.initial_train, DEFAULT.embargo)
    assert abs(float(weight.iloc[-2]) - float(built_b["weight"].iloc[-2])) < 1e-8
    assert built["n_probes"] == len(probe_specs())
