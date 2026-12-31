"""Conformal width must be causal and shrink exposure when errors are large."""

from __future__ import annotations

import numpy as np
import pandas as pd

from roughedge.conformal import (
    conformal_quantile,
    conformal_rough_hawkes_weight,
    forecast_error_scores,
    rolling_conformal_width,
)


def test_conformal_quantile_uses_finite_sample_rank() -> None:
    scores = np.linspace(0.0, 1.0, 100)
    q = conformal_quantile(scores, alpha=0.10)
    assert 0.85 <= q <= 1.0


def test_width_does_not_use_future_scores() -> None:
    idx = pd.RangeIndex(80)
    scores = pd.Series(np.linspace(0.01, 0.02, 80), index=idx)
    width = rolling_conformal_width(scores, window=40, alpha=0.10)
    bumped = scores.copy()
    bumped.iloc[-8:] = 10.0
    width_bumped = rolling_conformal_width(bumped, window=40, alpha=0.10)
    # A change confined to the last eight scores cannot move an earlier width.
    assert abs(float(width.iloc[-9]) - float(width_bumped.iloc[-9])) < 1e-12
    assert float(width_bumped.iloc[-1]) > float(width.iloc[-1])


def test_large_width_shrinks_weight() -> None:
    idx = pd.RangeIndex(3)
    base = pd.Series([1.0, 1.0, 1.0], index=idx)
    vol = pd.Series([0.01, 0.01, 0.01], index=idx)
    narrow = conformal_rough_hawkes_weight(base, vol, pd.Series([0.001, 0.001, 0.001], index=idx))
    wide = conformal_rough_hawkes_weight(base, vol, pd.Series([0.05, 0.05, 0.05], index=idx))
    assert float(wide.iloc[0]) < float(narrow.iloc[0])


def test_score_uses_previous_forecast() -> None:
    idx = pd.RangeIndex(4)
    rets = pd.Series([0.0, 0.02, -0.01, 0.03], index=idx)
    vol = pd.Series([0.01, 0.01, 0.01, 0.01], index=idx)
    scores = forecast_error_scores(rets, vol)
    assert np.isnan(scores.iloc[0])
    assert abs(float(scores.iloc[1]) - 0.01) < 1e-12
