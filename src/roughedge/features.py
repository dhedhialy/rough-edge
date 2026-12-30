"""Causal feature panel shared by the closed-form controller and the networks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from roughedge.config import ResearchConfig
from roughedge.exposure import jump_scale, kelly_exposure, shrunk_drift, vol_target_exposure
from roughedge.hawkes import causal_hawkes_intensity, event_flags
from roughedge.rough_vol import build_rough_features
from roughedge.signatures import rolling_signatures


FEATURE_COLUMNS: tuple[str, ...] = (
    "ret",
    "abs_ret",
    "log_ewma",
    "event",
    "log_rough",
    "hawkes",
    "hurst",
    "w_closed",
    "drift",
)


def build_feature_panel(
    returns: pd.Series,
    periods: int,
    cfg: ResearchConfig,
    w_max: float = 1.0,
) -> pd.DataFrame:
    """Build the causal research panel for one asset."""
    rough = build_rough_features(
        returns,
        rv_window=cfg.rv_window,
        hurst_window=cfg.hurst_window,
        rough_window=cfg.rough_window,
        ewma_span=cfg.ewma_span,
    )
    slow_vol = returns.rolling(cfg.event_vol_window, min_periods=60).std(ddof=1)
    events = event_flags(returns, slow_vol, k=cfg.event_sigma)
    intensity, fits = causal_hawkes_intensity(
        events,
        refit_every=cfg.hawkes_refit,
        min_events=cfg.hawkes_min_events,
        warmup=min(252, cfg.initial_train // 2),
    )
    nu = jump_scale(returns, events)
    drift = shrunk_drift(returns, n0=cfg.drift_shrink_n0)
    # Daily volatility inputs. Rough forecast is a forecast of daily realized vol.
    rough_vol = rough["rough_vol"]
    ewma = rough["ewma_vol"]
    from roughedge.exposure import calibrate_gamma

    gamma_rh = calibrate_gamma(
        drift, rough_vol, intensity, nu, cfg.initial_train, kappa=cfg.jump_kappa
    )
    gamma_rough = calibrate_gamma(
        drift, rough_vol, pd.Series(0.0, index=returns.index), nu, cfg.initial_train, kappa=0.0
    )
    gamma_hawkes = calibrate_gamma(
        drift, ewma, intensity, nu, cfg.initial_train, kappa=cfg.jump_kappa
    )
    w_rh = kelly_exposure(
        drift, rough_vol, intensity, nu, gamma=gamma_rh, kappa=cfg.jump_kappa, w_max=w_max
    )
    w_rough = kelly_exposure(
        drift, rough_vol, pd.Series(0.0, index=returns.index), nu,
        gamma=gamma_rough, kappa=0.0, w_max=w_max,
    )
    w_hawkes = kelly_exposure(
        drift, ewma, intensity, nu, gamma=gamma_hawkes, kappa=cfg.jump_kappa, w_max=w_max
    )
    w_vt = vol_target_exposure(ewma, cfg.vol_target, periods, w_max=min(w_max, 1.0))
    sig = rolling_signatures(
        returns.to_numpy(dtype=float),
        rough["log_rv"].to_numpy(dtype=float),
        window=min(32, cfg.lookback),
    )
    panel = pd.DataFrame(
        {
            "ret": returns,
            "abs_ret": returns.abs(),
            "ewma_vol": ewma,
            "rough_vol": rough_vol,
            "log_ewma": np.log(ewma.clip(lower=1e-8)),
            "log_rough": np.log(rough_vol.clip(lower=1e-8)),
            "hurst": rough["hurst"],
            "event": events,
            "hawkes": intensity,
            "nu": nu,
            "drift": drift,
            "w_closed": w_rh,
            "w_rough": w_rough,
            "w_hawkes": w_hawkes,
            "w_vol": w_vt,
            "w_bh": 1.0,
            "gamma_rh": gamma_rh,
        },
        index=returns.index,
    )
    for j in range(sig.shape[1]):
        panel[f"sig_{j}"] = sig[:, j]
    panel.attrs["hawkes_fits"] = fits
    return panel


def feature_matrix(panel: pd.DataFrame) -> np.ndarray:
    return panel.loc[:, list(FEATURE_COLUMNS)].to_numpy(dtype=float)
