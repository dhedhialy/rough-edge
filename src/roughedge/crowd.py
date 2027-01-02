"""Crowd best-response: probe a field of systematic rules, then best-respond.

The Castle Challenge idea is applied to one asset. A fixed grid of about
500 causal probes stands in for common systematic styles. Their exposures
are aggregated with a locked style prior, and a walk-forward ridge
regression learns how the field's rebalancing flow relates to the next
return. The traded weight maximizes the same jump-augmented Kelly
objective as Rough-Hawkes, with the drift shifted by that predicted flow
and the risk inflated when the field is one-sided.

Nothing in the weight at date t uses a return after t. The regression at
t uses only pairs whose next-day return is already known, minus an embargo.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Locked before any out-of-sample evaluation. Shares sum to 1.
STYLE_PRIOR: dict[str, float] = {
    "momentum": 0.22,
    "ma_cross": 0.16,
    "vol_target": 0.24,
    "delever": 0.14,
    "calendar": 0.08,
    "short_vol": 0.16,
}

MOMENTUM_LOOKBACKS = (5, 10, 15, 21, 30, 42, 63, 84, 105, 126, 160, 189, 220, 252)
MOMENTUM_MODES = ("sign", "scaled", "long_short")
MA_FAST = (5, 8, 10, 12, 15, 20, 25, 30, 40, 50)
MA_SLOW = (20, 30, 40, 50, 60, 80, 100, 120, 150, 200, 250)
VOL_TARGETS = (0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22)
VOL_WINDOWS = (10, 15, 21, 30, 42, 63, 84, 126)
DELEVER_WINDOWS = (15, 21, 42, 63, 84, 126)
DELEVER_FLOORS = (0.08, 0.10, 0.12, 0.16, 0.20)
CALENDAR_RULES = (
    "tom_1_3",
    "tom_2_3",
    "tom_1_4",
    "tom_3_2",
    "month_end",
    "month_start",
    "mid_month",
    "first_half",
    "second_half",
    "quarter_end",
    "turn_of_quarter",
    "quarter_start",
)
CALENDAR_SCALES = (0.5, 1.0, 1.5)
SHORT_VOL_WINDOWS = (10, 15, 21, 42, 63, 84)
SHORT_VOL_QUIET = (0.08, 0.10, 0.12, 0.15, 0.18, 0.22)
SHORT_VOL_CAPS = (0.5, 1.0)

RIDGE_PENALTY = 8.0
REFIT_EVERY = 21
FLOW_FEATURES = (
    "flow_momentum",
    "flow_ma_cross",
    "flow_vol_target",
    "flow_delever",
    "flow_calendar",
    "flow_short_vol",
    "positioning",
    "crowding",
)


@dataclass(frozen=True)
class CrowdSpec:
    name: str
    style: str


def probe_specs() -> list[CrowdSpec]:
    """Documented parameter grid. The count is fixed by these tuples."""
    specs: list[CrowdSpec] = []
    for lookback in MOMENTUM_LOOKBACKS:
        for mode in MOMENTUM_MODES:
            specs.append(CrowdSpec(f"mom_{lookback}_{mode}", "momentum"))
    for fast in MA_FAST:
        for slow in MA_SLOW:
            if fast >= slow:
                continue
            for mode in ("long_flat", "long_short"):
                specs.append(CrowdSpec(f"ma_{fast}_{slow}_{mode}", "ma_cross"))
    for target in VOL_TARGETS:
        for window in VOL_WINDOWS:
            for cap in (1.0, 1.5):
                specs.append(CrowdSpec(f"vt_{target:.2f}_{window}_{cap:.1f}", "vol_target"))
    for window in DELEVER_WINDOWS:
        for floor in DELEVER_FLOORS:
            for mode in ("inverse", "floor"):
                specs.append(CrowdSpec(f"dl_{window}_{floor:.2f}_{mode}", "delever"))
    for rule in CALENDAR_RULES:
        for scale in CALENDAR_SCALES:
            specs.append(CrowdSpec(f"cal_{rule}_{scale:.1f}", "calendar"))
    for window in SHORT_VOL_WINDOWS:
        for quiet in SHORT_VOL_QUIET:
            for cap in SHORT_VOL_CAPS:
                specs.append(CrowdSpec(f"sv_{window}_{quiet:.2f}_{cap:.1f}", "short_vol"))
    return specs


def _rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    out = np.full_like(x, np.nan, dtype=float)
    if window <= 0 or len(x) < window:
        return out
    csum = np.cumsum(np.insert(x, 0, 0.0))
    out[window - 1 :] = (csum[window:] - csum[:-window]) / window
    return out


def _rolling_std(x: np.ndarray, window: int) -> np.ndarray:
    mean = _rolling_mean(x, window)
    mean_sq = _rolling_mean(x * x, window)
    var = np.maximum(mean_sq - mean * mean, 0.0)
    # Population-to-sample adjustment, matching ddof=1 when the window is full.
    scale = window / max(window - 1, 1)
    return np.sqrt(var * scale)


def _momentum_sum(returns: np.ndarray, lookback: int) -> np.ndarray:
    csum = np.cumsum(returns)
    out = np.full_like(returns, np.nan, dtype=float)
    out[lookback - 1] = csum[lookback - 1]
    out[lookback:] = csum[lookback:] - csum[:-lookback]
    return out


def probe_weights(returns: pd.Series, periods: int) -> tuple[pd.DataFrame, list[CrowdSpec]]:
    """Causal probe exposures. Row t uses returns through t only."""
    specs = probe_specs()
    r = returns.to_numpy(dtype=float)
    n = len(r)
    price = np.cumprod(1.0 + np.nan_to_num(r, nan=0.0))
    index = returns.index
    cols: dict[str, np.ndarray] = {}

    vol_cache = {w: _rolling_std(r, w) * np.sqrt(periods) for w in set(VOL_WINDOWS) | set(DELEVER_WINDOWS) | set(SHORT_VOL_WINDOWS) | {21}}
    ma_windows = set(MA_FAST) | set(MA_SLOW)

    for lookback in MOMENTUM_LOOKBACKS:
        mom = _momentum_sum(r, lookback)
        vol = vol_cache[21]
        scale = np.where(np.isfinite(vol) & (vol > 1e-8), mom / (vol * np.sqrt(lookback / periods)), np.nan)
        cols[f"mom_{lookback}_sign"] = np.where(np.isfinite(mom), (mom > 0).astype(float), np.nan)
        cols[f"mom_{lookback}_scaled"] = np.clip(scale, 0.0, 1.0)
        cols[f"mom_{lookback}_long_short"] = np.where(np.isfinite(mom), np.where(mom > 0, 1.0, -1.0), np.nan)

    ma_cache = {w: _rolling_mean(price, w) for w in set(MA_FAST) | set(MA_SLOW)}
    for fast in MA_FAST:
        for slow in MA_SLOW:
            if fast >= slow:
                continue
            gap = ma_cache[fast] - ma_cache[slow]
            valid = np.isfinite(gap)
            cols[f"ma_{fast}_{slow}_long_flat"] = np.where(valid, (gap > 0).astype(float), np.nan)
            cols[f"ma_{fast}_{slow}_long_short"] = np.where(valid, np.where(gap > 0, 1.0, -1.0), np.nan)

    for target in VOL_TARGETS:
        for window in VOL_WINDOWS:
            vol = vol_cache[window]
            raw = np.where(np.isfinite(vol) & (vol > 1e-8), target / vol, np.nan)
            for cap in (1.0, 1.5):
                cols[f"vt_{target:.2f}_{window}_{cap:.1f}"] = np.clip(raw, 0.0, cap)

    for window in DELEVER_WINDOWS:
        vol = vol_cache[window]
        for floor in DELEVER_FLOORS:
            inv = np.where(np.isfinite(vol) & (vol > 1e-8), floor / vol, np.nan)
            cols[f"dl_{window}_{floor:.2f}_inverse"] = np.clip(inv, 0.0, 1.0)
            cols[f"dl_{window}_{floor:.2f}_floor"] = np.where(np.isfinite(vol), np.where(vol > floor, floor / np.maximum(vol, 1e-8), 1.0), np.nan)

    month = index.month.to_numpy()
    day = index.day.to_numpy()
    # Business-day position inside the month, known from the calendar at t.
    month_id = index.to_period("M")
    pos = pd.Series(1, index=index).groupby(month_id).cumcount().to_numpy()
    size = pd.Series(1, index=index).groupby(month_id).transform("size").to_numpy()
    from_end = size - pos - 1
    quarter_end = np.isin(month, (3, 6, 9, 12))
    calendar_on = {
        "tom_1_3": (from_end < 1) | (pos < 3),
        "tom_2_3": (from_end < 2) | (pos < 3),
        "tom_1_4": (from_end < 1) | (pos < 4),
        "month_end": from_end < 3,
        "month_start": pos < 3,
        "mid_month": (day >= 10) & (day <= 20),
        "tom_3_2": (from_end < 3) | (pos < 2),
        "first_half": day <= 15,
        "second_half": day > 15,
        "quarter_end": quarter_end & (from_end < 3),
        "turn_of_quarter": quarter_end & ((from_end < 2) | (pos < 2)),
        "quarter_start": np.isin(month, (1, 4, 7, 10)) & (pos < 3),
    }
    for rule, flag in calendar_on.items():
        for scale in CALENDAR_SCALES:
            cols[f"cal_{rule}_{scale:.1f}"] = np.where(flag, scale, 0.0)

    for window in SHORT_VOL_WINDOWS:
        vol = vol_cache[window]
        for quiet in SHORT_VOL_QUIET:
            # Short-vol style: full risk when realized vol is below the quiet line,
            # and a linear cut once volatility rises through it.
            raw = np.where(np.isfinite(vol) & (vol > 1e-8), np.clip(quiet / vol, 0.0, 1.0), np.nan)
            for cap in SHORT_VOL_CAPS:
                cols[f"sv_{window}_{quiet:.2f}_{cap:.1f}"] = np.clip(raw, 0.0, cap)

    frame = pd.DataFrame({spec.name: cols[spec.name] for spec in specs}, index=index)
    if frame.shape[1] != len(specs):
        raise RuntimeError("probe grid and weight columns diverged")
    return frame, specs


def style_weights(specs: list[CrowdSpec]) -> np.ndarray:
    counts = {style: 0 for style in STYLE_PRIOR}
    for spec in specs:
        counts[spec.style] += 1
    weights = np.array(
        [STYLE_PRIOR[spec.style] / counts[spec.style] for spec in specs],
        dtype=float,
    )
    weights /= weights.sum()
    return weights


def reconstruct_field(weights: pd.DataFrame, specs: list[CrowdSpec]) -> pd.DataFrame:
    """Aggregate positioning, style flows, and crowding. Causal by construction."""
    prior = style_weights(specs)
    filled = weights.ffill().fillna(0.0)
    values = filled.to_numpy(dtype=float)
    positioning = values @ prior
    styles = list(STYLE_PRIOR)
    style_pos = {}
    for style in styles:
        mask = np.array([spec.style == style for spec in specs])
        style_prior = prior[mask]
        style_prior = style_prior / style_prior.sum()
        style_pos[style] = values[:, mask] @ style_prior
    # One-sidedness: 0 when half the prior mass is long, 1 when the field is all one way.
    long_share = (values > 0.5).astype(float) @ prior
    crowding = np.abs(2.0 * long_share - 1.0)
    out = pd.DataFrame({"positioning": positioning, "crowding": crowding, "long_share": long_share}, index=weights.index)
    for style in styles:
        series = pd.Series(style_pos[style], index=weights.index)
        out[f"pos_{style}"] = series
        out[f"flow_{style}"] = series.diff()
    out["flow"] = out["positioning"].diff()
    return out


def _ridge(x: np.ndarray, y: np.ndarray, penalty: float) -> np.ndarray:
    xtx = x.T @ x
    reg = penalty * np.eye(x.shape[1])
    reg[0, 0] = 0.0  # intercept unpenalized
    try:
        return np.linalg.solve(xtx + reg, x.T @ y)
    except np.linalg.LinAlgError:
        return np.zeros(x.shape[1])


def walk_forward_flow_forecast(
    field: pd.DataFrame,
    returns: pd.Series,
    embargo: int = 10,
    min_train: int = 252,
) -> pd.Series:
    """Predict the next return from crowd flow, using only known pairs.

    At the close of day t the latest usable training pair is
    (features[t-1-embargo], return[t-embargo]). The forecast for the
    return after t uses features known at t and coefficients fit on that
    history.
    """
    feats = field.loc[:, list(FLOW_FEATURES)].copy()
    y_next = returns.shift(-1)
    n = len(returns)
    pred = np.full(n, np.nan)
    coef = np.zeros(len(FLOW_FEATURES) + 1)
    last_fit = -10**9
    x_all = feats.to_numpy(dtype=float)
    y_all = y_next.to_numpy(dtype=float)
    for t in range(n):
        # Last feature row whose next return is known and outside the embargo.
        last_train = t - 1 - embargo
        if last_train >= min_train and (t - last_fit) >= REFIT_EVERY:
            sl = slice(0, last_train + 1)
            x = x_all[sl]
            y = y_all[sl]
            ok = np.isfinite(x).all(axis=1) & np.isfinite(y)
            if ok.sum() >= min_train:
                design = np.column_stack([np.ones(ok.sum()), x[ok]])
                coef = _ridge(design, y[ok], RIDGE_PENALTY)
                last_fit = t
        row = x_all[t]
        if last_fit >= 0 and np.isfinite(row).all():
            pred[t] = float(coef[0] + row @ coef[1:])
    return pd.Series(pred, index=returns.index, name="flow_forecast")


def crowd_best_response_weight(
    drift: pd.Series,
    rough_vol: pd.Series,
    hawkes: pd.Series,
    nu: pd.Series,
    gamma: pd.Series | float,
    flow_forecast: pd.Series,
    crowding: pd.Series,
    kappa: float = 1.0,
    kappa_crowd: float = 1.0,
    w_max: float = 1.0,
) -> pd.Series:
    """Kelly best response with crowd-flow drift and a crowding risk charge.

    g(w) = w * (mu + mu_flow) - (gamma / 2) * w^2 * m_crowd^2
    m_crowd^2 = sigma^2 + kappa * lambda * nu^2 + kappa_crowd * crowding * sigma^2
    """
    sigma2 = rough_vol.pow(2)
    m2 = sigma2 + kappa * hawkes * nu.pow(2) + kappa_crowd * crowding.clip(lower=0.0) * sigma2
    mu = drift + flow_forecast.fillna(0.0)
    if isinstance(gamma, pd.Series):
        g = gamma.reindex(drift.index).replace(0.0, np.nan)
    else:
        g = float(gamma)
    raw = mu / (g * m2.replace(0.0, np.nan))
    return raw.clip(lower=0.0, upper=w_max).fillna(0.0)


def calibrate_kappa_crowd(
    drift: pd.Series,
    rough_vol: pd.Series,
    hawkes: pd.Series,
    nu: pd.Series,
    gamma: pd.Series,
    flow_forecast: pd.Series,
    crowding: pd.Series,
    returns: pd.Series,
    train_end: int,
    kappa: float = 1.0,
) -> float:
    """Choose the crowding charge on the initial training window only."""
    best_kappa = 0.0
    best_score = -np.inf
    grid = (0.0, 0.5, 1.0, 1.5)
    end = min(train_end, len(returns) - 2)
    for candidate in grid:
        weight = crowd_best_response_weight(
            drift, rough_vol, hawkes, nu, gamma, flow_forecast, crowding,
            kappa=kappa, kappa_crowd=candidate, w_max=1.0,
        )
        held = weight.shift(1)
        net = (held * returns).iloc[1:end]
        net = net.dropna()
        if len(net) < 60 or float(net.std(ddof=1)) == 0.0:
            continue
        score = float(net.mean() / net.std(ddof=1))
        if score > best_score:
            best_score = score
            best_kappa = candidate
    return best_kappa


def build_crowd_strategy(
    returns: pd.Series,
    panel: pd.DataFrame,
    periods: int,
    initial_train: int,
    embargo: int,
    kappa: float = 1.0,
) -> dict[str, pd.Series | float | int]:
    """Full causal pipeline for one asset."""
    probes, specs = probe_weights(returns, periods)
    field = reconstruct_field(probes, specs)
    forecast = walk_forward_flow_forecast(field, returns, embargo=embargo)
    kappa_crowd = calibrate_kappa_crowd(
        panel["drift"],
        panel["rough_vol"],
        panel["hawkes"],
        panel["nu"],
        panel["gamma_rh"],
        forecast,
        field["crowding"],
        returns,
        train_end=initial_train,
        kappa=kappa,
    )
    weight = crowd_best_response_weight(
        panel["drift"],
        panel["rough_vol"],
        panel["hawkes"],
        panel["nu"],
        panel["gamma_rh"],
        forecast,
        field["crowding"],
        kappa=kappa,
        kappa_crowd=kappa_crowd,
        w_max=1.0,
    )
    return {
        "weight": weight,
        "positioning": field["positioning"],
        "crowding": field["crowding"],
        "flow": field["flow"],
        "forecast": forecast,
        "kappa_crowd": kappa_crowd,
        "n_probes": len(specs),
    }


def flow_significance(
    forecast: pd.Series,
    returns: pd.Series,
    start: pd.Timestamp,
    lags: int = 5,
) -> dict[str, float]:
    """Out-of-sample slope of the next return on the flow forecast, Newey-West."""
    frame = pd.concat(
        [forecast.rename("x"), returns.shift(-1).rename("y")],
        axis=1,
    ).dropna()
    frame = frame.loc[frame.index >= start]
    if len(frame) < 40:
        return {"n": float(len(frame)), "slope": float("nan"), "t_stat": float("nan"), "corr": float("nan")}
    x = frame["x"].to_numpy(dtype=float)
    y = frame["y"].to_numpy(dtype=float)
    x = x - x.mean()
    y_dm = y - y.mean()
    denom = float(np.dot(x, x))
    slope = float(np.dot(x, y_dm) / denom) if denom > 0 else float("nan")
    resid = y_dm - slope * x
    # Newey-West variance of the slope.
    score = x * resid
    gamma0 = float(np.dot(score, score) / len(score))
    var = gamma0
    for lag in range(1, lags + 1):
        cov = float(np.dot(score[lag:], score[:-lag]) / len(score))
        var += 2.0 * (1.0 - lag / (lags + 1.0)) * cov
    se = math_sqrt(var / len(score)) / (denom / len(score)) if denom > 0 else float("nan")
    t_stat = slope / se if se and np.isfinite(se) and se > 0 else float("nan")
    corr = float(np.corrcoef(frame["x"], frame["y"])[0, 1])
    return {"n": float(len(frame)), "slope": slope, "t_stat": float(t_stat), "corr": corr, "se": float(se)}


def math_sqrt(value: float) -> float:
    return float(np.sqrt(max(value, 0.0)))
