"""Model monitoring: weight drift, calibration, input drift, and PnL alarms."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def layer_snapshot(named_params: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """Per-tensor parameter count and L2 weight norm."""
    out: dict[str, dict[str, float]] = {}
    for name, value in named_params.items():
        arr = np.asarray(value, dtype=float)
        out[name] = {
            "n_params": int(arr.size),
            "weight_norm": float(np.linalg.norm(arr)),
            "mean_abs": float(np.mean(np.abs(arr))) if arr.size else 0.0,
        }
    return out


def weight_drift(
    previous: dict[str, np.ndarray],
    current: dict[str, np.ndarray],
    tol: float = 1e-4,
) -> dict[str, Any]:
    """Relative L2 drift and the count of materially changed parameters."""
    layers: dict[str, dict[str, float]] = {}
    total_prev_sq = 0.0
    total_delta_sq = 0.0
    n_changed = 0
    n_params = 0
    for name, cur in current.items():
        cur_a = np.asarray(cur, dtype=float)
        prev_a = np.asarray(previous.get(name, np.zeros_like(cur_a)), dtype=float)
        if prev_a.shape != cur_a.shape:
            prev_a = np.zeros_like(cur_a)
        delta = cur_a - prev_a
        prev_norm = float(np.linalg.norm(prev_a))
        delta_norm = float(np.linalg.norm(delta))
        rel = delta_norm / prev_norm if prev_norm > 1e-12 else (0.0 if delta_norm < 1e-12 else 1.0)
        changed = int(np.sum(np.abs(delta) > tol))
        layers[name] = {
            "rel_l2": rel,
            "delta_norm": delta_norm,
            "n_changed": changed,
            "n_params": int(cur_a.size),
            "frac_changed": changed / max(cur_a.size, 1),
        }
        total_prev_sq += prev_norm * prev_norm
        total_delta_sq += delta_norm * delta_norm
        n_changed += changed
        n_params += int(cur_a.size)
    rel_l2 = math.sqrt(total_delta_sq) / math.sqrt(total_prev_sq) if total_prev_sq > 0 else 1.0
    return {
        "rel_l2": rel_l2,
        "n_changed": n_changed,
        "n_params": n_params,
        "frac_changed": n_changed / max(n_params, 1),
        "layers": layers,
    }


def is_material_update(
    drift: dict[str, Any],
    rel_l2_min: float = 0.01,
    frac_min: float = 0.01,
    min_params: int = 100,
) -> bool:
    """A change is material only if it moves weights and enough parameters.

    Tiny updates — on the order of a one-percent relative L2 move, or only
    a handful of parameters — are not promoted.
    """
    if float(drift["rel_l2"]) < rel_l2_min:
        return False
    n_changed = int(drift["n_changed"])
    frac = float(drift["frac_changed"])
    return n_changed >= min_params or frac >= frac_min


def population_stability_index(
    reference: np.ndarray,
    current: np.ndarray,
    bins: int = 10,
) -> float:
    """PSI between a reference window and a current window."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if ref.size < bins or cur.size < bins:
        return float("nan")
    edges = np.quantile(ref, np.linspace(0.0, 1.0, bins + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf
    # Unique edges if the reference is degenerate.
    edges = np.unique(edges)
    if edges.size < 3:
        return 0.0
    ref_hist, _ = np.histogram(ref, bins=edges)
    cur_hist, _ = np.histogram(cur, bins=edges)
    ref_p = ref_hist / max(ref_hist.sum(), 1)
    cur_p = cur_hist / max(cur_hist.sum(), 1)
    ref_p = np.clip(ref_p, 1e-4, None)
    cur_p = np.clip(cur_p, 1e-4, None)
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def ks_drift(reference: np.ndarray, current: np.ndarray) -> dict[str, float]:
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if ref.size < 10 or cur.size < 10:
        return {"stat": float("nan"), "pvalue": float("nan")}
    stat, pvalue = stats.ks_2samp(ref, cur)
    return {"stat": float(stat), "pvalue": float(pvalue)}


def pit_values(realized: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Probability integral transform under a Gaussian forecast."""
    sig = np.clip(np.asarray(sigma, dtype=float), 1e-8, None)
    z = (np.asarray(realized, dtype=float) - np.asarray(mu, dtype=float)) / sig
    return stats.norm.cdf(z)


def pit_histogram(pit: np.ndarray, bins: int = 10) -> list[float]:
    pit = np.asarray(pit, dtype=float)
    pit = pit[np.isfinite(pit)]
    if pit.size == 0:
        return [0.0] * bins
    hist, _ = np.histogram(pit, bins=bins, range=(0.0, 1.0), density=False)
    return (hist / pit.size).tolist()


def interval_coverage(
    realized: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    level: float = 0.90,
) -> float:
    z = stats.norm.ppf(0.5 + level / 2.0)
    lo = mu - z * sigma
    hi = mu + z * sigma
    inside = (realized >= lo) & (realized <= hi)
    mask = np.isfinite(realized) & np.isfinite(mu) & np.isfinite(sigma)
    if mask.sum() == 0:
        return float("nan")
    return float(inside[mask].mean())


def rolling_ic(pred: pd.Series, realized: pd.Series, window: int = 63) -> pd.Series:
    """Rolling Spearman correlation of a forecast with the next realized value."""
    frame = pd.concat([pred.rename("p"), realized.rename("y")], axis=1).dropna()
    out = []
    idx = []
    for i in range(window, len(frame) + 1):
        sl = frame.iloc[i - window : i]
        if sl["p"].std() == 0 or sl["y"].std() == 0:
            corr = np.nan
        else:
            corr = float(sl["p"].corr(sl["y"], method="spearman"))
        out.append(corr)
        idx.append(frame.index[i - 1])
    return pd.Series(out, index=idx, name="rolling_ic")


def hit_rate(pred_sign: pd.Series, realized: pd.Series) -> float:
    frame = pd.concat([pred_sign.rename("p"), realized.rename("y")], axis=1).dropna()
    if frame.empty:
        return float("nan")
    return float((np.sign(frame["p"]) == np.sign(frame["y"])).mean())


def time_rescaling_ks(event_times: np.ndarray, compensator_at_events: np.ndarray) -> dict[str, float]:
    """KS test of time-rescaled inter-event compensators against Exp(1).

    Under a correctly specified point process, the increments of the
    compensator between events are i.i.d. Exp(1).
    """
    lam = np.asarray(compensator_at_events, dtype=float)
    if lam.size < 8:
        return {"stat": float("nan"), "pvalue": float("nan"), "n": float(lam.size)}
    gaps = np.diff(np.concatenate([[0.0], lam]))
    gaps = gaps[np.isfinite(gaps) & (gaps > 0)]
    if gaps.size < 8:
        return {"stat": float("nan"), "pvalue": float("nan"), "n": float(gaps.size)}
    stat, pvalue = stats.kstest(gaps, "expon")
    return {"stat": float(stat), "pvalue": float(pvalue), "n": float(gaps.size)}


def hawkes_compensator(events: np.ndarray, mu: float, alpha: float, beta: float) -> np.ndarray:
    """Compensator Lambda(t) at each integer day, using the recursive intensity."""
    n = events.size
    comp = np.zeros(n)
    excitation = 0.0
    decay = math.exp(-beta)
    running = 0.0
    for t in range(n):
        # Integrate intensity over day t using the left-limit intensity.
        intensity = mu + excitation
        running += intensity
        comp[t] = running
        excitation = excitation * decay + (alpha if events[t] > 0 else 0.0)
    return comp


def cusum(
    residual: np.ndarray,
    k: float = 0.5,
    h: float = 5.0,
) -> dict[str, Any]:
    """Two-sided CUSUM on a standardized residual."""
    x = np.asarray(residual, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 5:
        return {"alarm": False, "max_pos": 0.0, "max_neg": 0.0, "path_pos": [], "path_neg": []}
    mu = float(np.mean(x[: max(20, x.size // 5)]))
    sd = float(np.std(x[: max(20, x.size // 5)], ddof=1)) or 1.0
    z = (x - mu) / sd
    pos = 0.0
    neg = 0.0
    path_pos = []
    path_neg = []
    alarm_at = None
    for i, zi in enumerate(z):
        pos = max(0.0, pos + zi - k)
        neg = max(0.0, neg - zi - k)
        path_pos.append(pos)
        path_neg.append(neg)
        if alarm_at is None and (pos > h or neg > h):
            alarm_at = i
    return {
        "alarm": alarm_at is not None,
        "alarm_index": alarm_at,
        "max_pos": float(max(path_pos) if path_pos else 0.0),
        "max_neg": float(max(path_neg) if path_neg else 0.0),
        "path_pos": path_pos,
        "path_neg": path_neg,
    }


def page_hinkley(
    residual: np.ndarray,
    delta: float = 0.005,
    threshold: float = 5.0,
) -> dict[str, Any]:
    """Page-Hinkley drift detector on a residual series."""
    x = np.asarray(residual, dtype=float)
    x = x[np.isfinite(x)]
    mean = 0.0
    cum = 0.0
    min_cum = 0.0
    path = []
    alarm_at = None
    for i, xi in enumerate(x):
        mean += (xi - mean) / (i + 1)
        cum += xi - mean - delta
        min_cum = min(min_cum, cum)
        ph = cum - min_cum
        path.append(ph)
        if alarm_at is None and ph > threshold:
            alarm_at = i
    return {
        "alarm": alarm_at is not None,
        "alarm_index": alarm_at,
        "max": float(max(path) if path else 0.0),
        "path": path,
    }


def diebold_mariano(
    loss_incumbent: np.ndarray,
    loss_candidate: np.ndarray,
    h: int = 1,
) -> dict[str, float]:
    """Diebold-Mariano test on the loss differential.

    d_t = L_incumbent - L_candidate. A positive mean favours the candidate.
    The variance uses a Newey-West lag of h-1 (0 for one-step losses),
    with a small floor so a constant differential does not explode.
    """
    d = np.asarray(loss_incumbent, dtype=float) - np.asarray(loss_candidate, dtype=float)
    d = d[np.isfinite(d)]
    n = d.size
    if n < 20:
        return {"dm": float("nan"), "pvalue": float("nan"), "mean_diff": float("nan"), "n": float(n)}
    mean = float(d.mean())
    lag = max(h - 1, 0)
    gamma0 = float(np.mean((d - mean) ** 2))
    var = gamma0
    for k in range(1, lag + 1):
        cov = float(np.mean((d[k:] - mean) * (d[:-k] - mean)))
        var += 2.0 * (1.0 - k / (lag + 1)) * cov
    var = max(var, 1e-16)
    dm = mean / math.sqrt(var / n)
    # Harvey, Leybourne, Newbold small-sample correction.
    hln = math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    dm_adj = dm * hln
    pvalue = float(2.0 * (1.0 - stats.t.cdf(abs(dm_adj), df=n - 1)))
    return {
        "dm": float(dm_adj),
        "pvalue": pvalue,
        "mean_diff": mean,
        "n": float(n),
    }


def promotion_decision(
    *,
    dm: dict[str, float],
    drift: dict[str, Any],
    alpha: float = 0.05,
    min_effect: float = 1e-5,
    rel_l2_min: float = 0.01,
    frac_min: float = 0.01,
    min_params: int = 100,
) -> dict[str, Any]:
    """Promote only if the candidate wins the DM test and the update is material."""
    pvalue = dm.get("pvalue", float("nan"))
    effect = dm.get("mean_diff", float("nan"))
    stat_ok = bool(np.isfinite(pvalue) and np.isfinite(effect) and pvalue < alpha and effect > min_effect)
    material = is_material_update(drift, rel_l2_min, frac_min, min_params)
    promote = stat_ok and material
    if not material:
        reason = "rejected_immaterial"
    elif not stat_ok:
        reason = "rejected_dm"
    else:
        reason = "promoted"
    return {
        "promote": promote,
        "reason": reason,
        "stat_ok": stat_ok,
        "material": material,
        "pvalue": pvalue,
        "mean_diff": effect,
        "rel_l2": drift.get("rel_l2"),
        "frac_changed": drift.get("frac_changed"),
        "n_changed": drift.get("n_changed"),
    }
