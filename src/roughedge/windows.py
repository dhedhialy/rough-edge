"""Causal sliding windows for the neural models."""

from __future__ import annotations

import numpy as np
import pandas as pd

from roughedge.features import FEATURE_COLUMNS, feature_matrix


def make_windows(
    panel: pd.DataFrame,
    lookback: int,
) -> dict[str, np.ndarray]:
    """Windows ending at t, targets realized on t+1.

    A sample at position i uses rows [i-lookback+1, i] and the return and
    event of row i+1. The last row has no target and is dropped.
    """
    feats = feature_matrix(panel)
    rets = panel["ret"].to_numpy(dtype=float)
    events = panel["event"].to_numpy(dtype=float)
    w_closed = panel["w_closed"].to_numpy(dtype=float)
    sig_cols = [c for c in panel.columns if c.startswith("sig_")]
    sigs = panel[sig_cols].to_numpy(dtype=float) if sig_cols else np.zeros((len(panel), 3))
    xs = []
    ys = []
    es = []
    ws = []
    ss = []
    index = []
    n = len(panel)
    for i in range(lookback - 1, n - 1):
        window = feats[i - lookback + 1 : i + 1]
        if not np.all(np.isfinite(window)):
            continue
        if not np.isfinite(rets[i + 1]) or not np.isfinite(w_closed[i]):
            continue
        xs.append(window)
        ys.append(rets[i + 1])
        es.append(events[i + 1] if np.isfinite(events[i + 1]) else 0.0)
        ws.append(w_closed[i])
        sig_row = sigs[i]
        ss.append(sig_row if np.all(np.isfinite(sig_row)) else np.zeros(sigs.shape[1]))
        index.append(i)
    if not xs:
        f = len(FEATURE_COLUMNS)
        return {
            "x": np.zeros((0, lookback, f)),
            "y": np.zeros(0),
            "event": np.zeros(0),
            "w_closed": np.zeros(0),
            "signature": np.zeros((0, 3)),
            "index": np.zeros(0, dtype=int),
        }
    return {
        "x": np.stack(xs),
        "y": np.asarray(ys, dtype=float),
        "event": np.asarray(es, dtype=float),
        "w_closed": np.asarray(ws, dtype=float),
        "signature": np.stack(ss),
        "index": np.asarray(index, dtype=int),
    }
