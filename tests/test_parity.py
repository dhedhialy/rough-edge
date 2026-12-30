"""Closed-form browser engine must match the Python controller."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from roughedge.config import DEFAULT
from roughedge.data import asset_returns, load_closes
from roughedge.features import build_feature_panel

ROOT = Path(__file__).resolve().parents[1]


def test_js_closed_form_matches_python_on_spy_tail() -> None:
    closes = load_closes(ROOT / "data" / "raw" / "closes.csv")["SPY"].dropna()
    # Use a trailing window so the Node run stays short, but long enough for warmup.
    # Full history, so the frozen Kelly multiplier uses the same training window.
    returns = asset_returns(closes)
    panel = build_feature_panel(returns, 252, DEFAULT, w_max=1.0)
    fixture = {
        "dates": [str(i.date()) for i in closes.index],
        "closes": [float(v) for v in closes.to_numpy()],
    }
    fixture_path = ROOT / "results" / "parity_input.json"
    fixture_path.parent.mkdir(parents=True, exist_ok=True)
    fixture_path.write_text(json.dumps(fixture))
    script = ROOT / "tests" / "parity_runner.js"
    proc = subprocess.run(
        ["node", str(script), str(fixture_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    js = json.loads(proc.stdout)
    py_w = panel["w_closed"].to_numpy()
    js_w = np.asarray(js["wClosed"], dtype=float)
    # Compare the last 120 decision weights, after both warmups.
    diff = np.abs(py_w[-120:] - js_w[-120:])
    assert np.nanmax(diff) < 0.02, f"max weight diff {np.nanmax(diff)}"
    assert abs(float(panel["gamma_rh"].iloc[-1]) - float(js["gamma"])) < 0.05
