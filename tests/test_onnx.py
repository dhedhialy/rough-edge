"""Browser model export must match the PyTorch policy."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_onnx_matches_pytorch_fixture() -> None:
    onnx_path = ROOT / "site" / "models" / "policy.onnx"
    fixture_path = ROOT / "results" / "onnx_fixture.json"
    state_path = ROOT / "results" / "policy_state.pt"
    if not onnx_path.exists() or not fixture_path.exists() or not state_path.exists():
        pytest.skip("production model has not been exported")
    import onnxruntime as ort
    import torch

    from roughedge.features import FEATURE_COLUMNS
    from roughedge.neural import ExposurePolicy

    fixture = json.loads(fixture_path.read_text())
    policy = ExposurePolicy(len(FEATURE_COLUMNS), hidden=40, layers=2, w_max=1.0)
    policy.load_state_dict(torch.load(state_path, map_location="cpu"))
    policy.eval()
    window = torch.tensor(fixture["window"], dtype=torch.float32).unsqueeze(0)
    closed = torch.tensor([0.75], dtype=torch.float32)
    with torch.no_grad():
        expected = float(policy(window, closed).item())
    session = ort.InferenceSession(str(onnx_path))
    actual = session.run(
        None,
        {"window": window.numpy(), "w_closed": closed.numpy()},
    )[0]
    assert abs(float(np.asarray(actual).reshape(-1)[0]) - expected) < 1e-5
