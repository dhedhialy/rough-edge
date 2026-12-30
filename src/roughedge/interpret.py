"""Integrated-gradient attributions for the exposure policy."""

from __future__ import annotations

import numpy as np
import torch

from roughedge.neural import ExposurePolicy


def integrated_gradients(
    model: ExposurePolicy,
    window: np.ndarray,
    w_closed: float,
    steps: int = 16,
) -> np.ndarray:
    """Integrated gradients of the policy weight with respect to the input window.

    The baseline is a zero window and a zero closed-form weight. Returns an
    array of shape (T, F) with the attribution of each input coordinate.
    """
    model.eval()
    x = torch.tensor(window[None, ...], dtype=torch.float32)
    baseline = torch.zeros_like(x)
    wc = torch.tensor([w_closed], dtype=torch.float32)
    wc0 = torch.zeros_like(wc)
    total = torch.zeros_like(x)
    for step in range(1, steps + 1):
        alpha = step / steps
        xi = (baseline + alpha * (x - baseline)).detach().requires_grad_(True)
        wi = (wc0 + alpha * (wc - wc0)).detach().requires_grad_(True)
        weight = model(xi, wi)
        weight.sum().backward()
        if xi.grad is not None:
            total = total + xi.grad.detach()
    avg_grad = total / steps
    attr = (x - baseline) * avg_grad
    return attr.squeeze(0).cpu().numpy()


def mean_feature_attribution(
    model: ExposurePolicy,
    windows: np.ndarray,
    w_closed: np.ndarray,
    max_samples: int = 24,
) -> np.ndarray:
    """Average absolute attribution by feature, over a subsample of dates."""
    n = windows.shape[0]
    if n == 0:
        return np.zeros(windows.shape[-1])
    idx = np.linspace(0, n - 1, num=min(max_samples, n), dtype=int)
    acc = np.zeros(windows.shape[-1])
    for i in idx:
        attr = integrated_gradients(model, windows[i], float(w_closed[i]), steps=8)
        acc += np.mean(np.abs(attr), axis=0)
    return acc / len(idx)
