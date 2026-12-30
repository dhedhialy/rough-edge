"""Neural rough-volatility SDE, neural Hawkes intensity, and exposure policy.

The continuous state is log-price and log-volatility. Drift and diffusion
are produced by a recurrent network conditioned on the causal history.
Log-volatility also receives a rough Volterra increment whose kernel
exponent is a learned Hurst parameter. Jump intensity is a neural Hawkes
head. The exposure policy is a second recurrent network that outputs a
residual correction to the closed-form Rough-Hawkes weight.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


def count_parameters(module: nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))


def layer_parameter_table(module: nn.Module) -> list[dict[str, int | str]]:
    rows: list[dict[str, int | str]] = []
    for name, param in module.named_parameters():
        if param.requires_grad:
            rows.append({"name": name, "n_params": int(param.numel())})
    return rows


class NeuralRoughSDE(nn.Module):
    """History-conditioned drift, rough diffusion, and neural Hawkes intensity."""

    def __init__(self, n_features: int, hidden: int = 40, layers: int = 2) -> None:
        super().__init__()
        self.encoder = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
        )
        self.mu_head = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.vol_head = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.hawkes_head = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.h_raw = nn.Parameter(torch.tensor(0.0))
        self.rough_scale = nn.Parameter(torch.tensor(0.1))

    def hurst(self) -> torch.Tensor:
        # Learned H constrained to the rough interval (0.05, 0.49).
        return 0.05 + 0.44 * torch.sigmoid(self.h_raw)

    def forward(self, window: torch.Tensor) -> dict[str, torch.Tensor]:
        # window: (B, T, F). Channel 4 is log rough vol when features follow FEATURE_COLUMNS.
        encoded, _ = self.encoder(window)
        h = encoded[:, -1, :]
        mu = 0.02 * torch.tanh(self.mu_head(h)).squeeze(-1)
        base_vol = self.vol_head(h).squeeze(-1)
        hurst = self.hurst()
        # Discrete Volterra weights k^{H-1} on the log-vol channel, most recent last.
        t_len = window.shape[1]
        lags = torch.arange(t_len, 0, -1, device=window.device, dtype=window.dtype)
        kernel = lags ** (hurst - 1.0)
        kernel = kernel / kernel.sum()
        log_vol_path = window[:, :, 4]
        rough = torch.sum(kernel.unsqueeze(0) * log_vol_path, dim=1)
        sigma = torch.nn.functional.softplus(base_vol + self.rough_scale * rough) + 1e-4
        lam = torch.nn.functional.softplus(self.hawkes_head(h)).squeeze(-1) + 1e-5
        return {"mu": mu, "sigma": sigma, "lambda": lam, "hurst": hurst.expand_as(mu)}


class ExposurePolicy(nn.Module):
    """Sequence policy that corrects the closed-form Rough-Hawkes exposure."""

    def __init__(self, n_features: int, hidden: int = 40, layers: int = 2, w_max: float = 1.0) -> None:
        super().__init__()
        self.w_max = w_max
        self.encoder = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            dropout=0.1 if layers > 1 else 0.0,
        )
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.scale = nn.Parameter(torch.tensor(0.25))

    def forward(self, window: torch.Tensor, w_closed: torch.Tensor) -> torch.Tensor:
        encoded, _ = self.encoder(window)
        residual = torch.tanh(self.head(encoded[:, -1, :]).squeeze(-1))
        weight = w_closed + self.scale * residual
        return torch.clamp(weight, 0.0, self.w_max)


def gaussian_nll(realized: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Euler-Maruyama transition negative log-likelihood, daily step."""
    var = sigma * sigma
    return 0.5 * torch.log(2.0 * torch.pi * var) + 0.5 * (realized - mu) ** 2 / var


def point_process_nll(events: torch.Tensor, intensity: torch.Tensor) -> torch.Tensor:
    """Daily Bernoulli likelihood induced by a Poisson intensity.

    P(event) = 1 - exp(-lambda). This is the discrete observation model
    for the point-process term of the joint likelihood.
    """
    p = 1.0 - torch.exp(-intensity)
    p = torch.clamp(p, 1e-5, 1.0 - 1e-5)
    return -(events * torch.log(p) + (1.0 - events) * torch.log(1.0 - p))


def signature_mmd(real_sig: torch.Tensor, sim_sig: torch.Tensor) -> torch.Tensor:
    """Linear-time MMD on truncated signatures with an RBF kernel."""
    def rbf(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # Median heuristic bandwidth, detached.
        with torch.no_grad():
            sample = torch.cat([a, b], dim=0)
            if sample.shape[0] > 64:
                sample = sample[:64]
            d = torch.cdist(sample, sample)
            bw = torch.median(d[d > 0]) if torch.any(d > 0) else torch.tensor(1.0)
            bw = torch.clamp(bw, min=1e-3)
        return torch.exp(-torch.cdist(a, b) ** 2 / (2.0 * bw * bw))

    k_xx = rbf(real_sig, real_sig).mean()
    k_yy = rbf(sim_sig, sim_sig).mean()
    k_xy = rbf(real_sig, sim_sig).mean()
    return k_xx + k_yy - 2.0 * k_xy


@dataclass
class TrainLog:
    train_loss: list[float]
    val_loss: list[float]
    grad_norm: list[float]
    update_norm: list[float]
    weight_norm: list[float]


def _norms(module: nn.Module) -> float:
    total = 0.0
    for p in module.parameters():
        total += float(p.detach().pow(2).sum().item())
    return float(np.sqrt(total))


def train_sde(
    model: NeuralRoughSDE,
    windows: np.ndarray,
    next_ret: np.ndarray,
    next_event: np.ndarray,
    signatures: np.ndarray,
    val_windows: np.ndarray,
    val_ret: np.ndarray,
    val_event: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    mmd_weight: float,
    seed: int,
) -> TrainLog:
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    x = torch.tensor(windows, dtype=torch.float32)
    y = torch.tensor(next_ret, dtype=torch.float32)
    e = torch.tensor(next_event, dtype=torch.float32)
    sig = torch.tensor(signatures, dtype=torch.float32)
    xv = torch.tensor(val_windows, dtype=torch.float32)
    yv = torch.tensor(val_ret, dtype=torch.float32)
    ev = torch.tensor(val_event, dtype=torch.float32)
    log = TrainLog([], [], [], [], [])
    n = x.shape[0]
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n)
        losses = []
        grad_norms = []
        before = {k: v.detach().clone() for k, v in model.state_dict().items()}
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad()
            out = model(x[idx])
            loss = gaussian_nll(y[idx], out["mu"], out["sigma"]).mean()
            loss = loss + point_process_nll(e[idx], out["lambda"]).mean()
            if mmd_weight > 0 and idx.numel() >= 8:
                # One-step simulated signature proxy: predicted moments as a 3-vector path summary.
                sim = torch.stack([out["mu"], out["sigma"], out["lambda"]], dim=1)
                real = sig[idx][:, :3]
                loss = loss + mmd_weight * signature_mmd(real, sim)
            loss.backward()
            gn = float(nn.utils.clip_grad_norm_(model.parameters(), 5.0))
            opt.step()
            losses.append(float(loss.item()))
            grad_norms.append(gn)
        update = 0.0
        for k, v in model.state_dict().items():
            update += float((v.detach() - before[k]).pow(2).sum().item())
        model.eval()
        with torch.no_grad():
            out_v = model(xv)
            val = gaussian_nll(yv, out_v["mu"], out_v["sigma"]).mean()
            val = val + point_process_nll(ev, out_v["lambda"]).mean()
        log.train_loss.append(float(np.mean(losses)))
        log.val_loss.append(float(val.item()))
        log.grad_norm.append(float(np.mean(grad_norms)))
        log.update_norm.append(float(np.sqrt(update)))
        log.weight_norm.append(_norms(model))
    return log


def _strategy_loss(
    weights: torch.Tensor,
    next_ret: torch.Tensor,
    cost: float,
    cvar_weight: float,
) -> torch.Tensor:
    prev = torch.cat([weights[:1], weights[:-1]])
    turnover = torch.abs(weights - prev)
    pnl = weights * next_ret - cost * turnover
    growth = torch.log(torch.clamp(1.0 + pnl, min=1e-4))
    # CVaR of losses at the 5% tail.
    losses = -pnl
    k = max(1, int(0.05 * losses.numel()))
    tail = torch.topk(losses, k).values.mean()
    return -growth.mean() + cvar_weight * tail


def train_policy(
    model: ExposurePolicy,
    windows: np.ndarray,
    w_closed: np.ndarray,
    next_ret: np.ndarray,
    val_windows: np.ndarray,
    val_w: np.ndarray,
    val_ret: np.ndarray,
    epochs: int,
    lr: float,
    cost: float,
    cvar_weight: float,
    seed: int,
) -> TrainLog:
    """Train the policy through a differentiable backtest on contiguous windows.

    Batches are contiguous segments so turnover is well-defined.
    """
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    x = torch.tensor(windows, dtype=torch.float32)
    wc = torch.tensor(w_closed, dtype=torch.float32)
    y = torch.tensor(next_ret, dtype=torch.float32)
    xv = torch.tensor(val_windows, dtype=torch.float32)
    wv = torch.tensor(val_w, dtype=torch.float32)
    yv = torch.tensor(val_ret, dtype=torch.float32)
    log = TrainLog([], [], [], [], [])
    n = x.shape[0]
    seg = min(64, n)
    for _ in range(epochs):
        model.train()
        losses = []
        grads = []
        before = {k: v.detach().clone() for k, v in model.state_dict().items()}
        starts = list(range(0, max(n - seg, 1), seg))
        for start in starts:
            sl = slice(start, min(start + seg, n))
            opt.zero_grad()
            w = model(x[sl], wc[sl])
            loss = _strategy_loss(w, y[sl], cost, cvar_weight)
            loss.backward()
            gn = float(nn.utils.clip_grad_norm_(model.parameters(), 5.0))
            opt.step()
            losses.append(float(loss.item()))
            grads.append(gn)
        update = 0.0
        for k, v in model.state_dict().items():
            update += float((v.detach() - before[k]).pow(2).sum().item())
        model.eval()
        with torch.no_grad():
            wv_hat = model(xv, wv)
            val = _strategy_loss(wv_hat, yv, cost, cvar_weight)
        log.train_loss.append(float(np.mean(losses)) if losses else float("nan"))
        log.val_loss.append(float(val.item()))
        log.grad_norm.append(float(np.mean(grads)) if grads else float("nan"))
        log.update_norm.append(float(np.sqrt(update)))
        log.weight_norm.append(_norms(model))
    return log


@torch.no_grad()
def predict_policy(model: ExposurePolicy, windows: np.ndarray, w_closed: np.ndarray) -> np.ndarray:
    model.eval()
    x = torch.tensor(windows, dtype=torch.float32)
    wc = torch.tensor(w_closed, dtype=torch.float32)
    return model(x, wc).cpu().numpy()


@torch.no_grad()
def predict_sde(model: NeuralRoughSDE, windows: np.ndarray) -> dict[str, np.ndarray]:
    model.eval()
    x = torch.tensor(windows, dtype=torch.float32)
    out = model(x)
    return {k: v.cpu().numpy() for k, v in out.items()}


def state_numpy(module: nn.Module) -> dict[str, np.ndarray]:
    return {k: v.detach().cpu().numpy() for k, v in module.state_dict().items()}
