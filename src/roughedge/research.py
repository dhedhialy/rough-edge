"""Walk-forward research engine for the closed-form and neural controllers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from roughedge.backtest import drawdown, equity_curve, strategy_returns
from roughedge.config import ANNUALIZATION, DEFAULT, SEARCH_SPACE, ResearchConfig
from roughedge.data import asset_returns, load_closes
from roughedge.features import FEATURE_COLUMNS, build_feature_panel
from roughedge.interpret import mean_feature_attribution
from roughedge.metrics import (
    block_bootstrap_sharpe,
    deflated_sharpe,
    sharpe,
    subperiod_table,
    summarize,
)
from roughedge.monitor import (
    cusum,
    diebold_mariano,
    hawkes_compensator,
    interval_coverage,
    ks_drift,
    page_hinkley,
    pit_histogram,
    pit_values,
    population_stability_index,
    promotion_decision,
    rolling_ic,
    time_rescaling_ks,
    weight_drift,
)
from roughedge.neural import (
    ExposurePolicy,
    NeuralRoughSDE,
    count_parameters,
    layer_parameter_table,
    predict_policy,
    predict_sde,
    state_numpy,
    train_policy,
    train_sde,
)
from roughedge.windows import make_windows


def _series_payload(series: pd.Series, digits: int = 6) -> dict[str, list]:
    s = series.dropna()
    return {
        "t": [str(pd.Timestamp(i).date()) for i in s.index],
        "v": [round(float(v), digits) for v in s.to_numpy()],
    }


def _downsample(series: pd.Series, step: int = 5) -> pd.Series:
    if len(series) <= 800:
        return series
    return series.iloc[::step]


def run_closed_form_asset(
    returns: pd.Series,
    ticker: str,
    cfg: ResearchConfig,
) -> dict[str, Any]:
    periods = ANNUALIZATION.get(ticker, 365 if ticker.endswith("-USD") else 252)
    panel = build_feature_panel(returns, periods, cfg, w_max=cfg.w_max_unlevered)
    panel_lev = build_feature_panel(returns, periods, cfg, w_max=cfg.w_max_levered)
    strategies = {
        "buy_hold": panel["w_bh"],
        "vol_target": panel["w_vol"],
        "rough_only": panel["w_rough"],
        "hawkes_only": panel["w_hawkes"],
        "rough_hawkes": panel["w_closed"],
        "rough_hawkes_lev": panel_lev["w_closed"],
    }
    # Evaluate only after the initial training window so every rule has the same start.
    start_idx = panel.index[min(cfg.initial_train, len(panel) - 2)]
    results = {}
    curves = {}
    for name, weights in strategies.items():
        bt = strategy_returns(returns, weights, cost_bps=cfg.cost_bps)
        bt = bt.loc[bt.index >= start_idx]
        stats = summarize(bt["net"], periods, bt["weight"])
        stats["bootstrap"] = block_bootstrap_sharpe(
            bt["net"], periods, cfg.bootstrap_samples, cfg.bootstrap_block, seed=7
        )
        stats["dsr"] = deflated_sharpe(bt["net"], periods, cfg.n_trials_headline)
        stats["subperiods"] = subperiod_table(bt["net"], periods)
        results[name] = stats
        eq = equity_curve(bt["net"])
        curves[name] = {
            "equity": _series_payload(_downsample(eq)),
            "drawdown": _series_payload(_downsample(drawdown(eq))),
            "exposure": _series_payload(_downsample(bt["weight"])),
        }
    # Sensitivity of unlevered Rough-Hawkes Sharpe to kappa and event threshold is
    # computed by the caller for the headline asset to keep this function focused.
    diag = {
        "hurst_median": float(panel["hurst"].median(skipna=True)),
        "hawkes_fits": panel.attrs.get("hawkes_fits", pd.DataFrame()).tail(8).to_dict(orient="records"),
        "rough_vol": _series_payload(_downsample(panel["rough_vol"] * np.sqrt(periods))),
        "realized_vol": _series_payload(_downsample(panel["ewma_vol"] * np.sqrt(periods))),
        "hawkes": _series_payload(_downsample(panel["hawkes"])),
    }
    return {
        "panel": panel,
        "panel_lev": panel_lev,
        "metrics": results,
        "curves": curves,
        "diagnostics": diag,
        "start": str(pd.Timestamp(start_idx).date()),
        "periods": periods,
    }


def _fold_slices(n: int, cfg: ResearchConfig) -> list[tuple[int, int, int]]:
    """Return (train_end, test_start, test_end) index positions with an embargo."""
    folds = []
    train_end = cfg.initial_train
    while train_end + cfg.embargo < n - 5:
        test_start = train_end + cfg.embargo
        test_end = min(test_start + cfg.test_block, n)
        folds.append((train_end, test_start, test_end))
        train_end = test_end
    return folds


def run_neural_asset(
    panel: pd.DataFrame,
    returns: pd.Series,
    ticker: str,
    cfg: ResearchConfig,
    w_max: float,
    hidden: int,
    layers: int,
    seeds: tuple[int, ...],
    record_monitor: bool,
) -> dict[str, Any]:
    periods = ANNUALIZATION.get(ticker, 365 if ticker.endswith("-USD") else 252)
    windows = make_windows(panel, cfg.lookback)
    n = len(panel)
    folds = _fold_slices(n, cfg)
    # Map panel row index -> sample position.
    index_to_sample = {int(row): k for k, row in enumerate(windows["index"])}
    oos_weight = pd.Series(np.nan, index=panel.index)
    oos_closed = pd.Series(np.nan, index=panel.index)
    oos_sigma = pd.Series(np.nan, index=panel.index)
    oos_mu = pd.Series(np.nan, index=panel.index)
    oos_lambda = pd.Series(np.nan, index=panel.index)
    seed_weights: list[pd.Series] = []
    monitor_rows: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    curves_train: list[dict[str, Any]] = []
    prev_state: dict[str, np.ndarray] | None = None
    incumbent_policy: ExposurePolicy | None = None
    last_policy: ExposurePolicy | None = None
    last_windows_for_attr: tuple[np.ndarray, np.ndarray] | None = None
    param_table = None
    n_params_sde = None
    n_params_policy = None

    for fold_i, (train_end, test_start, test_end) in enumerate(folds):
        # Samples whose decision row is < train_end - holdout are training;
        # the holdout tail of the training window is reserved for the gate.
        holdout_start_row = max(cfg.lookback, train_end - cfg.holdout)
        train_samples = [
            index_to_sample[r]
            for r in windows["index"]
            if r < holdout_start_row and int(r) in index_to_sample
        ]
        hold_samples = [
            index_to_sample[r]
            for r in windows["index"]
            if holdout_start_row <= r < train_end - 1 and int(r) in index_to_sample
        ]
        test_samples = [
            index_to_sample[r]
            for r in windows["index"]
            if test_start <= r < test_end - 1 and int(r) in index_to_sample
        ]
        if len(train_samples) < 80 or len(test_samples) < 5:
            continue
        tr = np.asarray(train_samples, dtype=int)
        ho = np.asarray(hold_samples, dtype=int) if hold_samples else tr[-40:]
        te = np.asarray(test_samples, dtype=int)

        fold_preds = []
        fold_sigma = []
        fold_mu = []
        fold_lam = []
        candidate_state = None
        candidate_policy = None
        for seed in seeds:
            sde = NeuralRoughSDE(len(FEATURE_COLUMNS), hidden=hidden, layers=layers)
            policy = ExposurePolicy(len(FEATURE_COLUMNS), hidden=hidden, layers=layers, w_max=w_max)
            if n_params_sde is None:
                n_params_sde = count_parameters(sde)
                n_params_policy = count_parameters(policy)
                param_table = {
                    "sde": layer_parameter_table(sde),
                    "policy": layer_parameter_table(policy),
                    "sde_total": n_params_sde,
                    "policy_total": n_params_policy,
                    "combined": n_params_sde + n_params_policy,
                }
            sde_log = train_sde(
                sde,
                windows["x"][tr],
                windows["y"][tr],
                windows["event"][tr],
                windows["signature"][tr],
                windows["x"][ho],
                windows["y"][ho],
                windows["event"][ho],
                epochs=cfg.sde_epochs,
                batch_size=cfg.batch_size,
                lr=cfg.lr,
                mmd_weight=cfg.signature_mmd_weight,
                seed=seed + 17 * fold_i,
            )
            pol_log = train_policy(
                policy,
                windows["x"][tr],
                windows["w_closed"][tr],
                windows["y"][tr],
                windows["x"][ho],
                windows["w_closed"][ho],
                windows["y"][ho],
                epochs=cfg.policy_epochs,
                lr=cfg.lr,
                cost=cfg.cost_bps * 1e-4,
                cvar_weight=cfg.cvar_weight,
                seed=seed + 31 * fold_i,
            )
            pred = predict_policy(policy, windows["x"][te], windows["w_closed"][te])
            sde_hat = predict_sde(sde, windows["x"][te])
            fold_preds.append(pred)
            fold_sigma.append(sde_hat["sigma"])
            fold_mu.append(sde_hat["mu"])
            fold_lam.append(sde_hat["lambda"])
            if seed == seeds[0]:
                candidate_state = state_numpy(policy)
                candidate_policy = policy
                if record_monitor and fold_i == len(folds) - 1:
                    curves_train.append(
                        {
                            "fold": fold_i,
                            "sde_train": sde_log.train_loss,
                            "sde_val": sde_log.val_loss,
                            "policy_train": pol_log.train_loss,
                            "policy_val": pol_log.val_loss,
                            "grad_norm": pol_log.grad_norm,
                            "update_norm": pol_log.update_norm,
                            "weight_norm": pol_log.weight_norm,
                            "sde_grad_norm": sde_log.grad_norm,
                        }
                    )
                elif record_monitor and fold_i % 3 == 0:
                    curves_train.append(
                        {
                            "fold": fold_i,
                            "sde_train": sde_log.train_loss,
                            "sde_val": sde_log.val_loss,
                            "policy_train": pol_log.train_loss,
                            "policy_val": pol_log.val_loss,
                            "grad_norm": pol_log.grad_norm,
                            "update_norm": pol_log.update_norm,
                            "weight_norm": pol_log.weight_norm,
                        }
                    )

        mean_pred = np.mean(np.stack(fold_preds), axis=0)
        dispersion = np.std(np.stack(fold_preds), axis=0) if len(fold_preds) > 1 else np.zeros_like(mean_pred)
        # Uncertainty shrinks the neural correction toward the closed-form weight.
        closed = windows["w_closed"][te]
        shrunk = closed + (mean_pred - closed) / (1.0 + dispersion)
        shrunk = np.clip(shrunk, 0.0, w_max)
        rows = windows["index"][te]
        dates = panel.index[rows]
        oos_weight.loc[dates] = shrunk
        oos_closed.loc[dates] = closed
        oos_sigma.loc[dates] = np.mean(np.stack(fold_sigma), axis=0)
        oos_mu.loc[dates] = np.mean(np.stack(fold_mu), axis=0)
        oos_lambda.loc[dates] = np.mean(np.stack(fold_lam), axis=0)

        if record_monitor and candidate_state is not None:
            if prev_state is None:
                drift = weight_drift(candidate_state, candidate_state, tol=cfg.weight_change_tol)
                # First fit is the initial production model.
                decisions.append(
                    {
                        "fold": fold_i,
                        "date": str(pd.Timestamp(panel.index[min(train_end, n - 1)]).date()),
                        "promote": True,
                        "reason": "initial_fit",
                        "rel_l2": 0.0,
                    }
                )
                incumbent_policy = candidate_policy
                prev_state = candidate_state
            else:
                drift = weight_drift(prev_state, candidate_state, tol=cfg.weight_change_tol)
                # Holdout losses: negative log growth proxy = -weight * next return.
                if incumbent_policy is not None and len(ho) >= 20:
                    inc = predict_policy(incumbent_policy, windows["x"][ho], windows["w_closed"][ho])
                    cand = predict_policy(candidate_policy, windows["x"][ho], windows["w_closed"][ho])
                    # Loss = -pnl, so a lower loss is better. DM uses incumbent - candidate.
                    loss_inc = -(inc * windows["y"][ho])
                    loss_cand = -(cand * windows["y"][ho])
                    dm = diebold_mariano(loss_inc, loss_cand)
                else:
                    dm = {"dm": float("nan"), "pvalue": float("nan"), "mean_diff": float("nan"), "n": 0.0}
                decision = promotion_decision(
                    dm=dm,
                    drift=drift,
                    alpha=cfg.dm_alpha,
                    min_effect=cfg.dm_min_effect,
                    rel_l2_min=cfg.material_rel_l2,
                    frac_min=cfg.material_frac,
                    min_params=cfg.material_min_params,
                )
                decision.update(
                    {
                        "fold": fold_i,
                        "date": str(pd.Timestamp(panel.index[min(train_end, n - 1)]).date()),
                        "dm": dm.get("dm"),
                        "mode": "full",
                    }
                )
                # Per-layer option: if the full update fails the gate, try a head-only refit
                # is recorded as not attempted when the full candidate already passes or
                # when the change is immaterial. A head-only candidate is evaluated when
                # the encoder drift is large but the statistical test fails.
                if (not decision["promote"]) and incumbent_policy is not None and len(ho) >= 20:
                    head_policy = ExposurePolicy(
                        len(FEATURE_COLUMNS), hidden=hidden, layers=layers, w_max=w_max
                    )
                    head_policy.load_state_dict(incumbent_policy.state_dict())
                    for name, param in head_policy.named_parameters():
                        if not name.startswith("head") and name != "scale":
                            param.requires_grad = False
                    train_policy(
                        head_policy,
                        windows["x"][tr],
                        windows["w_closed"][tr],
                        windows["y"][tr],
                        windows["x"][ho],
                        windows["w_closed"][ho],
                        windows["y"][ho],
                        epochs=max(2, cfg.policy_epochs // 2),
                        lr=cfg.lr,
                        cost=cfg.cost_bps * 1e-4,
                        cvar_weight=cfg.cvar_weight,
                        seed=fold_i + 99,
                    )
                    head_pred = predict_policy(head_policy, windows["x"][ho], windows["w_closed"][ho])
                    inc = predict_policy(incumbent_policy, windows["x"][ho], windows["w_closed"][ho])
                    dm_head = diebold_mariano(-(inc * windows["y"][ho]), -(head_pred * windows["y"][ho]))
                    head_drift = weight_drift(prev_state, state_numpy(head_policy), tol=cfg.weight_change_tol)
                    head_decision = promotion_decision(
                        dm=dm_head,
                        drift=head_drift,
                        alpha=cfg.dm_alpha,
                        min_effect=cfg.dm_min_effect,
                        rel_l2_min=cfg.material_rel_l2,
                        frac_min=cfg.material_frac,
                        min_params=cfg.material_min_params,
                    )
                    decision["head_only"] = {
                        "promote": head_decision["promote"],
                        "pvalue": head_decision["pvalue"],
                        "mean_diff": head_decision["mean_diff"],
                        "rel_l2": head_decision["rel_l2"],
                        "n_changed": head_decision["n_changed"],
                    }
                    if head_decision["promote"]:
                        decision["promote"] = True
                        decision["reason"] = "promoted_head_only"
                        decision["mode"] = "head_only"
                        candidate_policy = head_policy
                        candidate_state = state_numpy(head_policy)
                decisions.append(decision)
                if decision["promote"]:
                    incumbent_policy = candidate_policy
                    prev_state = candidate_state
            layer_rel = {k: v["rel_l2"] for k, v in drift["layers"].items()}
            monitor_rows.append(
                {
                    "fold": fold_i,
                    "date": str(pd.Timestamp(panel.index[min(train_end, n - 1)]).date()),
                    "rel_l2": drift["rel_l2"],
                    "frac_changed": drift["frac_changed"],
                    "n_changed": drift["n_changed"],
                    "n_params": drift["n_params"],
                    "layers": layer_rel,
                }
            )
        last_policy = candidate_policy
        last_windows_for_attr = (windows["x"][te], windows["w_closed"][te])

    # Research walk-forward always uses the newly trained ensemble on the next block.
    # The promotion log is the production gate and does not rewrite the research curve.
    weights = oos_weight.copy()
    # Before the first neural prediction, hold the closed-form weight so the curve is defined.
    weights = weights.fillna(panel["w_closed"])
    bt = strategy_returns(returns, weights, cost_bps=cfg.cost_bps)
    start = panel.index[min(cfg.initial_train + cfg.embargo, len(panel) - 2)]
    bt = bt.loc[bt.index >= start]
    stats = summarize(bt["net"], periods, bt["weight"])
    stats["bootstrap"] = block_bootstrap_sharpe(
        bt["net"], periods, cfg.bootstrap_samples, cfg.bootstrap_block, seed=11
    )
    stats["dsr"] = deflated_sharpe(bt["net"], periods, cfg.n_trials_headline)

    monitoring = {}
    if record_monitor:
        realized_next = returns.shift(-1)
        aligned = pd.concat(
            [
                oos_sigma.rename("sigma"),
                oos_mu.rename("mu"),
                realized_next.rename("y"),
                panel["rough_vol"].rename("rough"),
            ],
            axis=1,
        ).dropna()
        if len(aligned) > 30:
            pit = pit_values(aligned["y"].to_numpy(), aligned["mu"].to_numpy(), aligned["sigma"].to_numpy())
            monitoring["pit_hist"] = pit_histogram(pit)
            monitoring["coverage_90"] = interval_coverage(
                aligned["y"].to_numpy(), aligned["mu"].to_numpy(), aligned["sigma"].to_numpy(), 0.90
            )
            monitoring["vol_ic"] = float(
                pd.Series(aligned["sigma"]).corr(aligned["y"].abs(), method="spearman")
            )
            ic = rolling_ic(aligned["sigma"], aligned["y"].abs(), window=63)
            monitoring["rolling_ic"] = _series_payload(_downsample(ic, 3))
            # Calibration: predicted sigma vs realized absolute return, binned means.
            monitoring["pred_vol_mean"] = float(aligned["sigma"].mean())
            monitoring["realized_abs_mean"] = float(aligned["y"].abs().mean())
        # Hawkes time-rescaling on the classical fit, last parameters if available.
        fits = panel.attrs.get("hawkes_fits", pd.DataFrame())
        if isinstance(fits, pd.DataFrame) and len(fits):
            last = fits.iloc[-1]
            events = panel["event"].fillna(0).to_numpy()
            comp = hawkes_compensator(events, float(last["mu"]), float(last["alpha"]), float(last["beta"]))
            event_idx = np.flatnonzero(events > 0)
            monitoring["hawkes_ks"] = time_rescaling_ks(event_idx.astype(float), comp[event_idx])
        # Input drift: first research year vs last year.
        feat = panel["rough_vol"].dropna()
        if len(feat) > 400:
            monitoring["psi_rough_vol"] = population_stability_index(
                feat.iloc[:252].to_numpy(), feat.iloc[-252:].to_numpy(), bins=cfg.psi_bins
            )
            monitoring["ks_rough_vol"] = ks_drift(feat.iloc[:252].to_numpy(), feat.iloc[-252:].to_numpy())
        resid = bt["net"] - bt["net"].rolling(63, min_periods=20).mean()
        monitoring["cusum"] = {
            k: v for k, v in cusum(resid.dropna().to_numpy()).items() if k not in ("path_pos", "path_neg")
        }
        cus = cusum(resid.dropna().to_numpy())
        monitoring["cusum_path"] = cus["path_pos"][:: max(1, len(cus["path_pos"]) // 200)]
        ph = page_hinkley(resid.dropna().to_numpy())
        monitoring["page_hinkley"] = {k: v for k, v in ph.items() if k != "path"}
        monitoring["exposure_hist"] = np.histogram(
            bt["weight"].dropna().to_numpy(), bins=10, range=(0.0, max(w_max, 1.0))
        )[0].tolist()
        if last_policy is not None and last_windows_for_attr is not None:
            attr = mean_feature_attribution(last_policy, last_windows_for_attr[0], last_windows_for_attr[1])
            monitoring["attributions"] = {
                name: float(val) for name, val in zip(FEATURE_COLUMNS, attr)
            }
        monitoring["weight_drift"] = monitor_rows
        monitoring["decisions"] = decisions
        monitoring["training_curves"] = curves_train
        monitoring["parameters"] = param_table

    eq = equity_curve(bt["net"])
    return {
        "metrics": stats,
        "curves": {
            "equity": _series_payload(_downsample(eq)),
            "drawdown": _series_payload(_downsample(drawdown(eq))),
            "exposure": _series_payload(_downsample(bt["weight"])),
            "closed": _series_payload(_downsample(oos_closed.dropna())),
            "neural": _series_payload(_downsample(oos_weight.dropna())),
        },
        "forecast": {
            "sigma": _series_payload(_downsample(oos_sigma.dropna())),
            "lambda": _series_payload(_downsample(oos_lambda.dropna())),
        },
        "monitoring": monitoring,
        "n_params_sde": n_params_sde,
        "n_params_policy": n_params_policy,
        "weights": weights,
        "start": str(pd.Timestamp(start).date()),
    }


def sensitivity_heatmap(
    returns: pd.Series,
    ticker: str,
    cfg: ResearchConfig,
) -> dict[str, Any]:
    """Sharpe of Rough-Hawkes across kappa and event threshold. Diagnostic grid."""
    periods = ANNUALIZATION.get(ticker, 365 if ticker.endswith("-USD") else 252)
    kappas = [0.0, 0.5, 1.0, 1.5, 2.0]
    events = [1.5, 2.0, 2.5]
    grid = []
    base = build_feature_panel(returns, periods, cfg, w_max=1.0)
    start = base.index[min(cfg.initial_train, len(base) - 2)]
    for k_evt in events:
        row = []
        for kappa in kappas:
            local = ResearchConfig(**{**cfg.__dict__, "event_sigma": k_evt, "jump_kappa": kappa})
            panel = build_feature_panel(returns, periods, local, w_max=1.0)
            bt = strategy_returns(returns, panel["w_closed"], cost_bps=cfg.cost_bps)
            bt = bt.loc[bt.index >= start]
            row.append(sharpe(bt["net"], periods))
        grid.append(row)
    return {"kappas": kappas, "event_sigma": events, "sharpe": grid, "note": "Diagnostic only; not used to select the headline parameters."}


def export_policy_onnx(model: ExposurePolicy, path: Path, lookback: int, n_features: int) -> None:
    model.eval()
    dummy_x = torch.zeros(1, lookback, n_features)
    dummy_w = torch.zeros(1)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (dummy_x, dummy_w),
        str(path),
        input_names=["window", "w_closed"],
        output_names=["weight"],
        dynamic_axes={"window": {0: "batch"}, "w_closed": {0: "batch"}, "weight": {0: "batch"}},
        opset_version=18,
        dynamo=False,
    )
    # Keep a single file so the static site does not need an external tensor blob.
    import onnx

    loaded = onnx.load(str(path), load_external_data=True)
    onnx.save_model(loaded, str(path), save_as_external_data=False)
    sidecar = path.with_suffix(path.suffix + ".data")
    if sidecar.exists():
        sidecar.unlink()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str))
