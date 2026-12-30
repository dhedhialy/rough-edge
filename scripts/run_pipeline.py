#!/usr/bin/env python3
"""End-to-end research pipeline. Writes JSON consumed by the static site."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roughedge.config import ANNUALIZATION, ASSETS, DEFAULT, SEARCH_SPACE, ResearchConfig
from roughedge.data import asset_returns, download_closes, load_closes
from roughedge.execution import ExecParams, compare_schedules, deep_bsde_value
from roughedge.features import FEATURE_COLUMNS, build_feature_panel
from roughedge.neural import ExposurePolicy, count_parameters, train_policy
from roughedge.research import (
    export_policy_onnx,
    run_closed_form_asset,
    run_neural_asset,
    sensitivity_heatmap,
    write_json,
)
from roughedge.windows import make_windows


def _clean(obj):
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return None if not np.isfinite(val) else val
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="Shorter neural training for smoke runs")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-neural", action="store_true")
    args = parser.parse_args()

    cfg = DEFAULT
    if args.fast:
        cfg = ResearchConfig(**{**DEFAULT.__dict__, "sde_epochs": 2, "policy_epochs": 2, "seeds": (0,), "bootstrap_samples": 40})

    cache = ROOT / "data" / "raw" / "closes.csv"
    if args.skip_download:
        closes = load_closes(cache)
    else:
        closes = download_closes(cache_path=cache)

    site_data = ROOT / "site" / "data"
    results_dir = ROOT / "results"
    site_data.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "asof": str(pd.Timestamp(closes.dropna(how="all").index.max()).date()),
        "disclaimer": "Research and simulation only. Not investment advice.",
        "config": cfg.__dict__,
        "search_space": SEARCH_SPACE,
        "assets": {},
    }

    spy_returns = None
    for ticker in ASSETS:
        if ticker not in closes.columns:
            continue
        rets = asset_returns(closes[ticker])
        if len(rets) < cfg.initial_train + 300:
            continue
        print(f"closed-form {ticker}", flush=True)
        closed = run_closed_form_asset(rets, ticker, cfg)
        asset_payload = {
            "start": closed["start"],
            "periods": closed["periods"],
            "metrics": closed["metrics"],
            "curves": closed["curves"],
            "diagnostics": closed["diagnostics"],
        }
        if not args.skip_neural:
            print(f"neural {ticker}", flush=True)
            neural = run_neural_asset(
                closed["panel"],
                rets,
                ticker,
                cfg,
                w_max=cfg.w_max_unlevered,
                hidden=cfg.neural_hidden,
                layers=cfg.neural_layers,
                seeds=cfg.seeds,
                record_monitor=(ticker == "SPY"),
            )
            neural_lev = run_neural_asset(
                closed["panel_lev"],
                rets,
                ticker,
                cfg,
                w_max=cfg.w_max_levered,
                hidden=cfg.neural_hidden,
                layers=cfg.neural_layers,
                seeds=cfg.seeds[:1],
                record_monitor=False,
            )
            asset_payload["metrics"]["neural_policy"] = neural["metrics"]
            asset_payload["metrics"]["neural_policy_lev"] = neural_lev["metrics"]
            asset_payload["curves"]["neural_policy"] = neural["curves"]
            asset_payload["curves"]["neural_policy_lev"] = neural_lev["curves"]
            asset_payload["neural_forecast"] = neural["forecast"]
            if ticker == "SPY":
                asset_payload["monitoring"] = neural["monitoring"]
                summary["parameters"] = {
                    "sde": neural["n_params_sde"],
                    "policy": neural["n_params_policy"],
                    "combined": (neural["n_params_sde"] or 0) + (neural["n_params_policy"] or 0),
                }
        summary["assets"][ticker] = asset_payload
        if ticker == "SPY":
            spy_returns = rets
            write_json(site_data / "spy_monitor.json", _clean(asset_payload.get("monitoring", {})))

    if spy_returns is not None:
        print("sensitivity", flush=True)
        summary["sensitivity"] = sensitivity_heatmap(spy_returns, "SPY", cfg)
        if not args.skip_neural and not args.fast:
            print("wide diagnostic", flush=True)
            panel = build_feature_panel(spy_returns, 252, cfg, w_max=1.0)
            wide = run_neural_asset(
                panel,
                spy_returns,
                "SPY",
                cfg,
                w_max=1.0,
                hidden=cfg.wide_hidden,
                layers=cfg.wide_layers,
                seeds=(0,),
                record_monitor=True,
            )
            base_sharpe = summary["assets"]["SPY"]["metrics"].get("neural_policy", {}).get("sharpe")
            summary["wide_diagnostic"] = {
                "metrics": wide["metrics"],
                "parameters": {
                    "sde": wide["n_params_sde"],
                    "policy": wide["n_params_policy"],
                },
                "training_curves": wide["monitoring"].get("training_curves", []),
                "base_sharpe": base_sharpe,
                "note": (
                    "Wide model is an overfitting diagnostic. Compare its validation "
                    "loss and out-of-sample Sharpe with the base model. It is not a headline strategy."
                ),
            }

    print("execution", flush=True)
    exec_params = ExecParams()
    execution = compare_schedules(exec_params, seed=3, n_paths=30)
    execution["bsde"] = deep_bsde_value(exec_params, seed=3, epochs=30)
    execution["params"] = exec_params.__dict__
    summary["execution"] = execution

    # Production policy for the browser tester: trained on SPY history through
    # the latest close, after the research walk-forward has been recorded.
    if not args.skip_neural and spy_returns is not None:
        print("export onnx", flush=True)
        panel = build_feature_panel(spy_returns, 252, cfg, w_max=1.0)
        windows = make_windows(panel, cfg.lookback)
        n = windows["x"].shape[0]
        split = max(int(n * 0.85), 50)
        policy = ExposurePolicy(len(FEATURE_COLUMNS), hidden=cfg.neural_hidden, layers=cfg.neural_layers, w_max=1.0)
        train_policy(
            policy,
            windows["x"][:split],
            windows["w_closed"][:split],
            windows["y"][:split],
            windows["x"][split:],
            windows["w_closed"][split:],
            windows["y"][split:],
            epochs=cfg.policy_epochs,
            lr=cfg.lr,
            cost=cfg.cost_bps * 1e-4,
            cvar_weight=cfg.cvar_weight,
            seed=0,
        )
        onnx_path = ROOT / "site" / "models" / "policy.onnx"
        export_policy_onnx(policy, onnx_path, cfg.lookback, len(FEATURE_COLUMNS))
        torch.save(policy.state_dict(), ROOT / "results" / "policy_state.pt")
        # Parity fixture: one window, Python weight.
        with torch.no_grad():
            x = torch.tensor(windows["x"][-1:], dtype=torch.float32)
            w = torch.tensor(windows["w_closed"][-1:], dtype=torch.float32)
            py_weight = float(policy(x, w).item())
        fixture = {
            "feature_columns": list(FEATURE_COLUMNS),
            "lookback": cfg.lookback,
            "window": windows["x"][-1].tolist(),
            "w_closed": float(windows["w_closed"][-1]),
            "python_weight": py_weight,
            "n_params": count_parameters(policy),
        }
        write_json(ROOT / "results" / "onnx_fixture.json", fixture)
        write_json(site_data / "model_meta.json", {
            "lookback": cfg.lookback,
            "features": list(FEATURE_COLUMNS),
            "cost_bps": cfg.cost_bps,
            "initial_train": cfg.initial_train,
            "event_sigma": cfg.event_sigma,
            "event_vol_window": cfg.event_vol_window,
            "rv_window": cfg.rv_window,
            "rough_window": cfg.rough_window,
            "hurst_window": cfg.hurst_window,
            "ewma_span": cfg.ewma_span,
            "jump_kappa": cfg.jump_kappa,
            "drift_shrink_n0": cfg.drift_shrink_n0,
            "w_max": 1.0,
        })

    write_json(results_dir / "summary.json", _clean(summary))
    write_json(site_data / "summary.json", _clean(summary))
    print("wrote", site_data / "summary.json", flush=True)


if __name__ == "__main__":
    main()
