"""Price download and causal return panels."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from roughedge.config import ASSETS


def download_closes(
    tickers: tuple[str, ...] = ASSETS,
    start: str = "2010-01-01",
    cache_path: Path | None = None,
) -> pd.DataFrame:
    """Download split- and dividend-adjusted closes.

    Falls back to ``cache_path`` when the network request fails.
    """
    cache_path = cache_path or Path("data/raw/closes.csv")
    try:
        import yfinance as yf

        frames: list[pd.Series] = []
        for ticker in tickers:
            raw = yf.download(
                ticker,
                start=start,
                auto_adjust=True,
                progress=False,
                threads=False,
            )
            if raw is None or raw.empty:
                raise RuntimeError(f"empty download for {ticker}")
            close = raw["Close"]
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
            close = close.astype(float).rename(ticker)
            frames.append(close)
        panel = pd.concat(frames, axis=1).sort_index()
        panel.index = pd.to_datetime(panel.index).tz_localize(None)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        panel.to_csv(cache_path)
        return panel
    except Exception:
        if cache_path.exists():
            panel = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            return panel.sort_index()
        raise


def load_closes(cache_path: Path | None = None) -> pd.DataFrame:
    """Load the cached close panel, downloading if the cache is absent."""
    cache_path = cache_path or Path("data/raw/closes.csv")
    if cache_path.exists():
        panel = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        return panel.sort_index()
    return download_closes(cache_path=cache_path)


def asset_returns(closes: pd.Series) -> pd.Series:
    """Simple close-to-close returns on the asset's own calendar."""
    px = closes.dropna().astype(float)
    rets = px.pct_change()
    return rets.dropna()


def log_returns(closes: pd.Series) -> pd.Series:
    px = closes.dropna().astype(float)
    return np.log(px).diff().dropna()
