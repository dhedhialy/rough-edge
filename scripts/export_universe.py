#!/usr/bin/env python3
"""Download the tester universe and write compact close JSON."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roughedge.universe import UNIVERSE


def main() -> None:
    import yfinance as yf

    out_dir = ROOT / "site" / "data" / "universe"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = ROOT / "data" / "raw" / "universe_closes.csv"
    frames = []
    ok = []
    for ticker in UNIVERSE:
        for attempt in range(3):
            try:
                raw = yf.download(ticker, start="2010-01-01", auto_adjust=True, progress=False, threads=False)
                if raw is None or raw.empty:
                    raise RuntimeError("empty")
                close = raw["Close"]
                if isinstance(close, pd.DataFrame):
                    close = close.iloc[:, 0]
                close = close.astype(float).dropna()
                if len(close) < 400:
                    raise RuntimeError("short history")
                frames.append(close.rename(ticker))
                ok.append(ticker)
                payload = {
                    "ticker": ticker,
                    "t": [str(pd.Timestamp(i).date()) for i in close.index],
                    "c": [round(float(v), 4) for v in close.to_numpy()],
                }
                (out_dir / f"{ticker}.json").write_text(json.dumps(payload, separators=(",", ":")))
                break
            except Exception as exc:
                print(f"retry {ticker} {attempt} {exc}", flush=True)
                time.sleep(1.5 * (attempt + 1))
        else:
            print(f"failed {ticker}", flush=True)
    if frames:
        panel = pd.concat(frames, axis=1).sort_index()
        cache.parent.mkdir(parents=True, exist_ok=True)
        panel.to_csv(cache)
    index = {"tickers": ok, "asof": str(pd.Timestamp.today().date()), "n": len(ok)}
    (ROOT / "site" / "data" / "universe.json").write_text(json.dumps(index))
    print(f"wrote {len(ok)} tickers", flush=True)


if __name__ == "__main__":
    main()
