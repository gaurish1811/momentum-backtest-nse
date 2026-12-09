"""Download / cache NSE prices from yfinance."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

CACHE_DIR = Path("data/cache")


def load_universe(path: str | Path) -> list[str]:
    """Symbols from the Nifty 500 csv (niftyindices.com)."""
    df = pd.read_csv(path)
    col = "Symbol" if "Symbol" in df.columns else df.columns[0]
    return sorted(df[col].astype(str).str.strip().unique().tolist())


def load_constituents_history(path: str | Path) -> pd.DataFrame:
    """Historical index members (date, symbol) - to avoid survivorship bias."""
    df = pd.read_csv(path, parse_dates=["date"])
    df["symbol"] = df["symbol"].astype(str).str.strip()
    return df.sort_values("date")


def members_on(constituents: pd.DataFrame, date: pd.Timestamp) -> set[str]:
    past = constituents[constituents["date"] <= date]
    if past.empty:
        return set()
    last_date = past["date"].max()
    return set(past.loc[past["date"] == last_date, "symbol"])


def download_prices(symbols: list[str], start: str, end: str | None = None,
                    refresh: bool = False) -> pd.DataFrame:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"prices_{start}_{end or 'latest'}_{len(symbols)}.parquet"
    if cache.exists() and not refresh:
        return pd.read_parquet(cache)

    tickers = [f"{s}.NS" for s in symbols]
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True,
                      progress=False, group_by="column", threads=True)
    prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    prices.columns = [c.replace(".NS", "") for c in prices.columns]
    prices = prices.dropna(axis=1, how="all").sort_index()
    prices.to_parquet(cache)
    return prices


def download_benchmark(ticker: str = "^NSEI", start: str = "2014-01-01",
                       end: str | None = None) -> pd.Series:
    raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    close = raw["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    return close.rename("benchmark").sort_index()
