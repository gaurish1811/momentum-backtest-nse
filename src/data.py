"""Price data loading for NSE equities.

Prices come from Yahoo Finance via yfinance (NSE tickers end in ".NS").
Downloaded data is cached as Parquet so repeated backtests don't re-download.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

CACHE_DIR = Path("data/cache")


def load_universe(path: str | Path) -> list[str]:
    """Read a symbol list (one column named 'Symbol', NSE format e.g. 'RELIANCE').

    The Nifty 500 list can be downloaded from niftyindices.com
    (ind_nifty500list.csv) and saved to data/nifty500.csv.
    """
    df = pd.read_csv(path)
    col = "Symbol" if "Symbol" in df.columns else df.columns[0]
    return sorted(df[col].astype(str).str.strip().unique().tolist())


def load_constituents_history(path: str | Path) -> pd.DataFrame:
    """Optional point-in-time constituents file with columns: date, symbol.

    Each row means "symbol was in the index from this date until the next
    rebalance date listed for the index". Using this removes survivorship
    bias, because the strategy can only pick stocks that were actually in
    the index on each rebalance date.
    """
    df = pd.read_csv(path, parse_dates=["date"])
    df["symbol"] = df["symbol"].astype(str).str.strip()
    return df.sort_values("date")


def members_on(constituents: pd.DataFrame, date: pd.Timestamp) -> set[str]:
    """Symbols that were index members on a given date."""
    past = constituents[constituents["date"] <= date]
    if past.empty:
        return set()
    last_date = past["date"].max()
    return set(past.loc[past["date"] == last_date, "symbol"])


def download_prices(symbols: list[str], start: str, end: str | None = None,
                    refresh: bool = False) -> pd.DataFrame:
    """Daily adjusted close prices, one column per symbol (without '.NS')."""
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
    """Benchmark index close (default Nifty 50)."""
    raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    close = raw["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    return close.rename("benchmark").sort_index()
