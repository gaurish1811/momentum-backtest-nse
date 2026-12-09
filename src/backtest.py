"""Vectorised monthly-rebalanced cross-sectional momentum backtest.

Signal: 12-1 month momentum = return from t-12 months to t-1 month.
The most recent month is skipped because short-term returns tend to reverse.
On each month-end rebalance the top N stocks by momentum are held equally
weighted for the next month.

Look-ahead bias is avoided because the signal at month-end t uses prices up
to t only, and the portfolio chosen at t earns returns from t to t+1.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import members_on


@dataclass
class Config:
    lookback_months: int = 12
    skip_months: int = 1
    top_n: int = 20
    cost_bps: float = 30.0      # brokerage + STT + impact, per side, in basis points
    slippage_bps: float = 10.0  # extra execution slippage per side
    min_history_months: int = 13
    min_price: float = 20.0     # skip penny stocks


def momentum_signal(monthly_prices: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """12-1 momentum: P(t-skip) / P(t-lookback) - 1."""
    return monthly_prices.shift(cfg.skip_months) / monthly_prices.shift(cfg.lookback_months) - 1


def build_weights(signal: pd.DataFrame, monthly_prices: pd.DataFrame, cfg: Config,
                  constituents: pd.DataFrame | None = None) -> pd.DataFrame:
    """Equal weights on the top-N momentum stocks at each month-end."""
    weights = pd.DataFrame(0.0, index=signal.index, columns=signal.columns)
    history = monthly_prices.notna().cumsum()
    for date in signal.index:
        s = signal.loc[date].dropna()
        eligible = (history.loc[date, s.index] >= cfg.min_history_months) & \
                   (monthly_prices.loc[date, s.index] >= cfg.min_price)
        s = s[eligible]
        if constituents is not None:
            members = members_on(constituents, date)
            s = s[s.index.isin(members)]
        if len(s) < cfg.top_n:
            continue
        picks = s.nlargest(cfg.top_n).index
        weights.loc[date, picks] = 1.0 / cfg.top_n
    return weights


def run_backtest(daily_prices: pd.DataFrame, cfg: Config,
                 constituents: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return a monthly DataFrame with gross/net returns, turnover and costs."""
    monthly = daily_prices.resample("ME").last()
    signal = momentum_signal(monthly, cfg)
    weights = build_weights(signal, monthly, cfg, constituents)

    fwd_returns = monthly.pct_change().shift(-1)          # return over the next month
    gross = (weights * fwd_returns.fillna(0.0)).sum(axis=1)

    # Turnover: sum of absolute weight changes. Weights drift between
    # rebalances; we approximate drift-free (standard for monthly backtests).
    turnover = weights.diff().abs().sum(axis=1)
    turnover.iloc[0] = weights.iloc[0].abs().sum()
    cost_rate = (cfg.cost_bps + cfg.slippage_bps) / 10_000
    costs = turnover * cost_rate

    invested = weights.sum(axis=1) > 0
    out = pd.DataFrame({
        "gross_return": gross,
        "turnover": turnover,
        "cost": costs,
    })
    out["net_return"] = out["gross_return"] - out["cost"]
    out = out[invested].iloc[:-1]                          # last month has no forward return
    out.index.name = "rebalance_date"
    return out


def holdings(weights: pd.DataFrame) -> dict[pd.Timestamp, list[str]]:
    return {d: row[row > 0].index.tolist() for d, row in weights.iterrows() if (row > 0).any()}


def walk_forward(daily_prices: pd.DataFrame, cfg_grid: list[Config],
                 train_years: int = 3, test_years: int = 1,
                 constituents: pd.DataFrame | None = None) -> pd.DataFrame:
    """Pick the best config on each training window (by Sharpe) and
    apply it to the following test window. Returns stitched test returns."""
    from .metrics import sharpe_ratio

    results = {i: run_backtest(daily_prices, c, constituents)["net_return"]
               for i, c in enumerate(cfg_grid)}
    all_dates = results[0].index
    start, end = all_dates.min(), all_dates.max()
    pieces = []
    t = start + pd.DateOffset(years=train_years)
    while t < end:
        train = slice(t - pd.DateOffset(years=train_years), t - pd.DateOffset(days=1))
        test = slice(t, t + pd.DateOffset(years=test_years) - pd.DateOffset(days=1))
        best = max(results, key=lambda i: sharpe_ratio(results[i].loc[train], periods=12))
        seg = results[best].loc[test].to_frame("net_return")
        seg["config_id"] = best
        pieces.append(seg)
        t += pd.DateOffset(years=test_years)
    return pd.concat(pieces) if pieces else pd.DataFrame(columns=["net_return", "config_id"])
