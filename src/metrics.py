"""Performance metrics for periodic return series."""
from __future__ import annotations

import numpy as np
import pandas as pd


def equity_curve(returns: pd.Series) -> pd.Series:
    return (1 + returns.fillna(0)).cumprod()


def cagr(returns: pd.Series, periods: int = 12) -> float:
    if returns.empty:
        return float("nan")
    growth = equity_curve(returns).iloc[-1]
    years = len(returns) / periods
    return growth ** (1 / years) - 1


def annual_vol(returns: pd.Series, periods: int = 12) -> float:
    return returns.std(ddof=1) * np.sqrt(periods)


def sharpe_ratio(returns: pd.Series, rf_annual: float = 0.065, periods: int = 12) -> float:
    """Annualised Sharpe; default risk-free ~ Indian 91-day T-bill yield."""
    if len(returns) < 2:
        return float("nan")
    excess = returns - rf_annual / periods
    sd = excess.std(ddof=1)
    return float(excess.mean() / sd * np.sqrt(periods)) if sd > 0 else float("nan")


def sortino_ratio(returns: pd.Series, rf_annual: float = 0.065, periods: int = 12) -> float:
    excess = returns - rf_annual / periods
    downside = excess[excess < 0]
    dd = np.sqrt((downside ** 2).mean()) if len(downside) else 0.0
    return float(excess.mean() / dd * np.sqrt(periods)) if dd > 0 else float("nan")


def max_drawdown(returns: pd.Series) -> float:
    curve = equity_curve(returns)
    return float((curve / curve.cummax() - 1).min())


def calmar_ratio(returns: pd.Series, periods: int = 12) -> float:
    mdd = max_drawdown(returns)
    return cagr(returns, periods) / abs(mdd) if mdd < 0 else float("nan")


def hit_rate(returns: pd.Series) -> float:
    return float((returns > 0).mean())


def summary(returns: pd.Series, periods: int = 12, turnover: pd.Series | None = None) -> pd.Series:
    out = {
        "CAGR": cagr(returns, periods),
        "Ann. volatility": annual_vol(returns, periods),
        "Sharpe": sharpe_ratio(returns, periods=periods),
        "Sortino": sortino_ratio(returns, periods=periods),
        "Max drawdown": max_drawdown(returns),
        "Calmar": calmar_ratio(returns, periods),
        "Hit rate": hit_rate(returns),
        "Months": len(returns),
    }
    if turnover is not None:
        out["Avg monthly turnover"] = float(turnover.mean())
    return pd.Series(out)
