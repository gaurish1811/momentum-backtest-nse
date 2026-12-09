"""Run the momentum backtest end to end.

Usage:
    python run.py --universe data/nifty500.csv --start 2014-01-01
    python run.py --universe data/nifty500.csv --constituents data/nifty500_history.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.backtest import Config, run_backtest, walk_forward
from src.data import download_benchmark, download_prices, load_constituents_history, load_universe
from src.metrics import equity_curve, summary

OUT = Path("results")


def regime_table(strategy: pd.Series, bench: pd.Series) -> pd.DataFrame:
    """Calendar-year returns: shows how momentum behaves in different markets."""
    df = pd.DataFrame({"strategy": strategy, "nifty50": bench}).dropna()
    yearly = (1 + df).groupby(df.index.year).prod() - 1
    yearly["excess"] = yearly["strategy"] - yearly["nifty50"]
    return yearly


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--universe", default="data/nifty500.csv")
    p.add_argument("--constituents", default=None, help="point-in-time members CSV (date,symbol)")
    p.add_argument("--start", default="2014-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--top-n", type=int, default=20)
    p.add_argument("--cost-bps", type=float, default=30.0)
    args = p.parse_args()

    OUT.mkdir(exist_ok=True)
    symbols = load_universe(args.universe)
    constituents = load_constituents_history(args.constituents) if args.constituents else None
    if constituents is not None:
        symbols = sorted(set(symbols) | set(constituents["symbol"]))
    else:
        print("WARNING: no point-in-time constituents file -> results include survivorship bias.")

    prices = download_prices(symbols, args.start, args.end)
    bench_daily = download_benchmark(start=args.start, end=args.end)
    bench = bench_daily.resample("ME").last().pct_change().shift(-1)

    cfg = Config(top_n=args.top_n, cost_bps=args.cost_bps)
    bt = run_backtest(prices, cfg, constituents)
    bench = bench.reindex(bt.index)

    table = pd.DataFrame({
        "Momentum (net)": summary(bt["net_return"], turnover=bt["turnover"]),
        "Momentum (gross)": summary(bt["gross_return"]),
        "Nifty 50": summary(bench.dropna()),
    })
    print(table.round(3).to_string())
    table.to_csv(OUT / "summary.csv")

    years = regime_table(bt["net_return"], bench)
    print("\nCalendar-year returns:\n", years.round(3).to_string())
    years.to_csv(OUT / "yearly_returns.csv")
    bt.to_csv(OUT / "monthly_returns.csv")

    # Walk-forward: choose lookback/top-N on 3 years, test on the next year
    grid = [Config(lookback_months=lb, top_n=n, cost_bps=args.cost_bps)
            for lb in (6, 9, 12) for n in (10, 20, 30)]
    wf = walk_forward(prices, grid, constituents=constituents)
    if not wf.empty:
        print("\nWalk-forward (out-of-sample):\n",
              summary(wf["net_return"]).round(3).to_string())
        wf.to_csv(OUT / "walk_forward.csv")

    fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                           gridspec_kw={"height_ratios": [3, 1]})
    eq = equity_curve(bt["net_return"])
    eq_b = equity_curve(bench.fillna(0))
    ax[0].plot(eq, label="Momentum top-%d (net)" % cfg.top_n)
    ax[0].plot(eq_b, label="Nifty 50")
    ax[0].set_yscale("log"); ax[0].legend(); ax[0].set_title("Growth of 1")
    dd = eq / eq.cummax() - 1
    ax[1].fill_between(dd.index, dd, 0, alpha=0.4); ax[1].set_title("Drawdown")
    fig.tight_layout(); fig.savefig(OUT / "equity_curve.png", dpi=150)
    print(f"\nSaved results to {OUT.resolve()}")


if __name__ == "__main__":
    main()
