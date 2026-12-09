# momentum-backtest-nse

Backtesting a simple momentum strategy on Indian stocks (Nifty 500).

I wanted to check if the classic "buy past winners" idea actually works on NSE stocks once you include costs, or if it only looks good on paper. Every month-end the script ranks stocks by their return over the last 12 months (skipping the most recent month, since short-term returns tend to reverse), buys the top 20 equally, and holds them for a month.

## What it does

- downloads daily prices from Yahoo Finance (`.NS` tickers) and caches them
- 12-1 momentum signal, top 20 stocks, monthly rebalance
- removes stocks with less than 13 months of history or price under ₹20
- charges 30 bps per side + 10 bps slippage on turnover
- compares against Nifty 50: CAGR, volatility, Sharpe, Sortino, max drawdown, Calmar, hit rate, turnover
- year-by-year returns so you can see bad years (2020, 2022 etc.) and not just the average
- walk-forward test: picks lookback (6/9/12 months) and number of stocks (10/20/30) on 3 years of data, then tests on the next year it hasn't seen

## Things I was careful about

**Look-ahead bias**: the signal on a month-end only uses prices up to that day, and returns are measured from the next month.

**Survivorship bias**: if you only use today's Nifty 500 list, you're ignoring companies that dropped out (often the ones that crashed), which makes results look better than they would have been. The script takes an optional `--constituents` file (date, symbol) with historical index members. Without it, it prints a warning.

**Overfitting**: that's why there's a walk-forward test instead of just picking the best parameters on the full period.

## Running it

```
pip install -r requirements.txt
python run.py --universe data/nifty500.csv --start 2014-01-01
```

Get the Nifty 500 list (`ind_nifty500list.csv`) from niftyindices.com and save it as `data/nifty500.csv`. There's a 5-stock sample file in `data/` just to test that things run.

Results get saved in `results/`: summary table, monthly and yearly returns, walk-forward returns and the equity curve plot.

## Results

(adding these after the full run)

## Known issues / TODO

- yfinance data has gaps for some smaller stocks
- weights are reset to equal every month, drift in between is ignored
- no liquidity filter yet, so some small caps would be hard to actually trade in size
- want to try a volatility-adjusted momentum signal next

## Files

- `src/data.py` – downloading/caching prices, universe and historical members
- `src/backtest.py` – signal, portfolio, costs, walk-forward
- `src/metrics.py` – performance numbers
- `run.py` – runs everything and makes the plots
