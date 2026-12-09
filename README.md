# Momentum Strategy Backtest on NSE Equities

A systematic **12-1 month cross-sectional momentum** strategy on Nifty 500 stocks, rebalanced monthly into the top 20 names, with transaction costs, slippage and walk-forward testing. Benchmarked against the Nifty 50.

## Strategy

| Item | Choice | Why |
| --- | --- | --- |
| Signal | Return from t-12 to t-1 months | Classic Jegadeesh–Titman momentum; skipping the last month avoids short-term reversal |
| Universe | Nifty 500 (optionally point-in-time members) | Liquid Indian large/mid/small caps |
| Portfolio | Top 20 by signal, equal weight | Simple, diversified |
| Rebalance | Month-end | Balances signal freshness and turnover |
| Filters | ≥ 13 months of history, price ≥ ₹20 | Avoid new listings and penny stocks |
| Costs | 30 bps per side + 10 bps slippage | Brokerage, STT, impact |

## Avoiding common backtest mistakes

- **Look-ahead bias:** the signal at month-end *t* uses prices up to *t*; the portfolio earns returns from *t* to *t+1*.
- **Survivorship bias:** pass `--constituents` with a point-in-time membership file (`date,symbol`) so the strategy can only buy stocks that were in the index at that time. Without it the script prints a warning.
- **Overfitting:** parameters (lookback 6/9/12, top-N 10/20/30) are chosen by walk-forward: best Sharpe on 3 years, applied to the next unseen year.
- **Costs:** results are reported both gross and net of costs, with average turnover.

## Metrics

CAGR, annual volatility, Sharpe and Sortino (risk-free 6.5%), maximum drawdown, Calmar, hit rate, turnover, and calendar-year returns vs the Nifty 50 to show behaviour across market regimes (e.g. 2020 crash, 2021 rally).

## Run

```bash
pip install -r requirements.txt
# download ind_nifty500list.csv from niftyindices.com and save as data/nifty500.csv
python run.py --universe data/nifty500.csv --start 2014-01-01
```

Outputs in `results/`: `summary.csv`, `monthly_returns.csv`, `yearly_returns.csv`, `walk_forward.csv`, `equity_curve.png`.

## Results

_Run the backtest and paste the summary table and equity curve here._

## Limitations

- Yahoo Finance data can have gaps and adjustment errors for some NSE stocks.
- Weight drift between rebalances is ignored (standard simplification).
- No position or liquidity limits; real capacity is lower for small caps.

## Project structure

```
src/data.py       price download, caching, universe and point-in-time members
src/backtest.py   signal, portfolio construction, costs, walk-forward
src/metrics.py    CAGR, Sharpe, Sortino, drawdown, Calmar
run.py            end-to-end run, tables and charts
```
