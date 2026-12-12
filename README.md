# BTC Donchian Trend Replication

A Python replication of the long-only Bitcoin trend-following strategy in [*Catching Crypto Trends: A Tactical Approach for Bitcoin and Altcoins*](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5209907) by Carlo Zarattini, Alberto Pagani, and Andrea Barbon.

The combined strategy achieved **30.24% CAGR before costs** and **25.77% CAGR under a 50 basis point transaction-cost assumption**. The gross results were close to the paper’s, although this replication uses a sample that starts two months later.

![Bitcoin trend-following equity curves](results/btc_trend_equity_curves.png)

## Results

The **Combo** strategy gives equal weight to nine models with different Donchian lookbacks. Both columns below exclude transaction costs.

| Metric | This replication | Paper, Table 1 |
| --- | ---: | ---: |
| CAGR | 30.24% | 30% |
| Annualized volatility | 16.54% | 17% |
| Sharpe ratio | 1.68 | 1.58 |
| Maximum drawdown, magnitude | 18.43% | 19% |

At 50 bps, Combo CAGR fell to **25.77%**. In a separate sensitivity run at the same cost, using an approximate 20% threshold for volatility-driven resizing brought CAGR to **27.05%**. Both variants were evaluated over the same historical sample.

![Transaction-cost sensitivity](results/btc_trend_cost_sensitivity.png)

## Strategy

- Build Donchian channels from daily Bitcoin closing prices using lookbacks of `5`, `10`, `20`, `30`, `60`, `90`, `150`, `250`, and `360` days.
- Enter a long position when the close reaches the upper channel. Initialize the trailing stop at the channel midpoint and allow it to move only upward while the position is open. Exit when the close reaches or falls below the stop.
- Size positions to target 25% annualized volatility using a 90-day volatility estimate, with a maximum allocation of 200%.
- Give the nine models equal weight in the Combo strategy. Compare results at `0`, `10`, `25`, and `50` bps of transaction costs.

Signals are calculated at the close on day `t`. The resulting target exposure is applied to the following close-to-close return. Transaction costs are charged on the absolute change in target notional weight and aligned with that next return.

## Data and reproduction

The reported run used a CoinMarketCap export of daily Bitcoin OHLCV data. After applying the end-date cutoff, the dataset contained **3,670 rows** from **March 3, 2015 to March 19, 2025**. The paper’s sample runs from **January 1, 2015 to March 19, 2025**.

Place your daily Bitcoin OHLCV export in the repository root as `btc_daily.csv`, keeping the original CSV headers. From the repository root, run:

```bash
python crypto_trend_replication.py --input btc_daily.csv --output-dir results --end-date 2025-03-19
```

Use a different path after `--input` if your CSV is stored elsewhere. To combine multiple exports, pass their paths after `--input`; the script sorts observations by date and deduplicates dates. The results above correspond to the sample described here.

## Output files

| File | Contents |
| --- | --- |
| `results/btc_trend_summary.csv` and `.json` | Strategy performance metrics |
| `results/btc_trend_trades.csv` | Trade records |
| `results/btc_trend_equity_curves.csv` and `.png` | Equity curve data and chart |
| `results/btc_trend_drawdown.png` | Drawdown chart |
| `results/btc_trend_cost_sensitivity.csv` and `.png` | Transaction-cost sensitivity data and chart |

## Limitations

- The later sample start and possible differences in data preparation make this an approximate replication.
- The backtest uses daily closes and modeled transaction costs. It does not simulate intraday fills or establish live execution performance.
- The resizing threshold was tested on the same historical sample. Its effect on unseen data remains untested.
- Reported alpha is the annualized intercept from a daily regression against buy-and-hold BTC, using a zero risk-free rate.
