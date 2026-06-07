# BTC Donchian Trend Replication

This is a clean, command-line replication of the Bitcoin trend-following section of
`Catching Crypto Trends`, using local daily BTC OHLCV data.

The project intentionally separates the paper-style baseline from the messy notebook
extension ideas. The baseline is resume-usable; the ladder/partial-exit idea should
stay labeled as an extension if added later.

## What The Baseline Implements

- Daily BTC OHLCV input.
- Donchian channels from closing prices.
- Lookbacks: `5, 10, 20, 30, 60, 90, 150, 250, 360`.
- Long-only breakout entry when the close reaches the upper Donchian channel.
- Exit when the close is at or below the active trailing stop.
- Trailing stop initialized at `DonchianMid` and updated upward only.
- 90-day annualized volatility targeting at 25%.
- Maximum allocation capped at 200%.
- Combo model equal-weights the nine lookback-specific submodels.
- Transaction-cost scenarios: `0`, `10`, `25`, and `50` bps.
- A documented 20% threshold approximation for volatility-driven resizing.

## Timing Assumptions

Signals are computed after the close on day `t`. The resulting target exposure is used
for the close-to-close return on day `t+1`.

Transaction costs are charged on the absolute change in target notional weight and are
aligned with the next daily return. The baseline uses no intraday stop/target path
assumption.

## Data Used For This Run

The run used:

`C:\Users\techn\Downloads\Bitcoin_02_03_2015-29_04_2015_historical_data_coinmarketcap.csv`

That file contains 3,670 rows after capping the sample at `2025-03-19`, spanning
`2015-03-03` to `2025-03-19`. This is close to, but not identical to, the paper's
reported `2015-01-01` to `2025-03-19` period.

The two local files named `Bitcoin_10_04_2015-09_04_2025...` appear to contain only
400 rows each, so they are not the best default for this replication.

## Run

From this folder:

```powershell
python .\crypto_trend_replication.py `
  --input "C:\Users\techn\Downloads\Bitcoin_02_03_2015-29_04_2015_historical_data_coinmarketcap.csv" `
  --output-dir ".\results" `
  --end-date 2025-03-19
```

The script also accepts multiple input CSV paths after `--input`; duplicate dates are
deduplicated after sorting.

## Outputs

- `results/btc_trend_summary.csv`
- `results/btc_trend_trades.csv`
- `results/btc_trend_equity_curves.csv`
- `results/btc_trend_summary.json`
- `results/btc_trend_equity_curves.png`
- `results/btc_trend_drawdown.png`
- `results/btc_trend_cost_sensitivity.png`

An additional helper file, `results/btc_trend_cost_sensitivity.csv`, is written for
chart auditability.

## Headline Results

Gross, 0 bps Combo result from the local run:

- CAGR: `30.24%`
- Annualized volatility: `16.54%`
- Sharpe: `1.68`
- Max drawdown: `-18.43%`

The paper reports Combo results of roughly `30%` CAGR, `17%` volatility, `1.58`
Sharpe, and `19%` max drawdown. The match is directionally strong, but it should not
be presented as exact because the local data starts later than the paper sample and
may differ in cleaning/vendor details.

At `50` bps, the Combo CAGR falls to `25.77%`. With the 20% volatility-resizing
threshold approximation, the `50` bps Combo CAGR improves to `27.05%`.

## Interview Caveats

- This is a paper replication, not proof of live tradability.
- The baseline uses close-only execution and avoids intraday same-bar ambiguity.
- The notebook extension has visible API credentials in source according to the audit;
  rotate/revoke those credentials before any public upload.
- The ladder-exit notebook logic was not promoted into the baseline because it uses
  extra assumptions and in-sample optimization that need walk-forward validation.
- Alpha is a simple annualized daily intercept versus buy-and-hold BTC with zero
  risk-free rate.

## Resume-Ready Framing

This project is much closer to resume-ready than the original notebook because it is
reproducible, parameterized, and includes cost sensitivity. Before public GitHub upload,
remove or quarantine the old notebook, confirm no credentials are committed, and add a
short methodology note explaining the date-range difference versus the paper.
