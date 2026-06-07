#!/usr/bin/env python
"""
Clean BTC Donchian trend-following replication inspired by Catching Crypto Trends.

The baseline is intentionally close-only and long-only:
- Donchian channels are computed from closing prices.
- Signals observed at close t affect exposure for close-to-close return t+1.
- Daily weights are volatility targeted using information known at close t.
- Transaction costs are charged on the absolute change in target notional.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_LOOKBACKS = [5, 10, 20, 30, 60, 90, 150, 250, 360]
PAPER_END_DATE = "2025-03-19"

PAPER_TABLE_1_REFERENCE = {
    "5d": {"cagr": 0.36, "volatility": 0.19, "sharpe": 1.66, "max_drawdown": -0.25, "alpha": 0.19, "beta": 0.16},
    "10d": {"cagr": 0.32, "volatility": 0.18, "sharpe": 1.55, "max_drawdown": -0.27, "alpha": 0.18, "beta": 0.15},
    "20d": {"cagr": 0.34, "volatility": 0.18, "sharpe": 1.60, "max_drawdown": -0.26, "alpha": 0.19, "beta": 0.16},
    "30d": {"cagr": 0.34, "volatility": 0.19, "sharpe": 1.61, "max_drawdown": -0.24, "alpha": 0.19, "beta": 0.16},
    "60d": {"cagr": 0.28, "volatility": 0.19, "sharpe": 1.30, "max_drawdown": -0.19, "alpha": 0.13, "beta": 0.17},
    "90d": {"cagr": 0.27, "volatility": 0.20, "sharpe": 1.20, "max_drawdown": -0.24, "alpha": 0.11, "beta": 0.18},
    "150d": {"cagr": 0.21, "volatility": 0.20, "sharpe": 0.99, "max_drawdown": -0.29, "alpha": 0.07, "beta": 0.19},
    "250d": {"cagr": 0.25, "volatility": 0.20, "sharpe": 1.13, "max_drawdown": -0.33, "alpha": 0.09, "beta": 0.20},
    "360d": {"cagr": 0.29, "volatility": 0.20, "sharpe": 1.28, "max_drawdown": -0.34, "alpha": 0.12, "beta": 0.18},
    "Combo": {"cagr": 0.30, "volatility": 0.17, "sharpe": 1.58, "max_drawdown": -0.19, "alpha": 0.14, "beta": 0.17},
}

PAPER_TABLE_2_REFERENCE = {
    "5d": {"trades": 292, "win_rate": 0.41, "avg_unit_return": 0.028, "gain_loss_ratio": 3.7},
    "10d": {"trades": 156, "win_rate": 0.40, "avg_unit_return": 0.047, "gain_loss_ratio": 4.5},
    "20d": {"trades": 78, "win_rate": 0.47, "avg_unit_return": 0.10, "gain_loss_ratio": 5.2},
    "30d": {"trades": 49, "win_rate": 0.49, "avg_unit_return": 0.17, "gain_loss_ratio": 6.7},
    "60d": {"trades": 28, "win_rate": 0.46, "avg_unit_return": 0.27, "gain_loss_ratio": 9.2},
    "90d": {"trades": 20, "win_rate": 0.60, "avg_unit_return": 0.35, "gain_loss_ratio": 6.5},
    "150d": {"trades": 15, "win_rate": 0.60, "avg_unit_return": 0.47, "gain_loss_ratio": 4.1},
    "250d": {"trades": 9, "win_rate": 0.78, "avg_unit_return": 1.26, "gain_loss_ratio": 4.7},
    "360d": {"trades": 5, "win_rate": 0.80, "avg_unit_return": 4.77, "gain_loss_ratio": 12.8},
}


@dataclass
class StrategyRun:
    ohlcv: pd.DataFrame
    signals: pd.DataFrame
    raw_weights: pd.DataFrame
    threshold_weights: pd.DataFrame
    gross_returns: pd.DataFrame
    threshold_gross_returns: pd.DataFrame
    trades: pd.DataFrame
    summary: pd.DataFrame
    equity_curves: pd.DataFrame
    cost_sensitivity: pd.DataFrame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replicate the BTC section of Catching Crypto Trends.")
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="One or more BTC OHLCV CSV files. CoinMarketCap semicolon CSVs and standard comma CSVs are supported.",
    )
    parser.add_argument("--output-dir", default="results", help="Directory for CSV, JSON, and PNG outputs.")
    parser.add_argument("--start-date", default=None, help="Optional inclusive start date, for example 2015-01-01.")
    parser.add_argument("--end-date", default=None, help="Optional inclusive end date, for example 2025-03-19.")
    parser.add_argument("--lookbacks", nargs="+", type=int, default=DEFAULT_LOOKBACKS)
    parser.add_argument("--target-vol", type=float, default=0.25)
    parser.add_argument("--vol-window", type=int, default=90)
    parser.add_argument("--max-leverage", type=float, default=2.0)
    parser.add_argument("--annualization", type=int, default=365, help="Crypto trades every day; default uses 365.")
    parser.add_argument("--cost-bps", nargs="+", type=float, default=[0.0, 10.0, 25.0, 50.0])
    parser.add_argument("--rebalance-threshold", type=float, default=0.20)
    return parser.parse_args()


def clean_column_name(name: str) -> str:
    return (
        str(name)
        .strip()
        .lower()
        .replace(" ", "")
        .replace("_", "")
        .replace(".", "")
        .replace("-", "")
    )


def find_column(columns: Iterable[str], candidates: Iterable[str]) -> str | None:
    cleaned = {clean_column_name(col): col for col in columns}
    for candidate in candidates:
        key = clean_column_name(candidate)
        if key in cleaned:
            return cleaned[key]
    return None


def read_one_ohlcv(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, sep=None, engine="python")
    date_col = find_column(raw.columns, ["timeClose", "timestamp", "date", "timeOpen", "Unnamed: 0"])
    open_col = find_column(raw.columns, ["open", "1. open"])
    high_col = find_column(raw.columns, ["high", "2. high"])
    low_col = find_column(raw.columns, ["low", "3. low"])
    close_col = find_column(raw.columns, ["close", "4. close"])
    volume_col = find_column(raw.columns, ["volume", "5. volume"])

    required = {"date": date_col, "open": open_col, "high": high_col, "low": low_col, "close": close_col}
    missing = [name for name, col in required.items() if col is None]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")

    out = pd.DataFrame()
    out["date"] = pd.to_datetime(raw[date_col], errors="coerce", utc=True).dt.tz_convert(None).dt.normalize()
    for name, col in [("open", open_col), ("high", high_col), ("low", low_col), ("close", close_col)]:
        out[name] = pd.to_numeric(raw[col].astype(str).str.replace(",", "", regex=False), errors="coerce")
    if volume_col is not None:
        out["volume"] = pd.to_numeric(raw[volume_col].astype(str).str.replace(",", "", regex=False), errors="coerce")
    else:
        out["volume"] = np.nan

    out = out.dropna(subset=["date", "close"]).sort_values("date")
    return out


def load_ohlcv(paths: list[str], start_date: str | None, end_date: str | None) -> pd.DataFrame:
    frames = [read_one_ohlcv(Path(path)) for path in paths]
    data = pd.concat(frames, ignore_index=True)
    data = data.sort_values("date").drop_duplicates("date", keep="last")
    if start_date:
        data = data[data["date"] >= pd.Timestamp(start_date)]
    if end_date:
        data = data[data["date"] <= pd.Timestamp(end_date)]
    data = data.set_index("date").sort_index()
    if len(data) < 400:
        raise ValueError("Need at least 400 daily rows for the 360-day model plus 90-day volatility targeting.")
    return data


def compute_donchian_signal(close: pd.Series, lookback: int) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    up = close.rolling(lookback, min_periods=lookback).max()
    down = close.rolling(lookback, min_periods=lookback).min()
    mid = 0.5 * (up + down)

    signal = pd.Series(0, index=close.index, dtype=float)
    trailing_stop = pd.Series(np.nan, index=close.index, dtype=float)
    trades: list[dict] = []

    in_position = False
    current_stop = np.nan
    entry_date = None
    entry_price = np.nan
    entry_stop = np.nan

    for date in close.index:
        price = float(close.loc[date])
        upper = up.loc[date]
        midpoint = mid.loc[date]

        if pd.isna(upper) or pd.isna(midpoint):
            signal.loc[date] = 1.0 if in_position else 0.0
            if in_position:
                trailing_stop.loc[date] = current_stop
            continue

        if not in_position:
            if price >= float(upper):
                in_position = True
                current_stop = float(midpoint)
                entry_date = date
                entry_price = price
                entry_stop = current_stop
                signal.loc[date] = 1.0
                trailing_stop.loc[date] = current_stop
            else:
                signal.loc[date] = 0.0
            continue

        current_stop = max(float(current_stop), float(midpoint))
        trailing_stop.loc[date] = current_stop
        if price <= current_stop:
            trades.append(
                {
                    "model": f"{lookback}d",
                    "lookback": lookback,
                    "entry_signal_date": entry_date,
                    "exit_signal_date": date,
                    "entry_price": entry_price,
                    "exit_price": price,
                    "entry_stop": entry_stop,
                    "exit_stop": current_stop,
                    "holding_days": int((date - entry_date).days) if entry_date is not None else np.nan,
                    "unit_return": price / entry_price - 1.0 if entry_price else np.nan,
                    "status": "closed",
                }
            )
            in_position = False
            current_stop = np.nan
            entry_date = None
            entry_price = np.nan
            entry_stop = np.nan
            signal.loc[date] = 0.0
        else:
            signal.loc[date] = 1.0

    if in_position and entry_date is not None:
        final_date = close.index[-1]
        final_price = float(close.iloc[-1])
        trades.append(
            {
                "model": f"{lookback}d",
                "lookback": lookback,
                "entry_signal_date": entry_date,
                "exit_signal_date": final_date,
                "entry_price": entry_price,
                "exit_price": final_price,
                "entry_stop": entry_stop,
                "exit_stop": current_stop,
                "holding_days": int((final_date - entry_date).days),
                "unit_return": final_price / entry_price - 1.0 if entry_price else np.nan,
                "status": "open_marked_to_market",
            }
        )

    return signal, trailing_stop, pd.DataFrame(trades)


def compute_all_signals(close: pd.Series, lookbacks: list[int]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    signals = {}
    stops = {}
    trade_frames = []
    for lookback in lookbacks:
        signal, stop, trades = compute_donchian_signal(close, lookback)
        model = f"{lookback}d"
        signals[model] = signal
        stops[model] = stop
        trade_frames.append(trades)

    signals_df = pd.DataFrame(signals, index=close.index)
    signals_df["Combo"] = (signals_df.mean(axis=1) > 0).astype(float)
    stops_df = pd.DataFrame(stops, index=close.index)
    trades_df = pd.concat(trade_frames, ignore_index=True) if trade_frames else pd.DataFrame()

    combo_trades = compute_combo_active_periods(close, signals_df["Combo"])
    if not combo_trades.empty:
        trades_df = pd.concat([trades_df, combo_trades], ignore_index=True)
    return signals_df, stops_df, trades_df


def compute_combo_active_periods(close: pd.Series, active_signal: pd.Series) -> pd.DataFrame:
    trades = []
    in_position = False
    entry_date = None
    entry_price = np.nan

    for date, active in active_signal.items():
        is_active = bool(active > 0)
        if is_active and not in_position:
            in_position = True
            entry_date = date
            entry_price = float(close.loc[date])
        elif not is_active and in_position:
            exit_price = float(close.loc[date])
            trades.append(
                {
                    "model": "Combo",
                    "lookback": np.nan,
                    "entry_signal_date": entry_date,
                    "exit_signal_date": date,
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "entry_stop": np.nan,
                    "exit_stop": np.nan,
                    "holding_days": int((date - entry_date).days),
                    "unit_return": exit_price / entry_price - 1.0 if entry_price else np.nan,
                    "status": "closed",
                }
            )
            in_position = False
            entry_date = None
            entry_price = np.nan

    if in_position and entry_date is not None:
        final_date = close.index[-1]
        final_price = float(close.iloc[-1])
        trades.append(
            {
                "model": "Combo",
                "lookback": np.nan,
                "entry_signal_date": entry_date,
                "exit_signal_date": final_date,
                "entry_price": entry_price,
                "exit_price": final_price,
                "entry_stop": np.nan,
                "exit_stop": np.nan,
                "holding_days": int((final_date - entry_date).days),
                "unit_return": final_price / entry_price - 1.0 if entry_price else np.nan,
                "status": "open_marked_to_market",
            }
        )

    return pd.DataFrame(trades)


def apply_rebalance_threshold(target_weight: pd.Series, signal: pd.Series, threshold: float) -> pd.Series:
    applied = pd.Series(0.0, index=target_weight.index)
    previous_weight = 0.0
    previous_signal = 0.0

    for idx, date in enumerate(target_weight.index):
        target = float(target_weight.loc[date]) if np.isfinite(target_weight.loc[date]) else 0.0
        current_signal = float(signal.loc[date])

        if idx == 0 or current_signal != previous_signal:
            new_weight = target
        elif current_signal == 0.0:
            new_weight = 0.0
        else:
            denominator = max(abs(previous_weight), 1e-12)
            relative_gap = abs(target - previous_weight) / denominator
            new_weight = target if relative_gap > threshold else previous_weight

        applied.loc[date] = new_weight
        previous_weight = new_weight
        previous_signal = current_signal

    return applied


def compute_weights(
    signals: pd.DataFrame,
    btc_returns: pd.Series,
    lookback_models: list[str],
    target_vol: float,
    vol_window: int,
    max_leverage: float,
    annualization: int,
    rebalance_threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    sigma = btc_returns.rolling(vol_window, min_periods=vol_window).std() * math.sqrt(annualization)
    vol_scalar = (target_vol / sigma).clip(upper=max_leverage)
    vol_scalar = vol_scalar.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    model_signals = signals[lookback_models]
    raw_model_weights = model_signals.multiply(vol_scalar, axis=0)
    raw_weights = raw_model_weights.copy()
    raw_weights["Combo"] = raw_model_weights.mean(axis=1)

    threshold_model_weights = pd.DataFrame(index=signals.index)
    for model in lookback_models:
        threshold_model_weights[model] = apply_rebalance_threshold(
            raw_model_weights[model],
            model_signals[model],
            rebalance_threshold,
        )
    threshold_weights = threshold_model_weights.copy()
    threshold_weights["Combo"] = threshold_model_weights.mean(axis=1)
    return raw_weights, threshold_weights


def returns_from_weights(weights: pd.DataFrame, btc_returns: pd.Series, cost_bps: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    gross = weights.shift(1).multiply(btc_returns.fillna(0.0), axis=0).fillna(0.0)
    turnover = weights.diff().abs()
    turnover.iloc[0] = weights.iloc[0].abs()
    cost = (cost_bps / 10000.0) * turnover.shift(1).fillna(0.0)
    net = gross - cost
    return net, turnover


def max_drawdown(equity: pd.Series) -> float:
    drawdown = equity / equity.cummax() - 1.0
    return float(drawdown.min())


def compute_performance_metrics(strategy_returns: pd.Series, benchmark_returns: pd.Series, annualization: int) -> dict:
    returns = strategy_returns.fillna(0.0)
    benchmark = benchmark_returns.reindex(returns.index).fillna(0.0)
    equity = (1.0 + returns).cumprod()
    n_days = max(len(returns), 1)
    total_return = float(equity.iloc[-1] - 1.0)
    cagr = float(equity.iloc[-1] ** (annualization / n_days) - 1.0) if equity.iloc[-1] > 0 else -1.0
    ann_vol = float(returns.std(ddof=1) * math.sqrt(annualization))
    sharpe = float((returns.mean() / returns.std(ddof=1)) * math.sqrt(annualization)) if returns.std(ddof=1) > 0 else np.nan
    downside = returns[returns < 0]
    sortino = float((returns.mean() / downside.std(ddof=1)) * math.sqrt(annualization)) if len(downside) > 1 and downside.std(ddof=1) > 0 else np.nan
    mdd = max_drawdown(equity)
    mar = float(cagr / abs(mdd)) if mdd < 0 else np.nan

    aligned = pd.concat([returns, benchmark], axis=1).dropna()
    aligned.columns = ["strategy", "benchmark"]
    if aligned["benchmark"].var(ddof=1) > 0:
        beta = float(aligned["strategy"].cov(aligned["benchmark"]) / aligned["benchmark"].var(ddof=1))
        alpha_daily = float((aligned["strategy"] - beta * aligned["benchmark"]).mean())
        alpha = alpha_daily * annualization
    else:
        beta = np.nan
        alpha = np.nan

    return {
        "total_return": total_return,
        "cagr": cagr,
        "annualized_volatility": ann_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": mdd,
        "mar": mar,
        "alpha_vs_btc": alpha,
        "beta_vs_btc": beta,
    }


def compound_return(returns: pd.Series) -> float:
    if returns.empty:
        return np.nan
    return float((1.0 + returns.fillna(0.0)).prod() - 1.0)


def add_portfolio_trade_returns(trades: pd.DataFrame, returns_by_model: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return trades
    enriched = trades.copy()
    portfolio_returns = []
    for _, row in enriched.iterrows():
        model = row["model"]
        entry_date = pd.Timestamp(row["entry_signal_date"])
        exit_date = pd.Timestamp(row["exit_signal_date"])
        if model not in returns_by_model.columns:
            portfolio_returns.append(np.nan)
            continue
        period_returns = returns_by_model.loc[(returns_by_model.index > entry_date) & (returns_by_model.index <= exit_date), model]
        portfolio_returns.append(compound_return(period_returns))
    enriched["portfolio_trade_return_gross"] = portfolio_returns
    return enriched


def trade_stats(trades: pd.DataFrame) -> dict[str, dict]:
    stats = {}
    if trades.empty:
        return stats
    for model, group in trades.groupby("model"):
        unit = group["unit_return"].dropna()
        portfolio = group["portfolio_trade_return_gross"].dropna() if "portfolio_trade_return_gross" in group else pd.Series(dtype=float)
        wins = unit[unit > 0]
        losses = unit[unit < 0]
        gain_loss_ratio = float(wins.mean() / abs(losses.mean())) if len(wins) and len(losses) else np.nan
        stats[model] = {
            "number_of_trades": int(len(group)),
            "closed_trades": int((group["status"] == "closed").sum()),
            "open_marked_trades": int((group["status"] != "closed").sum()),
            "win_rate": float((unit > 0).mean()) if len(unit) else np.nan,
            "average_trade_return": float(unit.mean()) if len(unit) else np.nan,
            "average_portfolio_trade_return": float(portfolio.mean()) if len(portfolio) else np.nan,
            "gain_loss_ratio": gain_loss_ratio,
        }
    return stats


def build_summary(
    cost_scenarios: list[dict],
    returns_by_scenario: dict[str, pd.DataFrame],
    turnover_by_scenario: dict[str, pd.DataFrame],
    trades: pd.DataFrame,
    benchmark_returns: pd.Series,
    annualization: int,
) -> pd.DataFrame:
    stats_by_model = trade_stats(trades)
    rows = []
    for scenario in cost_scenarios:
        name = scenario["scenario"]
        returns = returns_by_scenario[name]
        turnover = turnover_by_scenario[name]
        for model in returns.columns:
            metrics = compute_performance_metrics(returns[model], benchmark_returns, annualization)
            row = {
                "scenario": name,
                "model": model,
                "cost_bps": scenario["cost_bps"],
                "rebalance_threshold": scenario["rebalance_threshold"],
                "annual_turnover": float(turnover[model].sum() / max(len(turnover), 1) * annualization),
                **metrics,
                **stats_by_model.get(model, {}),
            }
            paper_ref = PAPER_TABLE_1_REFERENCE.get(model, {})
            row["paper_cagr_reference"] = paper_ref.get("cagr", np.nan)
            row["paper_sharpe_reference"] = paper_ref.get("sharpe", np.nan)
            row["paper_mdd_reference"] = paper_ref.get("max_drawdown", np.nan)
            rows.append(row)
    return pd.DataFrame(rows)


def make_equity_curves(returns: pd.DataFrame, benchmark_returns: pd.Series) -> pd.DataFrame:
    curves = (1.0 + returns.fillna(0.0)).cumprod()
    curves.insert(0, "BuyHold_BTC", (1.0 + benchmark_returns.reindex(curves.index).fillna(0.0)).cumprod())
    return curves


def save_charts(equity_curves: pd.DataFrame, summary: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(12, 7))
    for col in equity_curves.columns:
        if col == "Combo":
            plt.plot(equity_curves.index, equity_curves[col], linewidth=2.8, label=col)
        elif col == "BuyHold_BTC":
            plt.plot(equity_curves.index, equity_curves[col], linewidth=2.2, color="black", label=col)
        else:
            plt.plot(equity_curves.index, equity_curves[col], linewidth=1.0, alpha=0.65, label=col)
    plt.yscale("log")
    plt.title("BTC Donchian Trend Models - Equity Curves")
    plt.ylabel("Growth of $1, log scale")
    plt.xlabel("Date")
    plt.legend(ncol=3, fontsize=8)
    plt.tight_layout()
    plt.savefig(output_dir / "btc_trend_equity_curves.png", dpi=160)
    plt.close()

    drawdowns = equity_curves / equity_curves.cummax() - 1.0
    plt.figure(figsize=(12, 6))
    drawdown_cols = [col for col in ["BuyHold_BTC", "5d", "60d", "360d", "Combo"] if col in drawdowns.columns]
    for col in drawdown_cols:
        plt.plot(drawdowns.index, drawdowns[col], linewidth=2.0 if col in ["Combo", "BuyHold_BTC"] else 1.2, label=col)
    plt.title("BTC Donchian Trend Models - Drawdowns")
    plt.ylabel("Drawdown")
    plt.xlabel("Date")
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
    plt.legend(ncol=3)
    plt.tight_layout()
    plt.savefig(output_dir / "btc_trend_drawdown.png", dpi=160)
    plt.close()

    cost = summary[summary["scenario"].isin(["cost_0bps", "cost_10bps", "cost_25bps", "cost_50bps", "cost_50bps_threshold20"])]
    pivot = cost.pivot(index="model", columns="scenario", values="cagr")
    order = [f"{n}d" for n in DEFAULT_LOOKBACKS if f"{n}d" in pivot.index] + (["Combo"] if "Combo" in pivot.index else [])
    pivot = pivot.reindex(order)
    desired_cols = ["cost_0bps", "cost_10bps", "cost_25bps", "cost_50bps", "cost_50bps_threshold20"]
    pivot = pivot[[col for col in desired_cols if col in pivot.columns]]

    plt.figure(figsize=(12, 7))
    x = np.arange(len(pivot.index))
    width = 0.15
    colors = ["#2f7ed8", "#0f9d58", "#f4b400", "#db4437", "#7a5195"]
    for i, col in enumerate(pivot.columns):
        plt.bar(x + (i - (len(pivot.columns) - 1) / 2) * width, pivot[col], width=width, label=col, color=colors[i % len(colors)])
    plt.axhline(0, color="black", linewidth=0.8)
    plt.xticks(x, pivot.index)
    plt.ylabel("CAGR")
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
    plt.title("BTC Donchian Trend Models - Cost Sensitivity")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(output_dir / "btc_trend_cost_sensitivity.png", dpi=160)
    plt.close()


def run_backtest(args: argparse.Namespace) -> StrategyRun:
    output_dir = Path(args.output_dir)
    ohlcv = load_ohlcv(args.input, args.start_date, args.end_date)
    close = ohlcv["close"]
    btc_returns = close.pct_change().fillna(0.0)

    lookback_models = [f"{n}d" for n in args.lookbacks]
    signals, _stops, trades = compute_all_signals(close, args.lookbacks)
    raw_weights, threshold_weights = compute_weights(
        signals,
        btc_returns,
        lookback_models,
        args.target_vol,
        args.vol_window,
        args.max_leverage,
        args.annualization,
        args.rebalance_threshold,
    )

    gross_returns, gross_turnover = returns_from_weights(raw_weights, btc_returns, 0.0)
    threshold_gross_returns, threshold_gross_turnover = returns_from_weights(threshold_weights, btc_returns, 0.0)
    trades = add_portfolio_trade_returns(trades, gross_returns)

    cost_scenarios = []
    returns_by_scenario = {}
    turnover_by_scenario = {}
    for cost_bps in args.cost_bps:
        scenario_name = f"cost_{int(cost_bps)}bps" if float(cost_bps).is_integer() else f"cost_{cost_bps:g}bps"
        net_returns, turnover = returns_from_weights(raw_weights, btc_returns, cost_bps)
        cost_scenarios.append({"scenario": scenario_name, "cost_bps": cost_bps, "rebalance_threshold": 0.0})
        returns_by_scenario[scenario_name] = net_returns
        turnover_by_scenario[scenario_name] = turnover

    threshold_cost = 50.0
    threshold_name = "cost_50bps_threshold20"
    threshold_net_returns, threshold_turnover = returns_from_weights(threshold_weights, btc_returns, threshold_cost)
    cost_scenarios.append({"scenario": threshold_name, "cost_bps": threshold_cost, "rebalance_threshold": args.rebalance_threshold})
    returns_by_scenario[threshold_name] = threshold_net_returns
    turnover_by_scenario[threshold_name] = threshold_turnover

    summary = build_summary(
        cost_scenarios,
        returns_by_scenario,
        turnover_by_scenario,
        trades,
        btc_returns,
        args.annualization,
    )
    equity_curves = make_equity_curves(gross_returns, btc_returns)
    cost_sensitivity = summary[
        [
            "scenario",
            "model",
            "cost_bps",
            "rebalance_threshold",
            "cagr",
            "sharpe",
            "max_drawdown",
            "annual_turnover",
        ]
    ].copy()

    return StrategyRun(
        ohlcv=ohlcv,
        signals=signals,
        raw_weights=raw_weights,
        threshold_weights=threshold_weights,
        gross_returns=gross_returns,
        threshold_gross_returns=threshold_gross_returns,
        trades=trades,
        summary=summary,
        equity_curves=equity_curves,
        cost_sensitivity=cost_sensitivity,
    )


def write_outputs(run: StrategyRun, args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / "btc_trend_summary.csv"
    trades_path = output_dir / "btc_trend_trades.csv"
    equity_path = output_dir / "btc_trend_equity_curves.csv"
    cost_path = output_dir / "btc_trend_cost_sensitivity.csv"
    json_path = output_dir / "btc_trend_summary.json"

    run.summary.to_csv(summary_path, index=False)
    run.trades.to_csv(trades_path, index=False)
    run.equity_curves.to_csv(equity_path, index_label="date")
    run.cost_sensitivity.to_csv(cost_path, index=False)
    save_charts(run.equity_curves, run.summary, output_dir)

    baseline = run.summary[run.summary["scenario"] == "cost_0bps"].set_index("model")
    combo = baseline.loc["Combo"].to_dict() if "Combo" in baseline.index else {}
    metadata = {
        "input_files": args.input,
        "output_dir": str(output_dir),
        "data_start": str(run.ohlcv.index.min().date()),
        "data_end": str(run.ohlcv.index.max().date()),
        "observations": int(len(run.ohlcv)),
        "lookbacks": args.lookbacks,
        "assumptions": {
            "price_source": "daily OHLCV CSV, parsed locally",
            "signal_timing": "signals computed with close t are recorded after that close and affect exposure for return t+1",
            "returns": "close-to-close BTC returns",
            "donchian_definition": "rolling max/min of closing prices including close t",
            "trailing_stop": "initialized to DonchianMid at entry; updated upward with max(previous stop, DonchianMid_t)",
            "volatility_targeting": f"{args.vol_window}-day rolling annualized volatility, target {args.target_vol:.0%}, cap {args.max_leverage:.0f}x",
            "annualization": args.annualization,
            "transaction_costs": "bps times absolute change in notional weight, charged before the next daily return",
            "threshold_rule": "20% threshold is applied only when the signal is unchanged and volatility targeting alone changes the target weight",
            "combo_trade_stats": "Combo trade count is based on active periods when at least one submodel is long; individual submodel trades are also reported separately",
        },
        "paper_reference": {
            "backtest_period": "2015-01-01 to 2025-03-19 per paper; local run may differ if input data starts later",
            "table_1": PAPER_TABLE_1_REFERENCE,
            "table_2": PAPER_TABLE_2_REFERENCE,
        },
        "baseline_combo_cost_0bps": combo,
        "caveats": [
            "The local CoinMarketCap file used for this run starts on 2015-03-03, not 2015-01-01.",
            "This is a close-only replication; no intraday stop/target assumptions are used in the baseline.",
            "Alpha is a simple annualized daily intercept versus buy-and-hold BTC with zero risk-free rate.",
            "The 20% rebalance threshold is a documented approximation of the paper's threshold description.",
        ],
        "outputs": {
            "summary_csv": str(summary_path),
            "trades_csv": str(trades_path),
            "equity_curves_csv": str(equity_path),
            "cost_sensitivity_csv": str(cost_path),
            "summary_json": str(json_path),
            "equity_chart_png": str(output_dir / "btc_trend_equity_curves.png"),
            "drawdown_chart_png": str(output_dir / "btc_trend_drawdown.png"),
            "cost_sensitivity_chart_png": str(output_dir / "btc_trend_cost_sensitivity.png"),
        },
    }
    json_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")


def main() -> None:
    args = parse_args()
    run = run_backtest(args)
    write_outputs(run, args)
    combo = run.summary[(run.summary["scenario"] == "cost_0bps") & (run.summary["model"] == "Combo")].iloc[0]
    print("BTC Donchian replication complete.")
    print(f"Data: {run.ohlcv.index.min().date()} to {run.ohlcv.index.max().date()} ({len(run.ohlcv)} rows)")
    print(
        "Combo 0 bps: "
        f"CAGR {combo['cagr']:.2%}, Sharpe {combo['sharpe']:.2f}, "
        f"MDD {combo['max_drawdown']:.2%}, trades {int(combo['number_of_trades'])}"
    )
    print(f"Outputs written to: {Path(args.output_dir).resolve()}")


if __name__ == "__main__":
    main()
