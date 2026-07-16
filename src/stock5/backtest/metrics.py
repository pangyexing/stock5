"""Performance metrics for backtest results."""

from __future__ import annotations

import numpy as np
import polars as pl

TRADING_DAYS = 244  # A-share average trading days per year


def _ann_return(nav: np.ndarray) -> float:
    n = len(nav)
    if n < 2 or nav[0] <= 0:
        return 0.0
    return float((nav[-1] / nav[0]) ** (TRADING_DAYS / (n - 1)) - 1)


def _drawdown(nav: np.ndarray) -> tuple[np.ndarray, float, int]:
    peak = np.maximum.accumulate(nav)
    dd = nav / peak - 1.0
    max_dd = float(dd.min()) if len(dd) else 0.0
    # longest stretch below previous peak
    below = dd < 0
    longest = cur = 0
    for b in below:
        cur = cur + 1 if b else 0
        longest = max(longest, cur)
    return dd, max_dd, longest


def series_metrics(nav: np.ndarray) -> dict:
    rets = np.diff(nav) / nav[:-1]
    ann_ret = _ann_return(nav)
    vol = float(np.std(rets, ddof=1) * np.sqrt(TRADING_DAYS)) if len(rets) > 2 else 0.0
    downside = rets[rets < 0]
    dvol = float(np.std(downside, ddof=1) * np.sqrt(TRADING_DAYS)) if len(downside) > 2 else 0.0
    _, max_dd, dd_days = _drawdown(nav)
    return {
        "ann_return": ann_ret,
        "ann_vol": vol,
        "sharpe": ann_ret / vol if vol > 0 else 0.0,
        "sortino": ann_ret / dvol if dvol > 0 else 0.0,
        "max_drawdown": max_dd,
        "max_dd_days": dd_days,
        "calmar": ann_ret / abs(max_dd) if max_dd < 0 else 0.0,
        "total_return": float(nav[-1] / nav[0] - 1),
    }


def compute_metrics(nav_df: pl.DataFrame, trades_df: pl.DataFrame, benchmark: str) -> dict:
    nav = nav_df["nav"].to_numpy()
    m = series_metrics(nav)

    if benchmark in nav_df.columns:
        bench = nav_df[benchmark].to_numpy().astype(float)
        valid = ~np.isnan(bench)
        if valid.sum() > 2:
            bm = series_metrics(bench[valid])
            m["benchmark"] = benchmark
            m["bench_ann_return"] = bm["ann_return"]
            m["bench_max_drawdown"] = bm["max_drawdown"]
            m["excess_ann_return"] = m["ann_return"] - bm["ann_return"]

    # monthly win rate
    monthly = (
        nav_df.select("trade_date", "nav")
        .group_by_dynamic("trade_date", every="1mo")
        .agg(pl.col("nav").last())
        .with_columns(ret=pl.col("nav").pct_change())
        .drop_nulls("ret")
    )
    if len(monthly):
        m["monthly_win_rate"] = float((monthly["ret"] > 0).mean())

    years = max(len(nav) / TRADING_DAYS, 1e-9)
    if len(trades_df):
        buys = trades_df.filter(pl.col("side") == "buy")["notional"].sum()
        m["annual_turnover"] = float(buys / nav.mean() / years)
        m["total_fees"] = float(trades_df["fees"].sum())
        m["n_trades"] = len(trades_df)
        sells = trades_df.filter(pl.col("side") == "sell")
        if len(sells):
            m["trade_win_rate"] = float((sells["realized_pnl"] > 0).mean())
    m["avg_exposure"] = float((nav_df["market_value"] / nav_df["nav"]).mean())
    return m
