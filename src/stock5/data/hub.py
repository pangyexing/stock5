"""DataHub: aligned wide market-data matrices for backtesting and factor computation.

All matrices are numpy 2-D arrays shaped (n_dates, n_codes), aligned to
`dates` / `codes`. NaN = no data (not traded / not listed). The backtest engine
hands strategies a `view_until(t)` slice so no future rows are reachable.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import polars as pl
from loguru import logger

from stock5.config import BaseConfig, get_base_config
from stock5.data import calendar
from stock5.data.sync import scan_table
from stock5.data.universe import build_tradable_mask


def _pivot(df: pl.DataFrame, value: str, dates: list[dt.date], codes: list[str]) -> np.ndarray:
    """Long (ts_code, trade_date, value) -> (n_dates x n_codes) float matrix."""
    wide = (
        df.select("trade_date", "ts_code", value)
        .pivot(on="ts_code", index="trade_date", values=value)
        .sort("trade_date")
    )
    # align rows to the full calendar and columns to the code list
    grid = pl.DataFrame({"trade_date": dates}).join(wide, on="trade_date", how="left")
    missing = [c for c in codes if c not in grid.columns]
    if missing:
        grid = grid.with_columns([pl.lit(None, dtype=pl.Float64).alias(c) for c in missing])
    return grid.select(codes).to_numpy().astype(np.float64)


@dataclass
class MarketData:
    dates: list[dt.date]
    codes: list[str]
    names: dict[str, str]                 # ts_code -> display name
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    pre_close: np.ndarray
    amount: np.ndarray                    # unit: 1000 CNY
    up_limit: np.ndarray
    down_limit: np.ndarray
    close_hfq: np.ndarray                 # close * adj_factor (returns math)
    tradable: np.ndarray                  # universe mask (bool)
    dividends: dict[dt.date, list[tuple[str, float, float]]]  # ex_date -> [(code, stk_div, cash_div)]
    benchmarks: pl.DataFrame              # trade_date + one close column per benchmark code
    extras: dict[str, np.ndarray] = field(default_factory=dict)  # named auxiliary matrices

    date_pos: dict[dt.date, int] = field(default_factory=dict)
    code_pos: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.date_pos = {d: i for i, d in enumerate(self.dates)}
        self.code_pos = {c: i for i, c in enumerate(self.codes)}

    @cached_property
    def close_ffill(self) -> np.ndarray:
        """Forward-filled close for valuing suspended positions."""
        out = self.close.copy()
        for t in range(1, out.shape[0]):
            row = out[t]
            prev = out[t - 1]
            nan = np.isnan(row)
            row[nan] = prev[nan]
        return out

    def view_until(self, t: int) -> "MarketView":
        return MarketView(self, t)


class MarketView:
    """Zero-copy view of MarketData truncated at row index t (inclusive) —
    the mechanical no-lookahead guard handed to strategies."""

    def __init__(self, md: MarketData, t: int):
        self._md = md
        self.t = t
        self.date = md.dates[t]
        self.dates = md.dates[: t + 1]
        self.codes = md.codes
        self.code_pos = md.code_pos
        self.names = md.names

    def __getattr__(self, item: str):
        arr = getattr(self._md, item)
        if isinstance(arr, np.ndarray) and arr.ndim == 2:
            return arr[: self.t + 1]
        raise AttributeError(item)

    def extra(self, name: str) -> np.ndarray:
        return self._md.extras[name][: self.t + 1]


EXTRA_BUILDERS = {
    "hk_ratio": ("hk_hold", "ratio", None),
    "winner_rate": ("cyq_perf", "winner_rate", None),
    "circ_mv": ("daily_basic", "circ_mv", None),
    "turnover_rate_f": ("daily_basic", "turnover_rate_f", None),
}


def _load_extras(
    names: list[str], dates: list[dt.date], codes: list[str]
) -> dict[str, np.ndarray]:
    """Build named auxiliary matrices used by satellite strategies / regime."""
    out: dict[str, np.ndarray] = {}
    d0, d1 = dates[0], dates[-1]

    def pivot(df: pl.DataFrame, value: str, date_col: str = "trade_date") -> np.ndarray:
        return _pivot(df.rename({date_col: "trade_date"}) if date_col != "trade_date" else df,
                      value, dates, codes)

    for name in names:
        if name in EXTRA_BUILDERS:
            table, field, _ = EXTRA_BUILDERS[name]
            df = (
                scan_table(table)
                .filter(pl.col("trade_date").is_between(d0, d1))
                .select("trade_date", "ts_code", field)
                .collect()
            )
            out[name] = pivot(df, field)
        elif name in ("limit_status", "open_times", "limit_times", "first_time_min"):
            if "limit_status" in out:
                continue
            ll = (
                scan_table("limit_list_d")
                .filter(pl.col("trade_date").is_between(d0, d1))
                .with_columns(
                    status=pl.when(pl.col("limit") == "U").then(1.0)
                    .when(pl.col("limit") == "D").then(-1.0)
                    .otherwise(0.5),  # Z: touched limit but broke (炸板)
                    # first_time is unpadded HMMSS digits ("93054" = 09:30:54)
                    ft_min=(pl.col("first_time").cast(pl.Int32, strict=False) // 10000) * 60
                    + pl.col("first_time").cast(pl.Int32, strict=False) // 100 % 100,
                )
                .collect()
            )
            out["limit_status"] = pivot(ll, "status")
            out["open_times"] = pivot(ll, "open_times")
            out["limit_times"] = pivot(ll, "limit_times")
            out["first_time_min"] = pivot(ll, "ft_min")
        elif name == "fc_mid_event":
            fc = (
                scan_table("forecast")
                .filter(
                    pl.col("ann_date").is_not_null(),
                    pl.col("type").is_in(["预增", "略增", "扭亏"]),
                    pl.col("p_change_min") >= 30.0,
                )
                .group_by("ann_date", "ts_code")
                .agg(pl.col("p_change_min").max().alias("mag"))
                .collect()
            )
            out[name] = pivot(fc, "mag", date_col="ann_date")
        elif name == "express_yoy_event":
            ex = (
                scan_table("express")
                .filter(pl.col("ann_date").is_not_null(), pl.col("yoy_dedu_np") >= 30.0)
                .group_by("ann_date", "ts_code")
                .agg(pl.col("yoy_dedu_np").max().alias("mag"))
                .collect()
            )
            out[name] = pivot(ex, "mag", date_col="ann_date")
        else:
            raise KeyError(f"unknown extra: {name}")
    return out


def load_market_data(
    start: dt.date,
    end: dt.date,
    *,
    lookback_days: int = 130,
    cfg: BaseConfig | None = None,
    extras: list[str] | None = None,
) -> MarketData:
    """Load aligned matrices for [start - lookback, end]."""
    cfg = cfg or get_base_config()
    all_days = calendar.trading_days(end=end)
    ext_days = [d for d in all_days if d <= end]
    start_i = max(0, next(i for i, d in enumerate(ext_days) if d >= start) - lookback_days)
    dates = ext_days[start_i:]
    d0, d1 = dates[0], dates[-1]
    logger.info(f"loading market data {d0} → {d1} ({len(dates)} days)")

    daily = (
        scan_table("daily")
        .filter(pl.col("trade_date").is_between(d0, d1))
        .collect()
    )
    codes = sorted(daily["ts_code"].unique().to_list())

    basic = scan_table("stock_basic").collect()
    names = dict(zip(basic["ts_code"].to_list(), basic["name"].to_list()))

    open_ = _pivot(daily, "open", dates, codes)
    high = _pivot(daily, "high", dates, codes)
    low = _pivot(daily, "low", dates, codes)
    close = _pivot(daily, "close", dates, codes)
    pre_close = _pivot(daily, "pre_close", dates, codes)
    amount = _pivot(daily, "amount", dates, codes)

    adj = (
        scan_table("adj_factor")
        .filter(pl.col("trade_date").is_between(d0, d1))
        .collect()
    )
    adj_m = _pivot(adj, "adj_factor", dates, codes)
    close_hfq = close * adj_m

    lim = (
        scan_table("stk_limit")
        .filter(pl.col("trade_date").is_between(d0, d1))
        .collect()
    )
    up_limit = _pivot(lim, "up_limit", dates, codes)
    down_limit = _pivot(lim, "down_limit", dates, codes)
    # pre-2020 fallback: board rule from pre_close (main ±10%; ChiNext ±10% pre-2020-08-24)
    fallback_up = np.round(pre_close * 1.10, 2)
    fallback_dn = np.round(pre_close * 0.90, 2)
    up_limit = np.where(np.isnan(up_limit), fallback_up, up_limit)
    down_limit = np.where(np.isnan(down_limit), fallback_dn, down_limit)

    tradable = build_tradable_mask(
        codes=codes, close=close, amount=amount,
        up_limit=up_limit, pre_close=pre_close, cfg=cfg.universe,
    )

    div = (
        scan_table("dividend")
        .filter(
            pl.col("div_proc") == "实施",
            pl.col("ex_date").is_not_null(),
            pl.col("ex_date").is_between(d0, d1),
        )
        .select("ts_code", "ex_date", "stk_div", "cash_div")
        .unique(subset=["ts_code", "ex_date"], keep="last")
        .collect()
    )
    dividends: dict[dt.date, list[tuple[str, float, float]]] = {}
    for code, ex, sd, cd in div.iter_rows():
        dividends.setdefault(ex, []).append((code, sd or 0.0, cd or 0.0))

    bench = (
        scan_table("index_daily")
        .filter(pl.col("ts_code").is_in(cfg.benchmarks), pl.col("trade_date").is_between(d0, d1))
        .collect()
        .pivot(on="ts_code", index="trade_date", values="close")
        .sort("trade_date")
    )

    return MarketData(
        dates=dates, codes=codes, names=names,
        open=open_, high=high, low=low, close=close, pre_close=pre_close,
        amount=amount, up_limit=up_limit, down_limit=down_limit,
        close_hfq=close_hfq, tradable=tradable, dividends=dividends, benchmarks=bench,
        extras=_load_extras(extras, dates, codes) if extras else {},
    )
