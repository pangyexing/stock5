"""Trading calendar derived from index_daily (000001.SH) — no trade_cal table exists."""

from __future__ import annotations

import datetime as dt
from functools import lru_cache

import polars as pl

from stock5.config import get_base_config
from stock5.data.sync import scan_table


@lru_cache(maxsize=1)
def _all_days() -> list[dt.date]:
    idx = get_base_config().calendar_index
    days = (
        scan_table("index_daily")
        .filter(pl.col("ts_code") == idx)
        .select("trade_date")
        .unique()
        .sort("trade_date")
        .collect()["trade_date"]
        .to_list()
    )
    if not days:
        raise RuntimeError("trading calendar empty — sync index_daily first")
    return days


def trading_days(start: dt.date | None = None, end: dt.date | None = None) -> list[dt.date]:
    days = _all_days()
    return [d for d in days if (start is None or d >= start) and (end is None or d <= end)]


def is_trading_day(d: dt.date) -> bool:
    return d in set(_all_days())


def next_trading_day(d: dt.date, n: int = 1) -> dt.date:
    """n-th trading day strictly after d."""
    days = _all_days()
    import bisect

    i = bisect.bisect_right(days, d)
    j = i + n - 1
    if j >= len(days):
        raise IndexError(f"calendar exhausted after {d} (+{n})")
    return days[j]


def next_trading_day_estimate(d: dt.date) -> dt.date:
    """Next trading day after d; beyond the known calendar (live use: tomorrow's
    session isn't in index_daily yet) fall back to the next weekday."""
    try:
        return next_trading_day(d)
    except IndexError:
        nxt = d + dt.timedelta(days=1)
        while nxt.weekday() >= 5:
            nxt += dt.timedelta(days=1)
        return nxt


def prev_trading_day(d: dt.date, n: int = 1) -> dt.date:
    """n-th trading day strictly before d."""
    days = _all_days()
    import bisect

    i = bisect.bisect_left(days, d)
    j = i - n
    if j < 0:
        raise IndexError(f"calendar exhausted before {d} (-{n})")
    return days[j]


def latest_trading_day(asof: dt.date | None = None) -> dt.date:
    """Most recent trading day <= asof (default: today)."""
    asof = asof or dt.date.today()
    days = _all_days()
    import bisect

    i = bisect.bisect_right(days, asof)
    if i == 0:
        raise IndexError("no trading day before " + str(asof))
    return days[i - 1]


def is_last_trading_day_of_week(d: dt.date) -> bool:
    try:
        nxt = next_trading_day(d)
    except IndexError:
        return True
    return nxt.isocalendar()[1] != d.isocalendar()[1] or nxt.year != d.year
