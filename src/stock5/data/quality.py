"""Data quality and freshness checks over the parquet lake."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import polars as pl
from loguru import logger

from stock5.data import sync
from stock5.data.sync import scan_table

CRITICAL_TABLES = ("daily", "daily_basic", "adj_factor", "stk_limit")


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str = ""


def run_checks(sample_date: dt.date | None = None) -> list[CheckResult]:
    results: list[CheckResult] = []

    # 1. duplicate keys in daily
    dups = (
        scan_table("daily")
        .group_by("ts_code", "trade_date")
        .len()
        .filter(pl.col("len") > 1)
        .select(pl.len())
        .collect()
        .item()
    )
    results.append(CheckResult("daily_no_duplicate_keys", dups == 0, f"{dups} duplicate keys"))

    # 2. pct_chg consistency on the latest date
    last = scan_table("daily").select(pl.col("trade_date").max()).collect().item()
    d = sample_date or last
    sample = (
        scan_table("daily")
        .filter(pl.col("trade_date") == d, pl.col("pre_close") > 0)
        .with_columns(
            err=((pl.col("close") / pl.col("pre_close") - 1) * 100 - pl.col("pct_chg")).abs()
        )
        .select(bad=(pl.col("err") > 0.5).sum(), n=pl.len())
        .collect()
    )
    bad, n = sample["bad"][0], sample["n"][0]
    results.append(
        CheckResult("pct_chg_consistency", n > 0 and bad / max(n, 1) < 0.01, f"{bad}/{n} rows off on {d}")
    )

    # 3. latest-date row count sanity vs trailing median
    counts = (
        scan_table("daily")
        .group_by("trade_date")
        .len()
        .sort("trade_date")
        .tail(60)
        .collect()
    )
    med = counts["len"].median()
    last_cnt = counts["len"][-1]
    ok = med is not None and 0.8 * med <= last_cnt <= 1.2 * med
    results.append(CheckResult("daily_rowcount_sane", bool(ok), f"last={last_cnt}, median60={med}"))

    # 4. cross-table max-date alignment
    maxes = {}
    for t in CRITICAL_TABLES:
        maxes[t] = scan_table(t).select(pl.col("trade_date").max()).collect().item()
    aligned = len(set(maxes.values())) == 1
    results.append(CheckResult("critical_tables_aligned", aligned, str(maxes)))

    for r in results:
        (logger.info if r.ok else logger.error)(f"[{'OK' if r.ok else 'FAIL'}] {r.name}: {r.detail}")
    return results


def freshness_gate(expected_date: dt.date) -> tuple[bool, str]:
    """Live pipeline hard gate: critical tables must be current through expected_date."""
    fresh = sync.freshness()
    stale = {t: str(fresh.get(t)) for t in CRITICAL_TABLES if (fresh.get(t) or dt.date.min) < expected_date}
    if stale:
        return False, f"stale tables (expected {expected_date}): {stale}"
    return True, "fresh"
