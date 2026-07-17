"""Microstructure PoC on stock_new.stk_mins 5-min bars (2025–2026 only).

Purpose: decide whether the 2020–2024 backfill is worth fetching. Verdict
criterion: any intraday factor with meaningful same-window RankIC that is NOT
explained by existing daily-bar factors (incremental correlation < ~0.6).

Coverage caveat: 2026 has the full cross-section (~5.2k codes); 2025 only
~2.6k codes (backfill shard order) — headline numbers use 2026, 2025 partial
serves as a robustness slice. Bar-level high/low are slightly narrow (3s L1
snapshots), so no range-based factors — close/volume shapes only.

Daily metrics per (stock, day) from 48 bars (bar returns are within-day only):
  sm_vwapdev     smart-money VWAP deviation: VWAP of the 10 "informed" bars
                 (largest |ret|/sqrt(vol)) vs day VWAP (classic 聪明钱 S)
  tail_vol_share volume share after 14:30 (institutional close interest)
  open_vol_share volume share of the 09:35 bar (auction intensity)
  rskew_5m       skewness of 5-min returns
  pv_corr_5m     corr(bar return, bar volume) within day
Factors = trailing 10d means, z-scored per date. Eval: RankIC vs exc_10/exc_20
labels + correlation vs daily-bar factors (incrementality).

Usage: $PY/python scripts/microstructure_poc.py [--refresh]
Cache: scratch parquet of daily metrics (resumable month by month).
Output: artifacts/experiments/microstructure_poc/results.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

from stock5.config import get_base_config, get_settings
from stock5.factors.compute import load_factor
from stock5.factors.evaluate import _rank_ic_by_date
from stock5.factors.labels import load_labels
from stock5.models.score_eval import nw_tstat

CACHE = get_base_config().paths.labels / "experiments" / "stk_mins_daily_metrics.parquet"
MONTHS = [f"{y}-{m:02d}" for y in (2025, 2026) for m in range(1, 13)][:19]  # ..2026-07
SMART_BARS = 10
DAILY_BENCH = ["turn_std_20", "ivol_60", "amp_split_20", "vwap_dev_10", "mf_lg_ratio_10"]


def _uri() -> str:
    return get_settings().pg_uri.rsplit("/", 1)[0] + "/stock_new"


def month_metrics(month: str) -> pl.DataFrame:
    q = f"""SELECT ts_code, trade_time, open, close, vol, amount FROM stk_mins
            WHERE trade_time >= '{month}-01' AND trade_time < '{month}-32'"""
    df = pl.read_database_uri(q, _uri(), engine="connectorx")
    if df.is_empty():
        return df
    df = df.with_columns(
        trade_date=pl.col("trade_time").str.slice(0, 10).str.to_date("%Y-%m-%d"),
        tod=pl.col("trade_time").str.slice(11, 5),
    ).with_columns(
        ret=pl.col("close") / pl.col("open") - 1.0,  # within-bar: no overnight leak
    )
    day_vwap = pl.col("amount").sum() / pl.col("vol").sum().clip(1e-9)
    informed = (
        (pl.col("ret").abs() / (pl.col("vol").clip(1.0).sqrt()))
        .rank(descending=True) <= SMART_BARS
    )
    out = (
        df.group_by("ts_code", "trade_date")
        .agg(
            n_bars=pl.len(),
            sm_vwapdev=(
                pl.col("amount").filter(informed).sum()
                / pl.col("vol").filter(informed).sum().clip(1e-9)
            ) / day_vwap - 1.0,
            tail_vol_share=pl.col("vol").filter(pl.col("tod") > "14:30").sum()
            / pl.col("vol").sum().clip(1e-9),
            open_vol_share=pl.col("vol").filter(pl.col("tod") == "09:35").sum()
            / pl.col("vol").sum().clip(1e-9),
            rskew_5m=pl.col("ret").skew(),
            pv_corr_5m=pl.corr("ret", "vol"),
        )
        .filter(pl.col("n_bars") >= 40)  # partial days (halts) are unreliable
        .drop("n_bars")
    )
    return out


METRICS = ["sm_vwapdev", "tail_vol_share", "open_vol_share", "rskew_5m", "pv_corr_5m"]


def build_cache(refresh: bool = False) -> pl.DataFrame:
    if CACHE.exists() and not refresh:
        return pl.read_parquet(CACHE)
    parts = []
    for m in MONTHS:
        part = month_metrics(m)
        if not part.is_empty():
            parts.append(part)
            print(f"{m}: {len(part):,} stock-days")
    daily = pl.concat(parts)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    daily.write_parquet(CACHE, compression="zstd")
    return daily


def main() -> None:
    daily = build_cache(refresh="--refresh" in sys.argv)
    print(f"daily metrics: {len(daily):,} rows, {daily['trade_date'].min()} → {daily['trade_date'].max()}")

    # trailing 10d smoothing -> factor values (per stock, PIT: uses days <= t)
    fac = daily.sort("ts_code", "trade_date").with_columns(
        [pl.col(c).rolling_mean(10, min_samples=5).over("ts_code").alias(c) for c in METRICS]
    ).drop_nulls(METRICS)

    labels = load_labels()
    results: dict = {"window": {}, "ic": {}, "incremental_corr": {}}
    for scope, lo, hi in (
        ("2026_full_universe", "2026-01-01", "2026-07-16"),
        ("2025_partial_universe", "2025-01-01", "2025-12-31"),
    ):
        sub = fac.filter(
            pl.col("trade_date").is_between(
                pl.lit(lo).str.to_date(), pl.lit(hi).str.to_date()
            )
        )
        results["window"][scope] = {
            "stock_days": len(sub),
            "codes": sub["ts_code"].n_unique(),
            "dates": sub["trade_date"].n_unique(),
        }
        results["ic"][scope] = {}
        for c in METRICS:
            joined = sub.select("trade_date", "ts_code", value=pl.col(c)).join(
                labels, on=["trade_date", "ts_code"], how="inner"
            )
            entry = {}
            for h in (10, 20):
                ics = _rank_ic_by_date(joined, h)
                arr = ics["ic"].to_numpy()
                if arr.size >= 30:
                    entry[f"{h}d"] = {
                        "ic": round(float(np.nanmean(arr)), 4),
                        "t": round(nw_tstat(arr, h), 2),
                        "n_dates": int(arr.size),
                    }
            results["ic"][scope][c] = entry

    # incrementality: corr vs existing daily factors on 2026 dates (sampled weekly)
    f26 = fac.filter(pl.col("trade_date") >= pl.lit("2026-01-01").str.to_date())
    dates = sorted(f26["trade_date"].unique().to_list())[::5]
    f26 = f26.filter(pl.col("trade_date").is_in(dates))
    for b in DAILY_BENCH:
        bench = load_factor(b, std=True).rename({"value": "bench"})
        j = f26.join(bench, on=["trade_date", "ts_code"], how="inner").filter(
            pl.col("bench").is_not_nan()
        )
        results["incremental_corr"][b] = {
            c: round(
                float(
                    j.select(pl.corr(pl.col(c).rank(), pl.col("bench").rank())).item()
                ), 3,
            )
            for c in METRICS
        }

    out_dir = get_base_config().paths.runs.parent / "experiments" / "microstructure_poc"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))

    for scope, entries in results["ic"].items():
        print(f"\n== {scope} ==")
        for c, e in entries.items():
            line = "  ".join(
                f"{h}: IC {v['ic']:+.4f} (t {v['t']:+.1f}, n {v['n_dates']})"
                for h, v in e.items()
            )
            print(f"  {c:<16} {line}")
    print("\nrank-corr vs daily factors (2026, weekly sampled):")
    for b, cors in results["incremental_corr"].items():
        print(f"  vs {b:<16} " + "  ".join(f"{c}:{v:+.2f}" for c, v in cors.items()))
    print(f"\nresults -> {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
