"""Market regime model -> daily exposure tier {0, 0.3, 0.7, 1.0} with hysteresis.

Components (weights renormalized if a component has no data on a date):
  trend 40%      — 000300 & 000905 above MA200 and MA20 slope positive
  breadth 20%    — share of stocks above their MA20
  northbound 15% — 20d cumulative north_money z-score vs 1y (discontinued mid-2024:
                   weight auto-redistributes when data is stale)
  limit-up 15%   — 5d mean limit-up count percentile, minus broken-board ratio
  volatility 10% — 000300 realized 20d vol percentile vs 1y, inverted
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
from loguru import logger

from stock5.config import get_base_config
from stock5.data.sync import scan_table

# Exposure floor 0.5: the strategy's edge is cross-sectional (stock picking), so the
# regime gate trims beta but never fully exits — full-cash is reserved for the
# drawdown kill-switch. Backtest evidence: 0-floor tiers halved returns 2020-2026;
# even a 0.3 floor cost ~2pp/yr for modest drawdown relief.
TIERS = [0.5, 0.7, 0.9, 1.0]
# score boundaries between tiers (with hysteresis band)
BOUNDS = [0.35, 0.50, 0.65]
HYSTERESIS_DAYS = 2


def regime_path():
    return get_base_config().paths.labels / "regime.parquet"


def _trailing_pct(x: np.ndarray, window: int = 250) -> np.ndarray:
    """Percentile of each value within its trailing `window` observations.
    PIT-safe by construction — the value at t sees data <= t only."""
    out = np.full(len(x), np.nan)
    for i in range(len(x)):
        w = x[max(0, i - window):i + 1]
        w = w[~np.isnan(w)]
        if w.size:
            out[i] = (w < x[i]).mean()
    return out


def _index_frame(code: str) -> pl.DataFrame:
    return (
        scan_table("index_daily")
        .filter(pl.col("ts_code") == code)
        .select("trade_date", "close")
        .sort("trade_date")
        .collect()
    )


def compute_regime(start: dt.date | None = None, end: dt.date | None = None) -> pl.DataFrame:
    # --- trend ---
    trend_parts = []
    for code in ("000300.SH", "000905.SH"):
        idx = _index_frame(code).with_columns(
            ma200=pl.col("close").rolling_mean(200),
            ma20=pl.col("close").rolling_mean(20),
        ).with_columns(
            above=(pl.col("close") > pl.col("ma200")).cast(pl.Float64),
            slope=(pl.col("ma20") > pl.col("ma20").shift(5)).cast(pl.Float64),
        ).select("trade_date", ((pl.col("above") + pl.col("slope")) / 2).alias(f"trend_{code[:6]}"))
        trend_parts.append(idx)
    trend = trend_parts[0].join(trend_parts[1], on="trade_date", how="inner").select(
        "trade_date", ((pl.col("trend_000300") + pl.col("trend_000905")) / 2).alias("trend")
    )

    # --- breadth: % of stocks above MA20 ---
    daily = scan_table("daily").select("ts_code", "trade_date", "close").collect().sort(
        "ts_code", "trade_date"
    )
    breadth = (
        daily.with_columns(ma20=pl.col("close").rolling_mean(20).over("ts_code"))
        .drop_nulls("ma20")
        .group_by("trade_date")
        .agg(breadth=(pl.col("close") > pl.col("ma20")).mean())
        .sort("trade_date")
    )

    # --- northbound ---
    nb = (
        scan_table("moneyflow_hsgt")
        .select("trade_date", "north_money")
        .sort("trade_date")
        .collect()
        .with_columns(nb20=pl.col("north_money").rolling_sum(20))
        .with_columns(
            mu=pl.col("nb20").rolling_mean(250),
            sd=pl.col("nb20").rolling_std(250),
        )
        .with_columns(nb_z=((pl.col("nb20") - pl.col("mu")) / pl.col("sd")).clip(-3, 3))
        .with_columns(northbound=(pl.col("nb_z") + 3) / 6)
        .select("trade_date", "northbound", "north_money")
    )

    # --- limit-up dynamics ---
    ll = (
        scan_table("limit_list_d")
        .group_by("trade_date")
        .agg(
            n_up=(pl.col("limit") == "U").sum(),
            broken_ratio=(pl.col("open_times") > 0).filter(pl.col("limit") == "U").mean(),
        )
        .sort("trade_date")
        .collect()
        .with_columns(n_up5=pl.col("n_up").rolling_mean(5))
    )
    ll = ll.with_columns(
        up_pct=pl.Series(_trailing_pct(ll["n_up5"].to_numpy()))
    ).with_columns(
        limitup=(pl.col("up_pct") * (1 - pl.col("broken_ratio").fill_null(0.3))).clip(0, 1)
    ).select("trade_date", "limitup")

    # --- volatility (inverted trailing percentile) ---
    vol = _index_frame("000300.SH").with_columns(
        ret=pl.col("close").pct_change()
    ).with_columns(
        rv=pl.col("ret").rolling_std(20)
    ).drop_nulls("rv")
    vol = vol.with_columns(
        vol_pct=pl.Series(_trailing_pct(vol["rv"].to_numpy()))
    ).with_columns(
        volatility=1.0 - pl.col("vol_pct")
    ).select("trade_date", "volatility")

    df = (
        trend.join(breadth, on="trade_date", how="left")
        .join(nb, on="trade_date", how="left")
        .join(ll, on="trade_date", how="left")
        .join(vol, on="trade_date", how="left")
        .sort("trade_date")
    )
    # stale northbound (feed discontinued): treat as missing
    df = df.with_columns(
        northbound=pl.when(pl.col("north_money").is_null()).then(None).otherwise(pl.col("northbound"))
    )

    weights = {"trend": 0.40, "breadth": 0.20, "northbound": 0.15, "limitup": 0.15, "volatility": 0.10}
    num = pl.lit(0.0)
    den = pl.lit(0.0)
    for c, w in weights.items():
        num = num + pl.col(c).fill_null(0.0) * w
        den = den + pl.col(c).is_not_null().cast(pl.Float64) * w
    df = df.with_columns(score=(num / den).clip(0, 1))

    # hysteresis tiering
    scores = df["score"].to_numpy()
    tiers = np.zeros(len(scores))
    cur = 1  # start at 0.3
    streak_dir = 0
    streak_len = 0
    for i, s in enumerate(scores):
        target = int(np.searchsorted(BOUNDS, s))
        if target != cur:
            direction = 1 if target > cur else -1
            if direction == streak_dir:
                streak_len += 1
            else:
                streak_dir, streak_len = direction, 1
            if streak_len >= HYSTERESIS_DAYS:
                cur = cur + direction  # move one tier at a time
                streak_len = 0
        else:
            streak_dir, streak_len = 0, 0
        tiers[i] = TIERS[cur]

    out = df.with_columns(pl.Series("tier", tiers)).select(
        "trade_date", "score", "tier", "trend", "breadth", "northbound", "limitup", "volatility"
    )
    if start:
        out = out.filter(pl.col("trade_date") >= start)
    if end:
        out = out.filter(pl.col("trade_date") <= end)
    return out


def build_and_store() -> pl.DataFrame:
    df = compute_regime()
    path = regime_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path)
    logger.info(f"regime: {len(df)} days -> {path} (latest tier {df['tier'][-1]})")
    return df


def load_regime() -> pl.DataFrame:
    return pl.read_parquet(regime_path())
