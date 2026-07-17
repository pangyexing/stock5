"""Date-level market-state features for regime-interaction experiments (2b).

A date-level feature is constant across the cross-section, so it carries no
ranking signal by itself — its value can only come from tree-split interactions
with stock-level features (or from explicit product columns, see
`dataset.apply_state_features`). All series are trailing/PIT-safe: the value at
date t uses data <= t only.

Experiment-only for now: production training refuses state features because the
live scoring path builds X from factor parquets alone (guard in train.py).

2a evidence behind the choices (scripts/regime_hypotheses_2a.py):
  st_liq     — quality factor IC concentrates in HIGH-liquidity states and
               accruals_neg flips sign there
  st_breadth — mom_120_20 reverts only in broad (high-breadth) markets
  st_regime  — the composite regime score (PIT since the limitup trailing fix)
"""

from __future__ import annotations

import polars as pl

from stock5.data.sync import scan_table
from stock5.regime import _trailing_pct, load_regime

STATE_FEATURES = ("st_liq", "st_breadth", "st_regime")


def market_state_features() -> pl.DataFrame:
    """-> (trade_date, st_liq, st_breadth, st_regime), each in [0, 1]."""
    liq = (
        scan_table("daily_basic")
        .select("trade_date", "turnover_rate_f")
        .group_by("trade_date")
        .agg(med_turn=pl.col("turnover_rate_f").median())
        .sort("trade_date")
        .collect()
        .with_columns(liq20=pl.col("med_turn").rolling_mean(20))
    )
    liq = liq.with_columns(
        st_liq=pl.Series(_trailing_pct(liq["liq20"].to_numpy())).cast(pl.Float32)
    ).select("trade_date", "st_liq")

    reg = load_regime().sort("trade_date")
    reg = reg.with_columns(
        st_breadth=pl.Series(_trailing_pct(reg["breadth"].to_numpy())).cast(pl.Float32),
        st_regime=pl.col("score").cast(pl.Float32),
    ).select("trade_date", "st_breadth", "st_regime")

    return liq.join(reg, on="trade_date", how="inner")
