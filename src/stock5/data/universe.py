"""Dynamic tradable-universe construction (vectorized boolean mask, date x code).

Rules (configs/base.yaml -> UniverseConfig):
  - boards: main board (60/00) + ChiNext (30, flag); STAR (688) and BSE always excluded
    (500k CNY account threshold), B-shares excluded
  - ST excluded: historical detection from stk_limit ratio (~±5% => main-board ST);
    current names as fallback
  - listed for >= min_list_days trading days (counted as days with a bar in `daily`)
  - 20-day median daily amount >= min_amount_20d (note: `daily.amount` is in 1000 CNY)
  - traded on the date (non-null close)
"""

from __future__ import annotations

import numpy as np
import polars as pl
from loguru import logger

from stock5.config import UniverseConfig


def board_eligible(codes: list[str], cfg: UniverseConfig) -> np.ndarray:
    """Static per-code board filter."""
    ok = np.zeros(len(codes), dtype=bool)
    for i, c in enumerate(codes):
        sym = c.split(".")[0]
        if c.endswith(".BJ"):
            continue
        if sym.startswith(("60", "00")):
            ok[i] = True
        elif sym.startswith("30") and cfg.include_chinext:
            ok[i] = True
        # 688 (STAR), 8/4/92 (BSE), 200/900 (B-share) stay False
    return ok


ST_NAME_CUTOFF_ROWS = 250  # apply current-name ST exclusion to the trailing ~1y of dates


def current_st_codes() -> set[str]:
    """Codes whose CURRENT name flags risk warning (ST/*ST/退). Accurate for recent
    dates; the historical ST signal is the ±5% limit ratio — but since 2026 some ST
    stocks trade at ±10%, so recent dates need the name check too."""
    import polars as pl

    from stock5.data.sync import scan_table

    basic = scan_table("stock_basic").select("ts_code", "name").collect()
    return {
        c for c, n in zip(basic["ts_code"].to_list(), basic["name"].to_list())
        if n and ("ST" in n.upper() or "退" in n)
    }


def build_tradable_mask(
    *,
    codes: list[str],
    close: np.ndarray,          # raw close, NaN when not traded (n_dates x n_codes)
    amount: np.ndarray,         # daily.amount, unit 1000 CNY
    up_limit: np.ndarray,       # from stk_limit (NaN before 2020)
    pre_close: np.ndarray,
    cfg: UniverseConfig,
) -> np.ndarray:
    """Boolean (n_dates x n_codes) mask of stocks tradable/eligible per date."""
    n_dates, n_codes = close.shape

    traded = ~np.isnan(close)

    # listing age: cumulative count of traded days
    age = np.cumsum(traded, axis=0)
    age_ok = age >= cfg.min_list_days

    # liquidity: 20d rolling median amount (in CNY)
    amt = np.where(np.isnan(amount), 0.0, amount) * 1000.0
    med20 = np.full_like(amt, np.nan)
    if n_dates >= 20:
        try:
            from numpy.lib.stride_tricks import sliding_window_view

            win = sliding_window_view(amt, 20, axis=0)  # (n_dates-19, n_codes, 20)
            med20[19:] = np.median(win, axis=2)
        except MemoryError:  # pragma: no cover
            for j in range(n_codes):
                s = pl.Series(amt[:, j]).rolling_median(20).to_numpy()
                med20[:, j] = s
    liq_ok = med20 >= cfg.min_amount_20d

    # ST: main-board ST stocks have ±5% limit => up_limit/pre_close - 1 ≈ 0.05
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = up_limit / pre_close - 1.0
    is_st = (ratio > 0.035) & (ratio < 0.065)
    st_ok = ~is_st if cfg.exclude_st else np.ones_like(is_st, dtype=bool)
    # where limit data missing (pre-2020), don't exclude via this rule
    st_ok = np.where(np.isnan(ratio), True, st_ok)
    if cfg.exclude_st:
        # 2026+ some ST stocks trade at ±10%: also exclude by CURRENT name on recent dates
        st_set = current_st_codes()
        st_now = np.array([c in st_set for c in codes])
        cut = max(0, n_dates - ST_NAME_CUTOFF_ROWS)
        st_ok[cut:] &= ~st_now[None, :]

    board_ok = board_eligible(codes, cfg)[None, :]

    mask = traded & age_ok & liq_ok & st_ok & board_ok
    logger.debug(
        f"tradable mask: {mask.sum():,} stock-days of {n_dates * n_codes:,} "
        f"({mask.any(axis=0).sum()} distinct codes)"
    )
    return mask
