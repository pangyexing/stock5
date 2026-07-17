"""Forward-return labels: execution-lagged (T+1 entry), universe-median-excess.

fwd_h(T) = hfq_close(T+1+h) / hfq_close(T+1) - 1   — what a signal at close T earns.
Stored long: trade_date, ts_code, fwd_h and exc_h (excess vs universe median
that date) for h in HORIZONS; 40/60 exist for term-structure measurement."""

from __future__ import annotations


import numpy as np
import polars as pl
from loguru import logger

from stock5.config import get_base_config
from stock5.factors.base_panel import FeaturePanel

HORIZONS = (1, 5, 10, 20, 40, 60)


def compute_labels(panel: FeaturePanel) -> pl.DataFrame:
    hfq = panel.matrix("close_hfq")
    tradable = panel.matrix("tradable") > 0
    n_dates, n_codes = hfq.shape

    cols: dict[str, np.ndarray] = {}
    with np.errstate(all="ignore"):
        for h in HORIZONS:
            fwd = np.full_like(hfq, np.nan)
            upto = n_dates - 1 - h
            if upto > 0:
                fwd[:upto] = hfq[1 + h:] / hfq[1:upto + 1] - 1.0
            cols[f"fwd_{h}"] = fwd

    frames = []
    dates = panel.dates
    codes = np.array(panel.codes)
    for t in range(n_dates):
        univ = tradable[t]
        if not univ.any():
            continue
        row = {"ts_code": codes[univ]}
        keep = univ
        for h in HORIZONS:
            row[f"fwd_{h}"] = cols[f"fwd_{h}"][t][keep]
        df = pl.DataFrame(row).with_columns(pl.lit(dates[t]).alias("trade_date"))
        frames.append(df)
    out = pl.concat(frames)

    for h in HORIZONS:
        out = out.with_columns(
            (pl.col(f"fwd_{h}") - pl.col(f"fwd_{h}").median().over("trade_date")).alias(f"exc_{h}")
        )
    out = out.select(
        "trade_date", "ts_code",
        *[pl.col(f"fwd_{h}").cast(pl.Float32) for h in HORIZONS],
        *[pl.col(f"exc_{h}").cast(pl.Float32) for h in HORIZONS],
    )
    return out


def labels_path():
    return get_base_config().paths.labels / "fwd_returns.parquet"


def build_and_store(panel: FeaturePanel) -> pl.DataFrame:
    df = compute_labels(panel)
    path = labels_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path, compression="zstd")
    logger.info(f"labels: {len(df):,} rows -> {path}")
    return df


def load_labels() -> pl.DataFrame:
    return pl.read_parquet(labels_path())
