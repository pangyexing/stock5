"""Batch factor computation: panel -> matrices -> preprocess -> parquet store + registry."""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
from loguru import logger

from stock5.config import get_base_config, load_yaml
from stock5.data import calendar
from stock5.data.sync import scan_table
from stock5.factors import labels as labels_mod
from stock5.factors.base_panel import FeaturePanel
from stock5.factors.preprocess import preprocess
from stock5.factors.spec import FactorSpec, load_library
from stock5.utils import db

FACTOR_START = dt.date(2018, 1, 1)
PANEL_BUFFER = 520  # trading days before factor_start (covers 500d lookbacks)


def build_panel(end: dt.date | None = None) -> FeaturePanel:
    fcfg = load_yaml("factors")
    start = dt.date.fromisoformat(str(fcfg.get("factor_start", FACTOR_START)))
    end = end or calendar.latest_trading_day()
    days_before = calendar.trading_days(end=start)
    panel_start = days_before[max(0, len(days_before) - 1 - PANEL_BUFFER)]
    return FeaturePanel(panel_start, end)


def _to_long(panel: FeaturePanel, matrix: np.ndarray, start: dt.date) -> pl.DataFrame:
    """Matrix -> long (trade_date, ts_code, value), universe rows only, from start."""
    tradable = panel.matrix("tradable") > 0
    t0 = next(i for i, d in enumerate(panel.dates) if d >= start)
    frames = []
    codes = np.array(panel.codes)
    for t in range(t0, len(panel.dates)):
        keep = tradable[t] & ~np.isnan(matrix[t])
        if not keep.any():
            continue
        frames.append(
            pl.DataFrame({"ts_code": codes[keep], "value": matrix[t][keep]})
            .with_columns(pl.lit(panel.dates[t]).alias("trade_date"))
        )
    if not frames:
        return pl.DataFrame(schema={"trade_date": pl.Date, "ts_code": pl.String, "value": pl.Float64})
    return pl.concat(frames).select("trade_date", "ts_code", "value")


def compute_factor(spec: FactorSpec, panel: FeaturePanel, aux: dict) -> pl.DataFrame | None:
    start = max(FACTOR_START, spec.min_start or FACTOR_START)
    matrix = spec.fn(panel)
    long = _to_long(panel, matrix, start)
    if long.is_empty():
        logger.warning(f"{spec.name}: no data")
        return None
    std = preprocess(long, aux["industry"], aux["size"], neutralize=spec.neutralize)
    base = get_base_config()
    raw_dir = base.paths.factors / "raw"
    std_dir = base.paths.factors / "std"
    raw_dir.mkdir(parents=True, exist_ok=True)
    std_dir.mkdir(parents=True, exist_ok=True)
    long.with_columns(pl.col("value").cast(pl.Float32)).write_parquet(
        raw_dir / f"{spec.name}.parquet", compression="zstd"
    )
    std.write_parquet(std_dir / f"{spec.name}.parquet", compression="zstd")
    return std


def _aux_frames(panel: FeaturePanel) -> dict:
    industry = scan_table("stock_basic").select("ts_code", "industry").collect()
    circ = panel.matrix("circ_mv")
    tradable = panel.matrix("tradable") > 0
    codes = np.array(panel.codes)
    frames = []
    for t, d in enumerate(panel.dates):
        keep = tradable[t] & ~np.isnan(circ[t]) & (circ[t] > 0)
        if not keep.any():
            continue
        frames.append(
            pl.DataFrame({"ts_code": codes[keep], "ln_mv": np.log(circ[t][keep])})
            .with_columns(pl.lit(d).alias("trade_date"))
        )
    size = pl.concat(frames).select("trade_date", "ts_code", "ln_mv")
    return {"industry": industry, "size": size}


def upsert_meta(spec: FactorSpec) -> None:
    db.execute(
        """
        INSERT INTO q5_factor_meta (name, category, source, lookback, min_start, description_zh)
        VALUES (%s, %s, %s, %s, %s, %s)
        ON CONFLICT (name) DO UPDATE SET category = EXCLUDED.category,
            lookback = EXCLUDED.lookback, description_zh = EXCLUDED.description_zh,
            updated_at = now()
        """,
        (spec.name, spec.category, spec.source, spec.lookback,
         max(FACTOR_START, spec.min_start or FACTOR_START), spec.description_zh),
    )


def compute_all(only: list[str] | None = None, start: dt.date | None = None,
                with_labels: bool = True) -> None:
    registry = load_library()
    specs = [registry[n] for n in only] if only else list(registry.values())
    panel = build_panel()
    aux = _aux_frames(panel)
    logger.info(f"computing {len(specs)} factors")
    for i, spec in enumerate(specs, 1):
        try:
            std = compute_factor(spec, panel, aux)
            if std is not None:
                upsert_meta(spec)
                logger.info(f"[{i}/{len(specs)}] {spec.name}: {len(std):,} rows")
        except Exception as e:
            logger.error(f"[{i}/{len(specs)}] {spec.name} FAILED: {e}")
    if with_labels and not only:
        labels_mod.build_and_store(panel)


def load_factor(name: str, std: bool = True) -> pl.DataFrame:
    base = get_base_config()
    sub = "std" if std else "raw"
    return pl.read_parquet(base.paths.factors / sub / f"{name}.parquet")
