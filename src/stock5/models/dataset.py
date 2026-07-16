"""Feature/label dataset assembly with purged + embargoed walk-forward splits."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import polars as pl
from loguru import logger

from stock5.config import load_yaml
from stock5.factors.compute import load_factor
from stock5.factors.labels import load_labels
from stock5.utils import db


def accepted_factors() -> list[str]:
    rows = db.fetch_all("SELECT name FROM q5_factor_meta WHERE status = 'accepted' ORDER BY name")
    return [r[0] for r in rows]


def build_dataset(factor_names: list[str], horizon: int = 10) -> pl.DataFrame:
    """Wide frame: trade_date, ts_code, y (rank-transformed excess fwd return), factors..."""
    labels = load_labels().select("trade_date", "ts_code", f"exc_{horizon}")
    df = labels.rename({f"exc_{horizon}": "exc"})
    for name in factor_names:
        fac = load_factor(name, std=True).rename({"value": name})
        df = df.join(fac, on=["trade_date", "ts_code"], how="left")
    # label: cross-sectional rank of excess return -> [-1, 1]. Unrealized forward
    # returns are stored as NaN — normalize to null so y is null there (rank skips
    # nulls). Rows are KEPT: recent unlabeled dates still need model scores; training
    # slices drop null-y rows explicitly.
    df = df.with_columns(pl.col("exc").fill_nan(None)).with_columns(
        y=(
            (pl.col("exc").rank().over("trade_date") - 1)
            / (pl.col("exc").count().over("trade_date") - 1).clip(1)
            * 2.0 - 1.0
        ).cast(pl.Float32)
    )
    n_labeled = df["y"].is_not_null().sum()
    logger.info(f"dataset: {len(df):,} rows ({n_labeled:,} labeled) x {len(factor_names)} features")
    return df


@dataclass
class Split:
    refit_date: dt.date          # scores generated for [refit_date, next_refit)
    train_end: dt.date           # last usable label date (purged)
    train_start: dt.date
    val_start: dt.date           # validation = [val_start, train_end], embargoed


def walk_forward_splits(all_dates: list[dt.date]) -> list[Split]:
    cfg = load_yaml("model")
    first_refit = dt.date.fromisoformat(cfg.get("first_refit", "2020-01-01"))
    train_start_cfg = dt.date.fromisoformat(cfg.get("train_start", "2018-06-01"))
    rolling_m = int(cfg.get("rolling_months", 36))
    val_m = int(cfg.get("val_months", 3))
    purge = int(cfg.get("purge_days", 11))
    last = all_dates[-1]

    # month starts from first_refit to now
    refits: list[dt.date] = []
    d = first_refit
    while d <= last:
        refits.append(d)
        d = (d.replace(day=1) + dt.timedelta(days=32)).replace(day=1)

    splits = []
    date_arr = all_dates
    for rd in refits:
        # train labels must be fully realized before refit: purge label horizon
        usable = [x for x in date_arr if x < rd]
        if len(usable) <= purge + 30:
            continue
        train_end = usable[-1 - purge]
        t_start = max(train_start_cfg, rd - dt.timedelta(days=rolling_m * 31))
        val_start = rd - dt.timedelta(days=val_m * 31)
        splits.append(Split(rd, train_end, t_start, val_start))
    return splits


def slice_split(df: pl.DataFrame, s: Split, embargo_days: int = 5) -> tuple:
    """-> (train_df, val_df). Train excludes the embargoed tail before validation."""
    embargo_cut = s.val_start - dt.timedelta(days=embargo_days)
    train = df.filter(pl.col("trade_date") >= s.train_start,
                      pl.col("trade_date") < embargo_cut)
    val = df.filter(pl.col("trade_date") >= s.val_start,
                    pl.col("trade_date") <= s.train_end)
    return train, val
