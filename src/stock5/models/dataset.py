"""Feature/label dataset assembly with purged + embargoed walk-forward splits."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import polars as pl
from loguru import logger

from stock5.config import get_base_config, load_yaml
from stock5.factors.compute import load_factor
from stock5.factors.labels import load_labels
from stock5.utils import db


def accepted_factors() -> list[str]:
    rows = db.fetch_all("SELECT name FROM q5_factor_meta WHERE status = 'accepted' ORDER BY name")
    return [r[0] for r in rows]


def resolve_features(cfg: dict, *, production: bool) -> list[str]:
    """Feature list from a model config.

    `features:` list  -> pinned as-is (the production contract: gate-accepted
                         factors do NOT flow into the live model until adopted
                         through the experiment gate and added here);
    `features: accepted` -> dynamic accepted_factors() — experiments only;
    absent            -> accepted_factors(), allowed only for experiments (loud
                         warning); production without a pin raises.
    `features_add:` list -> appended to the resolved base, order-preserving dedup.
    Every resolved name must have a std factor parquet.
    """
    from loguru import logger

    base = cfg.get("features")
    if isinstance(base, str):
        if base != "accepted":
            raise ValueError(f"unknown features sentinel: {base!r}")
        if production:
            raise RuntimeError(
                "production training requires a pinned features list in configs/model.yaml"
            )
        names = accepted_factors()
    elif base is None:
        if production:
            raise RuntimeError(
                "production training requires a pinned features list in configs/model.yaml"
            )
        logger.warning("no `features` in config — falling back to dynamic accepted set")
        names = accepted_factors()
    else:
        names = list(base)

    for extra in cfg.get("features_add") or []:
        if extra not in names:
            names.append(extra)

    std_dir = get_base_config().paths.factors / "std"
    missing = [n for n in names if not (std_dir / f"{n}.parquet").exists()]
    if missing:
        raise RuntimeError(f"features without computed std parquet: {missing}")
    return names


def cfg_label_spec(cfg: dict) -> dict:
    """Normalized label spec from a model config; `label_horizon` kept as alias."""
    spec = dict(cfg.get("label") or {})
    spec.setdefault("horizon", cfg.get("label_horizon", 10))
    spec.setdefault("kind", "rank")
    spec["horizon"] = int(spec["horizon"])
    return spec


def cfg_state_spec(cfg: dict) -> dict:
    """Normalized market-state spec from a model config (experiments only).

    `state_features:` — date-level columns to join (see state_features.py);
    `state_interactions:` — [factor, state] pairs -> explicit product columns
    `{factor}_x_{state}` = std_factor * (state - 0.5); centered so the sign
    encodes "helps when the state is high, opposite when low" (matches the 2a
    sign-flip evidence). States used by interactions are auto-included.
    """
    from stock5.models.state_features import STATE_FEATURES

    feats = list(cfg.get("state_features") or [])
    inter = [tuple(p) for p in (cfg.get("state_interactions") or [])]
    for _, state in inter:
        if state not in feats:
            feats.append(state)
    unknown = [s for s in feats if s not in STATE_FEATURES]
    if unknown:
        raise ValueError(f"unknown state features: {unknown} (known: {list(STATE_FEATURES)})")
    return {"features": feats, "interactions": inter}


def apply_state_features(
    df: pl.DataFrame, states: pl.DataFrame, spec: dict
) -> tuple[pl.DataFrame, list[str]]:
    """Join date-level state columns and build interaction columns.
    -> (augmented frame, names of added feature columns)."""
    feats: list[str] = spec.get("features") or []
    inter: list[tuple[str, str]] = spec.get("interactions") or []
    if not feats:
        return df, []
    df = df.join(states.select("trade_date", *feats), on="trade_date", how="left")
    added = list(feats)
    for fac, state in inter:
        if fac not in df.columns:
            raise ValueError(f"interaction base factor {fac!r} not in the feature frame")
        col = f"{fac}_x_{state}"
        df = df.with_columns(
            (pl.col(fac) * (pl.col(state) - 0.5)).cast(pl.Float32).alias(col)
        )
        added.append(col)
    return df, added


def _oneword_entry_flags(dates: list, seal_cut: int) -> pl.DataFrame:
    """(trade_date, ts_code, _oneword) marking rows whose NEXT trading day is a
    one-word limit-up board (limit U, sealed by `seal_cut` HHMMSS, never opened)
    — a T+1 entrant cannot buy those. limit_list_d starts 2020-01: earlier
    dates simply get no flags."""
    from stock5.data.sync import scan_table

    ll = (
        scan_table("limit_list_d")
        .filter(
            pl.col("limit") == "U",
            pl.col("open_times") == 0,
            pl.col("first_time").cast(pl.Int32, strict=False) <= seal_cut,
        )
        .select("trade_date", "ts_code")
        .collect()
    )
    prev = pl.DataFrame({"entry_date": dates[1:], "trade_date": dates[:-1]})
    return (
        ll.rename({"trade_date": "entry_date"})
        .join(prev, on="entry_date", how="inner")
        .select("trade_date", "ts_code")
        .with_columns(_oneword=pl.lit(True))
    )


def build_dataset(
    factor_names: list[str],
    horizon: int = 10,
    label_spec: dict | None = None,
    state_spec: dict | None = None,
) -> pl.DataFrame:
    """Wide frame: trade_date, ts_code, y (rank-transformed excess fwd return), factors...

    state_spec (from cfg_state_spec, experiments only) additionally joins
    date-level market-state columns and factor x state interaction columns.

    label_spec["kind"] selects the pre-rank transform of the excess return:
      rank            — rank the raw excess (default, v1 behavior)
      rank_vol_scaled — excess / trailing 20d vol (floored at the per-date
                        `vol_floor_q` quantile) so high-vol junk stops dominating
                        the top of the label
      rank_clipped    — per-date clip at `clip_q` quantiles before ranking; the
                        clipped tail collapses into rank ties, so the model stops
                        spending capacity on (often unbuyable limit-up) runners
    """
    spec = {"kind": "rank", **(label_spec or {})}
    labels = load_labels().select("trade_date", "ts_code", f"exc_{horizon}")
    df = labels.rename({f"exc_{horizon}": "exc"})
    for name in factor_names:
        fac = load_factor(name, std=True).rename({"value": name})
        df = df.join(fac, on=["trade_date", "ts_code"], how="left")
    if state_spec and state_spec.get("features"):
        from stock5.models.state_features import market_state_features

        df, added = apply_state_features(df, market_state_features(), state_spec)
        logger.info(f"state features: joined {added}")
    # Unrealized forward returns are stored as NaN — normalize to null so y is
    # null there (rank skips nulls). Rows are KEPT: recent unlabeled dates still
    # need model scores; training slices drop null-y rows explicitly.
    df = df.with_columns(pl.col("exc").fill_nan(None))

    kind = spec["kind"]
    if kind == "rank":
        df = df.with_columns(_y_raw=pl.col("exc"))
    elif kind == "rank_vol_scaled":
        # vol_20 raw is stored negated (low-vol premium: higher = calmer) — negate back
        vol = load_factor("vol_20", std=False).select(
            "trade_date", "ts_code", _vol=-pl.col("value")
        )
        floor_q = float(spec.get("vol_floor_q", 0.10))
        df = (
            df.join(vol, on=["trade_date", "ts_code"], how="left")
            .with_columns(pl.col("_vol").fill_nan(None))
            .with_columns(
                pl.col("_vol").clip(pl.col("_vol").quantile(floor_q).over("trade_date"))
            )
            .with_columns(_y_raw=pl.col("exc") / pl.col("_vol"))  # null vol -> null y
            .drop("_vol")
        )
    elif kind == "rank_clipped":
        hi_q = float(spec.get("clip_q", 0.99))
        df = df.with_columns(
            _y_raw=pl.col("exc").clip(
                pl.col("exc").quantile(1.0 - hi_q).over("trade_date"),
                pl.col("exc").quantile(hi_q).over("trade_date"),
            )
        )
    elif kind == "rank_fillprob":
        # T+1 one-word-board entries are unbuyable — a T+1 entrant earns the
        # benchmark, not the runner's return. Zero the excess so the sample
        # ranks mid-book instead of teaching the model to chase sealed boards.
        dates = sorted(df["trade_date"].unique().to_list())
        flags = _oneword_entry_flags(dates, seal_cut=int(spec.get("seal_cut", 93100)))
        df = (
            df.join(flags, on=["trade_date", "ts_code"], how="left")
            .with_columns(
                _y_raw=pl.when(pl.col("_oneword")).then(0.0).otherwise(pl.col("exc"))
            )
            .drop("_oneword")
        )
        logger.info(f"rank_fillprob: zeroed {len(flags):,} unbuyable one-word entries")
    else:
        raise ValueError(f"unknown label.kind: {kind!r}")

    # label: cross-sectional rank of the (transformed) excess return -> [-1, 1]
    df = df.with_columns(
        y=(
            (pl.col("_y_raw").rank().over("trade_date") - 1)
            / (pl.col("_y_raw").count().over("trade_date") - 1).clip(1)
            * 2.0 - 1.0
        ).cast(pl.Float32)
    ).drop("_y_raw")
    n_labeled = df["y"].is_not_null().sum()
    logger.info(f"dataset: {len(df):,} rows ({n_labeled:,} labeled) x {len(factor_names)} features")
    return df


@dataclass
class Split:
    refit_date: dt.date          # scores generated for [refit_date, next_refit)
    train_end: dt.date           # last usable label date (purged)
    train_start: dt.date
    val_start: dt.date           # validation = [val_start, train_end], embargoed


def walk_forward_splits(all_dates: list[dt.date], cfg: dict | None = None) -> list[Split]:
    cfg = cfg if cfg is not None else load_yaml("model")
    first_refit = dt.date.fromisoformat(cfg.get("first_refit", "2020-01-01"))
    train_start_cfg = dt.date.fromisoformat(cfg.get("train_start", "2018-06-01"))
    rolling_m = int(cfg.get("rolling_months", 36))
    val_m = int(cfg.get("val_months", 3))
    # purge must always cover the label horizon: a train label written at T uses
    # returns through T+1+horizon, which must be fully realized before the refit
    horizon = cfg_label_spec(cfg)["horizon"]
    purge = max(int(cfg.get("purge_days", 0)), horizon + 1)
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
