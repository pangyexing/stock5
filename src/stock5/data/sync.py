"""Postgres → parquet lake sync.

Modes:
  full  — small/dimension tables, re-pulled entirely each sync.
  merge — incremental by watermark column with a trailing overlap window
          (handles late rows and fundamental restatements); dedupe on the
          table's unique-index columns (introspected), new rows win.

Big tables are partitioned by year of the watermark column:
  data/lake/<table>/year=YYYY.parquet ; small tables: data/lake/<table>.parquet
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl
from loguru import logger

from stock5.config import get_base_config
from stock5.utils import db

DROP_COLS = {"id", "updated_at", "created_at"}
DATE_COLS = {
    "trade_date", "ann_date", "end_date", "list_date", "delist_date", "in_date", "out_date",
    "suspend_date", "resume_date", "float_date", "pre_date", "actual_date", "modify_date",
    "first_ann_date", "imp_ann_date", "base_date", "cal_date", "record_date", "ex_date",
    "pay_date", "div_listdate", "exp_date", "setup_date", "list_dt", "month", "date",
    "start_date", "maturity_date", "report_date",
}


@dataclass(frozen=True)
class TableSpec:
    name: str
    mode: str = "merge"                 # "full" | "merge"
    watermark: str = "trade_date"
    overlap_days: int = 5
    partition: bool = False             # year-partitioned by watermark
    keys: tuple[str, ...] | None = None  # dedupe keys; None -> introspect unique index


TABLES: list[TableSpec] = [
    # --- big market tables: year-partitioned, incremental ---
    TableSpec("daily", partition=True),
    TableSpec("daily_basic", partition=True),
    TableSpec("adj_factor", partition=True),
    TableSpec("moneyflow", partition=True),
    TableSpec("cyq_perf", partition=True),
    TableSpec("hk_hold", partition=True),
    TableSpec("margin_detail", partition=True),
    TableSpec("stk_limit", partition=True),
    # --- single-file market tables ---
    TableSpec("index_daily"),
    TableSpec("sw_daily"),
    TableSpec("ths_hot"),
    TableSpec("moneyflow_hsgt"),
    TableSpec("limit_list_d"),
    TableSpec("top_list"),
    TableSpec("top_inst"),
    TableSpec("suspend_d"),
    TableSpec("index_weight", overlap_days=40),
    # --- fundamentals / announcements: PIT by ann_date, wide overlap for restatements ---
    TableSpec("income", watermark="ann_date", overlap_days=400),
    TableSpec("balancesheet", watermark="ann_date", overlap_days=400),
    TableSpec("cashflow", watermark="ann_date", overlap_days=400),
    TableSpec("fina_indicator", watermark="ann_date", overlap_days=400),
    TableSpec("forecast", watermark="ann_date", overlap_days=400),
    TableSpec("express", watermark="ann_date", overlap_days=400),
    TableSpec("dividend", watermark="ann_date", overlap_days=400),
    TableSpec("disclosure_date", watermark="ann_date", overlap_days=400),
    TableSpec("stk_holdernumber", watermark="ann_date", overlap_days=400),
    TableSpec("stk_holdertrade", watermark="ann_date", overlap_days=400),
    TableSpec("repurchase", watermark="ann_date", overlap_days=400),
    TableSpec("top10_floatholders", watermark="ann_date", overlap_days=400),
    TableSpec("pledge_stat", watermark="end_date", overlap_days=400),
    # --- dimensions & macro: small, full re-pull ---
    TableSpec("stock_basic", mode="full"),
    TableSpec("index_basic", mode="full"),
    TableSpec("index_classify", mode="full"),
    TableSpec("concept", mode="full"),
    TableSpec("concept_detail", mode="full"),
    TableSpec("ths_index", mode="full"),
    TableSpec("ths_member", mode="full"),
    TableSpec("cn_cpi", mode="full"),
    TableSpec("cn_gdp", mode="full"),
    TableSpec("cn_m", mode="full"),
    TableSpec("cn_pmi", mode="full"),
    TableSpec("cn_ppi", mode="full"),
    TableSpec("sf_month", mode="full"),
    TableSpec("shibor", mode="full"),
    TableSpec("fx_daily", mode="full"),
    # --- previously stranded tables (factor-innovation roadmap 1d, 2026-07) ---
    TableSpec("opt_daily", partition=True),
    TableSpec("block_trade"),
    TableSpec("margin"),
    TableSpec("index_global"),
    TableSpec("fut_daily"),
    TableSpec("yc_cb"),
    TableSpec("top10_holders", watermark="ann_date", overlap_days=400),
    TableSpec("fina_audit", watermark="ann_date", overlap_days=400),
    # ~329k pre-2010 rows have null ann_date: captured by the initial full pull,
    # invisible to later incremental merges (new source rows always carry ann_date)
    TableSpec("share_float", watermark="ann_date", overlap_days=400),
    # no ann_date in source — PIT use must map end_date via disclosure_date
    TableSpec("fina_mainbz", watermark="end_date", overlap_days=400),
    # cb_* store dates as text (YYYYMMDD) — full re-pull avoids text watermark comparisons
    TableSpec("cb_basic", mode="full"),
    TableSpec("cb_share", mode="full"),
    TableSpec("cb_daily", mode="full"),
    # analyst reports (merged from stock_new 2026-07-17; ~600 reports/day, as-published)
    TableSpec("report_rc", watermark="report_date", overlap_days=10, partition=True),
]

TABLE_MAP = {t.name: t for t in TABLES}


def lake_root() -> Path:
    return get_base_config().paths.lake


def manifest_path() -> Path:
    return lake_root() / "_manifest.json"


def load_manifest() -> dict:
    p = manifest_path()
    if p.exists():
        return json.loads(p.read_text())
    return {}


def save_manifest(manifest: dict) -> None:
    manifest_path().parent.mkdir(parents=True, exist_ok=True)
    manifest_path().write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str))


def table_glob(name: str) -> str | None:
    """Glob pattern for a lake table's parquet files, or None if absent."""
    root = lake_root()
    part_dir = root / name
    single = root / f"{name}.parquet"
    if part_dir.is_dir():
        return str(part_dir / "*.parquet")
    if single.exists():
        return str(single)
    return None


def scan_table(name: str) -> pl.LazyFrame:
    pattern = table_glob(name)
    if pattern is None:
        raise FileNotFoundError(f"lake table not synced: {name} (run `stock5 sync`)")
    return pl.scan_parquet(pattern)


def _normalize(df: pl.DataFrame) -> pl.DataFrame:
    """Drop audit columns; cast known date columns (CSV fallback yields strings)."""
    drop = [c for c in df.columns if c in DROP_COLS]
    if drop:
        df = df.drop(drop)
    casts = []
    for c in df.columns:
        if c in DATE_COLS and df.schema[c] == pl.String:
            # some source tables store dates as text, either ISO or bare YYYYMMDD
            casts.append(
                pl.coalesce(
                    pl.col(c).str.to_date("%Y-%m-%d", strict=False),
                    pl.col(c).str.to_date("%Y%m%d", strict=False),
                ).alias(c)
            )
        elif c in DATE_COLS and df.schema[c] == pl.Datetime:
            casts.append(pl.col(c).cast(pl.Date))
    if casts:
        df = df.with_columns(casts)
    return df


def _select_cols(table: str) -> str:
    cols = [c for c in db.table_columns(table) if c not in DROP_COLS]
    return ", ".join(f'"{c}"' for c in cols)  # quote: some tables have reserved-word columns


def _pull(table: str, where: str = "") -> pl.DataFrame:
    q = f"SELECT {_select_cols(table)} FROM {table}"
    if where:
        q += f" WHERE {where}"
    return _normalize(db.read_sql(q))


def _write_partitioned(spec: TableSpec, df: pl.DataFrame, *, merge_existing: bool) -> None:
    """Write/merge year partitions for the years present in df."""
    out_dir = lake_root() / spec.name
    out_dir.mkdir(parents=True, exist_ok=True)
    wm = spec.watermark
    for (year,), part in df.group_by(pl.col(wm).dt.year(), maintain_order=True):
        path = out_dir / f"year={year}.parquet"
        if merge_existing and path.exists():
            existing = pl.read_parquet(path)
            part = _dedupe(spec, pl.concat([existing, part], how="vertical_relaxed"))
        part.sort(wm).write_parquet(path, compression="zstd")


def _dedupe(spec: TableSpec, df: pl.DataFrame) -> pl.DataFrame:
    keys = list(spec.keys) if spec.keys else db.unique_key_columns(spec.name)
    if keys and all(k in df.columns for k in keys):
        return df.unique(subset=keys, keep="last")
    return df.unique(keep="last")


def _year_range(table: str, wm: str) -> tuple[int, int] | None:
    rows = db.fetch_all(f"SELECT min({wm}), max({wm}) FROM {table}")
    lo, hi = rows[0]
    if lo is None:
        return None
    return lo.year, hi.year


def sync_table(spec: TableSpec, *, full: bool = False) -> dict:
    manifest = load_manifest()
    state = manifest.get(spec.name)
    t0 = dt.datetime.now()

    if spec.mode == "full" or state is None or full:
        if spec.partition:
            years = _year_range(spec.name, spec.watermark)
            if years is None:
                logger.warning(f"{spec.name}: empty source table")
                return {}
            # wipe and rebuild partitions year by year (bounded memory)
            out_dir = lake_root() / spec.name
            if out_dir.exists():
                for f in out_dir.glob("*.parquet"):
                    f.unlink()
            total = 0
            for year in range(years[0], years[1] + 1):
                part = _pull(
                    spec.name,
                    f"{spec.watermark} >= '{year}-01-01' AND {spec.watermark} < '{year + 1}-01-01'",
                )
                if part.is_empty():
                    continue
                _write_partitioned(spec, part, merge_existing=False)
                total += len(part)
                logger.info(f"{spec.name}: year {year} -> {len(part):,} rows")
            df_len = total
        else:
            df = _pull(spec.name)
            (lake_root()).mkdir(parents=True, exist_ok=True)
            df.write_parquet(lake_root() / f"{spec.name}.parquet", compression="zstd")
            df_len = len(df)
    else:
        # incremental merge from watermark - overlap
        wm_from = dt.date.fromisoformat(str(state["watermark"])) - dt.timedelta(days=spec.overlap_days)
        new = _pull(spec.name, f"{spec.watermark} >= '{wm_from}'")
        if new.is_empty():
            logger.info(f"{spec.name}: no new rows")
            return state
        if spec.partition:
            _write_partitioned(spec, new, merge_existing=True)
            df_len = int(state.get("rows", 0))  # approximate; exact count not tracked incrementally
        else:
            path = lake_root() / f"{spec.name}.parquet"
            existing = pl.read_parquet(path)
            merged = _dedupe(spec, pl.concat([existing, new], how="vertical_relaxed"))
            merged.sort(spec.watermark).write_parquet(path, compression="zstd")
            df_len = len(merged)
        logger.info(f"{spec.name}: merged {len(new):,} rows (from {wm_from})")

    # record watermark
    wm_val = None
    if spec.mode != "full":
        wm_val = db.fetch_all(f"SELECT max({spec.watermark}) FROM {spec.name}")[0][0]
    state = {
        "watermark": str(wm_val) if wm_val else None,
        "rows": df_len,
        "synced_at": dt.datetime.now().isoformat(timespec="seconds"),
        "elapsed_s": round((dt.datetime.now() - t0).total_seconds(), 1),
    }
    manifest = load_manifest()
    manifest[spec.name] = state
    save_manifest(manifest)
    return state


def sync_all(*, full: bool = False, only: list[str] | None = None) -> None:
    specs = TABLES if not only else [TABLE_MAP[n] for n in only]
    for spec in specs:
        logger.info(f"syncing {spec.name} ({spec.mode})...")
        try:
            sync_table(spec, full=full)
        except Exception as e:
            logger.error(f"{spec.name}: sync failed: {e}")
            raise


def freshness() -> dict[str, dt.date | None]:
    """Max watermark date per incremental table, from the manifest."""
    manifest = load_manifest()
    out: dict[str, dt.date | None] = {}
    for spec in TABLES:
        if spec.mode == "full":
            continue
        state = manifest.get(spec.name)
        wm = state.get("watermark") if state else None
        out[spec.name] = dt.date.fromisoformat(wm) if wm else None
    return out
