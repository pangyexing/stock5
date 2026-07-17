"""Backtest orchestration: config -> engine -> metrics -> report -> artifacts."""

from __future__ import annotations

import datetime as dt
import json
import subprocess
from pathlib import Path

import polars as pl
import yaml
from loguru import logger

from stock5.backtest.engine import BacktestConfig, run_backtest
from stock5.backtest.metrics import compute_metrics
from stock5.config import PROJECT_ROOT, config_hash, get_base_config, load_yaml
from stock5.data import calendar
from stock5.report.backtest_report import render_report
from stock5.strategies.base import get_strategy


def _git_sha() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except Exception:
        return None


def run_from_cli(
    config_path: Path, strategy_name: str, start: str | None, end: str | None,
    scores_path: Path | None = None,
) -> Path:
    cfg_raw = load_yaml(config_path.stem) if config_path.parent.name == "configs" else (
        yaml.safe_load(config_path.read_text()) or {}
    )
    base = get_base_config()

    start_d = dt.date.fromisoformat(start or cfg_raw.get("start", base.primary_start))
    end_d = dt.date.fromisoformat(end) if end else (
        dt.date.fromisoformat(cfg_raw["end"]) if cfg_raw.get("end") else calendar.latest_trading_day()
    )
    bt_cfg = BacktestConfig(
        start=start_d, end=end_d,
        initial_cash=float(cfg_raw.get("initial_cash", 250_000)),
    )
    strategy_kwargs = {}
    if scores_path is not None:
        strategy_kwargs["scores"] = pl.read_parquet(scores_path)
        logger.info(f"backtest on alternative scores: {scores_path}")
    strategy = get_strategy(strategy_name, **strategy_kwargs)
    out = run_backtest(bt_cfg, strategy)
    benchmark = cfg_raw.get("benchmark", base.benchmarks[0])
    out.metrics = {**out.metrics, **compute_metrics(out.nav, out.trades, benchmark)}

    run_id = f"bt_{strategy_name}_{dt.datetime.now():%Y%m%d_%H%M%S}"
    run_dir = base.paths.runs / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    out.nav.write_parquet(run_dir / "nav.parquet")
    out.trades.write_parquet(run_dir / "trades.parquet")
    meta = {
        "run_id": run_id,
        "strategy": strategy_name,
        "start": str(start_d),
        "end": str(end_d),
        "git_sha": _git_sha(),
        "scores_path": str(scores_path) if scores_path else None,
        "config_hash": config_hash({**cfg_raw, "strategy": strategy_name}),
        "metrics": out.metrics,
        "skipped_orders": out.skipped[:50],
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str))


    basic_names = _stock_names()
    report_path = render_report(
        out.nav, out.trades, out.metrics,
        strategy_name=strategy_name, benchmarks=base.benchmarks,
        names=basic_names, out_path=run_dir / "report.html",
    )
    logger.info(f"report: {report_path}")
    for k in ("ann_return", "excess_ann_return", "sharpe", "max_drawdown", "annual_turnover"):
        if k in out.metrics:
            logger.info(f"  {k}: {out.metrics[k]:.3f}")
    return report_path


def _stock_names() -> dict[str, str]:

    from stock5.data.sync import scan_table

    basic = scan_table("stock_basic").select("ts_code", "name").collect()
    return dict(zip(basic["ts_code"].to_list(), basic["name"].to_list()))
