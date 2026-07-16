"""stock5 command-line interface."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import typer

from stock5.utils.log import setup_logging

app = typer.Typer(help="stock5 — A-share quantitative trading system", no_args_is_help=True)
db_app = typer.Typer(help="Database management")
app.add_typer(db_app, name="db")


@app.command()
def sync(
    full: bool = typer.Option(False, help="Full rebuild of the parquet lake"),
    only: list[str] = typer.Option(None, help="Sync only these tables"),
    check: bool = typer.Option(True, help="Run quality checks after sync"),
) -> None:
    """Sync PostgreSQL tables into the local parquet lake."""
    setup_logging("sync")
    from stock5.data import quality, sync as sync_mod

    sync_mod.sync_all(full=full, only=list(only) if only else None)
    if check and not only:
        results = quality.run_checks()
        if any(not r.ok for r in results):
            raise typer.Exit(code=1)


@db_app.command()
def migrate() -> None:
    """Apply pending SQL migrations (db/migrations/NNN_*.sql)."""
    setup_logging("migrate")
    from loguru import logger

    from stock5.config import PROJECT_ROOT
    from stock5.utils import db as dbu

    applied: set[int] = set()
    try:
        applied = {r[0] for r in dbu.fetch_all("SELECT version FROM q5_schema_version")}
    except Exception:
        pass  # first run: version table created by migration 001
    for path in sorted((PROJECT_ROOT / "db" / "migrations").glob("*.sql")):
        version = int(path.name.split("_")[0])
        if version in applied:
            continue
        logger.info(f"applying migration {path.name}")
        sql = path.read_text(encoding="utf-8")
        with dbu.pg_conn() as conn:
            conn.execute(sql)
            conn.execute(
                "INSERT INTO q5_schema_version (version) VALUES (%s) ON CONFLICT DO NOTHING",
                (version,),
            )
            conn.commit()
    logger.info("migrations up to date")


@app.command()
def backtest(
    config: Path = typer.Option(Path("configs/backtest.yaml"), help="Backtest config YAML"),
    strategy: str = typer.Option("naive_top10", help="Strategy name"),
    start: str = typer.Option(None, help="Override start date YYYY-MM-DD"),
    end: str = typer.Option(None, help="Override end date YYYY-MM-DD"),
) -> None:
    """Run a backtest and produce an HTML report."""
    setup_logging("backtest")
    from stock5.backtest.runner import run_from_cli

    run_from_cli(config, strategy, start, end)


@app.command("compute-factors")
def compute_factors(
    only: list[str] = typer.Option(None, help="Compute only these factors"),
    start: str = typer.Option(None, help="Start date YYYY-MM-DD"),
) -> None:
    """Compute factor values into data/factors/."""
    setup_logging("factors")
    from stock5.factors.compute import compute_all

    compute_all(only=list(only) if only else None, start=dt.date.fromisoformat(start) if start else None)


@app.command("eval-factor")
def eval_factor(
    name: str = typer.Argument(None, help="Factor name (omit with --all)"),
    all_: bool = typer.Option(False, "--all", help="Evaluate the whole zoo"),
) -> None:
    """Evaluate factor(s): IC/ICIR, quantile returns, decay; writes HTML report."""
    setup_logging("factors")
    from stock5.factors.evaluate import evaluate_cli

    evaluate_cli(name=name, all_=all_)


@app.command()
def train() -> None:
    """Walk-forward train the ranking model and register artifacts."""
    setup_logging("train")
    from stock5.models.train import walk_forward_train

    walk_forward_train()


@app.command()
def daily(
    date: str = typer.Option(None, help="As-of trade date YYYY-MM-DD (default: latest)"),
    dry_run: bool = typer.Option(False, help="Skip email sending and DB writes"),
) -> None:
    """Run the daily post-close live pipeline."""
    setup_logging("daily")
    from stock5.live.daily_job import run_daily

    run_daily(asof=dt.date.fromisoformat(date) if date else None, dry_run=dry_run)


@app.command()
def refit() -> None:
    """Monthly: refresh factor gate, retrain walk-forward, email report."""
    setup_logging("refit")
    from stock5.live.refit_job import run_refit

    run_refit()


@app.command()
def regime() -> None:
    """Recompute and store the market regime series."""
    setup_logging("regime")
    from stock5.regime import build_and_store

    build_and_store()


@app.command("confirm-fills")
def confirm_fills(
    date: str = typer.Option(None, help="Execution date YYYY-MM-DD (default: latest suggestions)"),
) -> None:
    """Interactively confirm yesterday's suggested orders as filled/rejected."""
    setup_logging("fills")
    from stock5.portfolio.tracker import confirm_fills_cli

    confirm_fills_cli(date=dt.date.fromisoformat(date) if date else None)


if __name__ == "__main__":
    app()
