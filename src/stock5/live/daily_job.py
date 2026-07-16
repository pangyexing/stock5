"""Daily post-close pipeline:
sync -> freshness gate -> factors -> regime -> score -> ensemble targets ->
order suggestions -> persist -> Chinese email. Fails loudly via alert email."""

from __future__ import annotations

import datetime as dt
import json

import numpy as np
import polars as pl
from loguru import logger

from stock5.config import get_base_config
from stock5.data import calendar
from stock5.utils import db


def _run_log(run_id: str, status: str, run_date: dt.date, error: str | None = None,
             detail: dict | None = None) -> None:
    db.execute(
        """
        INSERT INTO q5_run_log (run_id, run_type, run_date, status, error, detail, finished_at)
        VALUES (%s, 'daily', %s, %s, %s, %s, CASE WHEN %s != 'running' THEN now() END)
        ON CONFLICT (run_id) DO UPDATE SET status = EXCLUDED.status, error = EXCLUDED.error,
            detail = EXCLUDED.detail, finished_at = EXCLUDED.finished_at
        """,
        (run_id, run_date, status, error, json.dumps(detail or {}, default=str), status),
    )


def _score_today(asof: dt.date) -> pl.DataFrame:
    """Score today's cross-section with the freshest refit; the previous month's
    refit breaks score ties at epsilon weight. Composition lives in
    models/scoring.py — shared with walk-forward training so the two never drift."""
    from stock5.factors.compute import load_factor
    from stock5.models.registry import load_model
    from stock5.models.scoring import compose_scores
    from stock5.models.train import scores_path

    rows = db.fetch_all(
        "SELECT model_id FROM q5_model_registry ORDER BY train_end DESC, created_at DESC LIMIT 2"
    )
    if not rows:
        raise RuntimeError("no model in registry — run `stock5 train` first")
    model_ids = [r[0] for r in rows]
    boosters, features = load_model(model_ids[0])

    df = None
    for name in features:
        fac = load_factor(name, std=True).filter(pl.col("trade_date") == asof).rename({"value": name})
        df = fac if df is None else df.join(fac, on=["trade_date", "ts_code"], how="full", coalesce=True)
    if df is None or df.is_empty():
        raise RuntimeError(f"no factor values for {asof} — factor computation incomplete?")
    X = df.select(features).to_numpy()
    prev_boosters = load_model(model_ids[1])[0] if len(model_ids) >= 2 else None
    pred = compose_scores(boosters, X, prev_boosters=prev_boosters)
    scored = df.select("trade_date", "ts_code").with_columns(
        score=pl.Series(pred.astype(np.float32)), model_id=pl.lit(model_ids[0])
    )
    store = pl.read_parquet(scores_path()).filter(pl.col("trade_date") != asof)
    pl.concat([store, scored]).write_parquet(scores_path(), compression="zstd")
    return scored.sort("score", descending=True)


def run_daily(asof: dt.date | None = None, dry_run: bool = False) -> None:
    from stock5.live.alerts import alert_failure

    run_id = f"daily_{dt.datetime.now():%Y%m%d_%H%M%S}"
    try:
        _run_daily_inner(run_id, asof, dry_run)
    except Exception as e:
        logger.exception("daily job failed")
        try:
            _run_log(run_id, "failed", asof or dt.date.today(), error=str(e))
        except Exception:
            pass
        if not dry_run:
            alert_failure("每日任务", e)
        raise


def _run_daily_inner(run_id: str, asof: dt.date | None, dry_run: bool) -> None:
    from stock5.data import quality
    from stock5.data.hub import load_market_data
    from stock5.data.sync import scan_table, sync_all
    from stock5.factors.compute import compute_all
    from stock5.portfolio import tracker
    from stock5.portfolio.orders import to_suggestions
    from stock5.regime import build_and_store as build_regime
    from stock5.report.daily_email import send_email
    from stock5.backtest.broker_sim import Broker, Position
    from stock5.backtest.engine import targets_to_orders
    from stock5.strategies.base import StrategyContext, get_strategy

    base = get_base_config()

    # 1. sync + freshness gate
    if not dry_run:
        sync_all()
    asof = asof or calendar.latest_trading_day()
    ok, msg = quality.freshness_gate(asof)
    if not ok:
        raise RuntimeError(f"数据未更新：{msg}")
    _run_log(run_id, "running", asof)

    # 2. factors + labels + regime (full nightly recompute — deterministic)
    if not dry_run:
        compute_all()
    regime_df = build_regime()
    regime_row = regime_df.filter(pl.col("trade_date") == asof)
    regime = regime_row.to_dicts()[0] if len(regime_row) else {"tier": 0.7, "score": 0.5}

    # 3. score cross-section with latest model
    scored = _score_today(asof)

    # 4. build market view + current book, run ensemble
    as_of_snap, live_positions, cash = tracker.latest_snapshot()
    ens = get_strategy("ensemble")
    md = load_market_data(asof - dt.timedelta(days=400), asof, extras=ens.required_extras)
    t = md.date_pos[asof]
    positions = {
        c: Position(c, p.qty, p.sellable_qty, p.avg_cost, p.opened_on, p.strategy)
        for c, p in live_positions.items()
    }
    prices = {c: float(md.close_ffill[t, md.code_pos[c]]) for c in positions if c in md.code_pos}
    nav = cash + sum(p.qty * prices.get(c, p.avg_cost) for c, p in positions.items())

    ctx = StrategyContext(md.view_until(t), positions, nav, cash)
    targets = ens.target_weights(ctx)

    # 5. diff into orders
    shim = Broker(cash=cash, cost_cfg=base.costs, slippage=base.costs.slippage)
    shim.positions = positions
    orders = targets_to_orders(targets, shim, md, t, asof, "ensemble", ttl=3)
    exec_date = calendar.next_trading_day_estimate(asof)
    suggestions = to_suggestions(orders, md, t, exec_date, run_id)

    # 6. persist
    if not dry_run:
        db.execute("DELETE FROM q5_target_portfolio WHERE trade_date = %s", (asof,))
        db.executemany(
            "INSERT INTO q5_target_portfolio (trade_date, strategy, ts_code, weight, reason_zh, run_id) "
            "VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
            [(asof, tw.strategy, tw.code, tw.weight, tw.reason_zh, run_id) for tw in targets],
        )
        db.execute("DELETE FROM q5_order_suggestion WHERE trade_date = %s AND status = 'suggested'",
                   (exec_date,))
        db.executemany(
            """INSERT INTO q5_order_suggestion
               (trade_date, ts_code, name, side, lots, ref_price, limit_price_lo, limit_price_hi,
                strategy, reason_zh, run_id)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING""",
            [(s["trade_date"], s["ts_code"], s["name"], s["side"], s["lots"], s["ref_price"],
              s["lo"], s["hi"], s["strategy"], s["reason_zh"], run_id) for s in suggestions],
        )
        top20 = scored.head(20)
        db.executemany(
            "INSERT INTO q5_signal (trade_date, ts_code, model_id, score, rank, regime_tier, run_id) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
            [(asof, r["ts_code"], r["model_id"], float(r["score"]), i + 1,
              regime.get("tier"), run_id) for i, r in enumerate(top20.iter_rows(named=True))],
        )
        bench = {}
        for b in base.benchmarks:
            row = (scan_table("index_daily")
                   .filter(pl.col("ts_code") == b, pl.col("trade_date") == asof)
                   .select("close").collect())
            bench[b] = float(row.item()) if len(row) else None
        tracker.mark_nav(asof, live_positions, cash, prices, regime.get("tier", 0.7), run_id, bench)

    # 7. email
    email_html = _build_email(asof, nav, cash, regime, suggestions, positions, prices,
                              scored, md, ens)
    if dry_run:
        out = base.paths.reports / f"daily_email_{asof}.html"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(email_html, encoding="utf-8")
        logger.info(f"[dry-run] email preview -> {out}")
    else:
        send_email(f"[stock5] {asof} 交易指令与组合报告", email_html)
        _run_log(run_id, "success", asof,
                 detail={"orders": len(suggestions), "nav": nav, "tier": regime.get("tier")})
    logger.info(f"daily job done: nav={nav:,.0f}, {len(suggestions)} orders, tier={regime.get('tier')}")


def _build_email(asof, nav, cash, regime, suggestions, positions, prices, scored, md, ens):
    from stock5.models.explain import top_reasons
    from stock5.models.registry import latest_model_id
    from stock5.factors.compute import load_factor
    from stock5.report.daily_email import render_daily_email

    # returns
    nav_rows = db.fetch_all(
        "SELECT trade_date, nav FROM q5_nav_daily ORDER BY trade_date DESC LIMIT 260"
    )
    ret_1d = ret_ytd = None
    if len(nav_rows) >= 1 and nav_rows[0][1]:
        prev = nav_rows[0][1] if nav_rows[0][0] < asof else (nav_rows[1][1] if len(nav_rows) > 1 else None)
        if prev:
            ret_1d = nav / float(prev) - 1.0
        year_rows = [r for r in nav_rows if r[0].year < asof.year]
        if year_rows:
            ret_ytd = nav / float(year_rows[0][1]) - 1.0
    md.date_pos[asof]
    b300 = md.benchmarks.filter(pl.col("trade_date") == asof)
    bench_1d = None
    if len(b300) and "000300.SH" in b300.columns:
        prev_b = md.benchmarks.filter(pl.col("trade_date") < asof).tail(1)
        if len(prev_b):
            bench_1d = float(b300["000300.SH"][0]) / float(prev_b["000300.SH"][0]) - 1.0

    pos_rows = []
    for c, p in positions.items():
        px = prices.get(c, p.avg_cost)
        from stock5.risk import STOP_BY_STRATEGY

        stop = STOP_BY_STRATEGY.get(p.strategy, 0.15)
        pos_rows.append({
            "ts_code": c, "name": md.names.get(c, ""), "qty": p.qty, "avg_cost": p.avg_cost,
            "price": px, "pnl_pct": px / p.avg_cost - 1 if p.avg_cost else 0.0,
            "days": (asof - p.opened_on).days, "stop_price": p.avg_cost * (1 - stop),
        })

    # top-10 with SHAP reasons
    model_id = latest_model_id()
    top10 = scored.head(10)
    reasons_map: dict[str, list[str]] = {}
    try:
        from stock5.models.registry import load_model

        _, features = load_model(model_id)
        rows = None
        for name in features:
            fac = (load_factor(name, std=True)
                   .filter(pl.col("trade_date") == asof,
                           pl.col("ts_code").is_in(top10["ts_code"].to_list()))
                   .rename({"value": name}))
            rows = fac if rows is None else rows.join(fac, on=["trade_date", "ts_code"],
                                                      how="full", coalesce=True)
        reasons_map = top_reasons(model_id, rows, rows["ts_code"].to_list())
    except Exception as e:
        logger.warning(f"SHAP reasons unavailable: {e}")

    top_scores = [
        {"ts_code": r["ts_code"], "name": md.names.get(r["ts_code"], ""), "rank": i + 1,
         "reasons": reasons_map.get(r["ts_code"], [])}
        for i, r in enumerate(top10.iter_rows(named=True))
    ]
    warnings = list(getattr(getattr(ens, "last_decision", None), "violations_zh", []))
    return render_daily_email(
        date=asof, nav=nav, ret_1d=ret_1d, ret_ytd=ret_ytd, bench_ret_1d=bench_1d,
        cash=cash, regime=regime, orders=suggestions, positions=pos_rows,
        top_scores=top_scores, warnings=warnings,
    )
