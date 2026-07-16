"""Model-portfolio state: positions & NAV in q5_* tables, fill confirmation CLI.

State model: q5_position holds a full snapshot per as_of date; the latest
snapshot is the current book. Cash is carried in q5_nav_daily."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import typer
from loguru import logger

from stock5.backtest.costs import buy_fees, sell_fees
from stock5.config import get_base_config
from stock5.utils import db

INITIAL_CASH = 250_000.0


@dataclass
class LivePosition:
    ts_code: str
    strategy: str
    qty: int
    sellable_qty: int
    avg_cost: float
    opened_on: dt.date


def latest_snapshot() -> tuple[dt.date | None, dict[str, LivePosition], float]:
    """-> (as_of, positions, cash)."""
    rows = db.fetch_all(
        "SELECT as_of, ts_code, strategy, qty, sellable_qty, avg_cost, opened_on "
        "FROM q5_position WHERE as_of = (SELECT max(as_of) FROM q5_position)"
    )
    cash_rows = db.fetch_all(
        "SELECT cash FROM q5_nav_daily ORDER BY trade_date DESC LIMIT 1"
    )
    cash = float(cash_rows[0][0]) if cash_rows else INITIAL_CASH
    if not rows:
        return None, {}, cash
    as_of = rows[0][0]
    positions = {
        r[1]: LivePosition(r[1], r[2], r[3], r[4], float(r[5]), r[6]) for r in rows
    }
    return as_of, positions, cash


def save_snapshot(as_of: dt.date, positions: dict[str, LivePosition]) -> None:
    db.execute("DELETE FROM q5_position WHERE as_of = %s", (as_of,))
    rows = [
        (as_of, p.ts_code, p.strategy, p.qty, p.sellable_qty, p.avg_cost, p.opened_on)
        for p in positions.values()
    ]
    db.executemany(
        "INSERT INTO q5_position (as_of, ts_code, strategy, qty, sellable_qty, avg_cost, opened_on) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s)",
        rows,
    )


def mark_nav(
    trade_date: dt.date, positions: dict[str, LivePosition], cash: float,
    prices: dict[str, float], regime_tier: float, run_id: str,
    benchmarks: dict[str, float],
) -> tuple[float, float]:
    mv = sum(p.qty * prices.get(p.ts_code, p.avg_cost) for p in positions.values())
    nav = cash + mv
    peak_rows = db.fetch_all("SELECT max(nav) FROM q5_nav_daily")
    peak = max(float(peak_rows[0][0]) if peak_rows and peak_rows[0][0] else nav, nav)
    dd = nav / peak - 1.0
    db.execute(
        """
        INSERT INTO q5_nav_daily
          (trade_date, nav, cash, market_value, exposure, regime_tier, bench_300, bench_500, drawdown, run_id)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (trade_date) DO UPDATE SET nav = EXCLUDED.nav, cash = EXCLUDED.cash,
          market_value = EXCLUDED.market_value, exposure = EXCLUDED.exposure,
          regime_tier = EXCLUDED.regime_tier, drawdown = EXCLUDED.drawdown, run_id = EXCLUDED.run_id
        """,
        (trade_date, nav, cash, mv, mv / nav if nav else 0.0, regime_tier,
         benchmarks.get("000300.SH"), benchmarks.get("000905.SH"), dd, run_id),
    )
    return nav, dd


def confirm_fills_cli(date: dt.date | None = None) -> None:
    """Interactively confirm suggested orders as filled / partially filled / rejected,
    then roll the position snapshot and cash forward."""

    if date is None:
        rows = db.fetch_all(
            "SELECT max(trade_date) FROM q5_order_suggestion WHERE status = 'suggested'"
        )
        date = rows[0][0]
        if date is None:
            logger.info("no suggested orders pending confirmation")
            return
    orders = db.fetch_all(
        "SELECT id, ts_code, name, side, lots, ref_price, strategy, reason_zh "
        "FROM q5_order_suggestion WHERE trade_date = %s AND status = 'suggested' ORDER BY side",
        (date,),
    )
    if not orders:
        logger.info(f"no suggested orders on {date}")
        return
    as_of, positions, cash = latest_snapshot()
    cost_cfg = get_base_config().costs

    typer.echo(f"确认 {date} 的 {len(orders)} 笔委托（回车=按参考价成交，0=未成交，或输入实际价格）")
    for oid, code, name, side, lots, ref_price, strategy, reason in orders:
        label = "买入" if side == "buy" else "卖出"
        raw = typer.prompt(f"{label} {code} {name} {lots}手 @ {ref_price:.2f}", default="")
        if raw.strip() == "0":
            db.execute("UPDATE q5_order_suggestion SET status='rejected' WHERE id=%s", (oid,))
            continue
        px = float(raw) if raw.strip() else float(ref_price)
        qty = lots * 100
        notional = qty * px
        if side == "buy":
            fees = buy_fees(notional, date, cost_cfg)
            cash -= notional + fees
            pos = positions.get(code)
            if pos is None:
                positions[code] = LivePosition(code, strategy or "core", qty, 0,
                                               (notional + fees) / qty, date)
            else:
                basis = pos.avg_cost * pos.qty + notional + fees
                pos.qty += qty
                pos.avg_cost = basis / pos.qty
        else:
            fees = sell_fees(notional, date, cost_cfg)
            cash += notional - fees
            pos = positions.get(code)
            if pos:
                pos.qty -= min(qty, pos.qty)
                pos.sellable_qty = max(pos.qty, 0)
                if pos.qty <= 0:
                    del positions[code]
        db.execute(
            "UPDATE q5_order_suggestion SET status='confirmed', fill_price=%s, fill_qty=%s WHERE id=%s",
            (px, qty, oid),
        )
    # T+1: everything held after confirmation that was bought before today is sellable
    for p in positions.values():
        p.sellable_qty = p.qty if p.opened_on < date else max(p.qty - 0, 0) if p.opened_on != date else 0
        if p.opened_on == date:
            p.sellable_qty = 0
        else:
            p.sellable_qty = p.qty
    save_snapshot(date, positions)
    db.execute(
        "UPDATE q5_nav_daily SET cash = %s WHERE trade_date = (SELECT max(trade_date) FROM q5_nav_daily)",
        (cash,),
    )
    logger.info(f"snapshot {date}: {len(positions)} positions, cash {cash:,.0f}")
