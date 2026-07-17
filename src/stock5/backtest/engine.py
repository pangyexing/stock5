"""Backtest engine: daily settlement loop over MarketData with a Broker."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import numpy as np
import polars as pl
from loguru import logger

from stock5.backtest.broker_sim import Broker, Order
from stock5.config import BaseConfig, get_base_config
from stock5.data.hub import MarketData, load_market_data
from stock5.strategies.base import Strategy, StrategyContext, TargetWeight

REBALANCE_BAND = 0.25  # resize an existing holding only if off target by >25% (relative)


@dataclass
class BacktestConfig:
    start: dt.date
    end: dt.date
    initial_cash: float = 250_000.0
    slippage: float | None = None       # None -> from base config
    order_ttl: int = 5
    adv_cap_pct: float | None = 0.05    # max buy notional as share of 20d ADV


@dataclass
class BacktestOutput:
    nav: pl.DataFrame
    trades: pl.DataFrame
    skipped: list[str]
    config: BacktestConfig
    strategy_name: str
    metrics: dict = field(default_factory=dict)


def targets_to_orders(
    targets: list[TargetWeight],
    broker: Broker,
    md: MarketData,
    t: int,
    date: dt.date,
    strategy_name: str,
    ttl: int,
) -> list[Order]:
    """Diff target portfolio vs current holdings into next-day orders."""
    nav = broker.nav(md, t)
    target_map = {tw.code: tw for tw in targets}
    orders: list[Order] = []

    for code, pos in broker.positions.items():
        j = md.code_pos.get(code)
        px = md.close_ffill[t, j] if j is not None else pos.avg_cost
        cur_val = pos.qty * (px if not np.isnan(px) else pos.avg_cost)
        tw = target_map.get(code)
        if tw is None:
            orders.append(Order(code, "sell", date, strategy_name, "调出组合", qty=pos.qty, ttl=ttl))
        else:
            tgt_val = tw.weight * nav
            if cur_val > tgt_val * (1 + REBALANCE_BAND):
                excess = cur_val - tgt_val
                qty = int(excess / max(px, 1e-9) // 100) * 100
                if qty >= 100:
                    orders.append(Order(code, "sell", date, strategy_name, "减仓至目标", qty=qty, ttl=ttl))

    for tw in targets:
        pos = broker.positions.get(tw.code)
        tgt_val = tw.weight * nav
        if pos is None:
            orders.append(
                Order(tw.code, "buy", date, tw.strategy or strategy_name, tw.reason_zh,
                      value=tgt_val, ttl=ttl, gap_lo=tw.gap_lo, gap_hi=tw.gap_hi)
            )
        else:
            j = md.code_pos.get(tw.code)
            px = md.close_ffill[t, j] if j is not None else pos.avg_cost
            cur_val = pos.qty * (px if not np.isnan(px) else pos.avg_cost)
            if cur_val < tgt_val * (1 - REBALANCE_BAND):
                orders.append(
                    Order(tw.code, "buy", date, strategy_name, "加仓至目标", value=tgt_val - cur_val, ttl=ttl)
                )
    return orders


def run_backtest(
    cfg: BacktestConfig,
    strategy: Strategy,
    md: MarketData | None = None,
    base: BaseConfig | None = None,
) -> BacktestOutput:
    base = base or get_base_config()
    if md is None:
        extras = list(getattr(strategy, "required_extras", None) or [])
        if "open_times" not in extras:
            extras.append("open_times")  # board-opening fills in the broker
        md = load_market_data(cfg.start, cfg.end, cfg=base, extras=extras)
    slippage = cfg.slippage if cfg.slippage is not None else base.costs.slippage
    broker = Broker(
        cash=cfg.initial_cash, cost_cfg=base.costs, slippage=slippage,
        board_open=md.extras.get("open_times"), adv_cap_pct=cfg.adv_cap_pct,
    )

    start_t = next(i for i, d in enumerate(md.dates) if d >= cfg.start)
    nav_rows = []
    logger.info(f"backtest {strategy.name}: {md.dates[start_t]} → {md.dates[-1]}")

    for t in range(start_t, len(md.dates)):
        date = md.dates[t]
        broker.begin_day(md, t)
        broker.execute_pending(md, t)

        view = md.view_until(t)
        if strategy.is_rebalance_day(date, view):
            ctx = StrategyContext(view, dict(broker.positions), broker.nav(md, t), broker.cash)
            targets = strategy.target_weights(ctx)
            broker.cancel_all_pending(md, t)
            broker.submit(targets_to_orders(targets, broker, md, t, date, strategy.name, cfg.order_ttl))

        nav = broker.nav(md, t)
        nav_rows.append(
            {
                "trade_date": date,
                "nav": nav,
                "cash": broker.cash,
                "market_value": nav - broker.cash,
                "n_positions": len(broker.positions),
            }
        )

    nav_df = pl.DataFrame(nav_rows).join(md.benchmarks, on="trade_date", how="left")
    trades_df = pl.DataFrame(
        [
            {
                "date": tr.date, "code": tr.code, "side": tr.side, "qty": tr.qty,
                "price": round(tr.price, 3), "notional": round(tr.notional, 2),
                "fees": round(tr.fees, 2), "strategy": tr.strategy, "reason": tr.reason,
                "realized_pnl": round(tr.realized_pnl, 2),
            }
            for tr in broker.trades
        ]
    )
    if broker.skipped:
        logger.info(f"{len(broker.skipped)} orders skipped (lot > budget)")
    out = BacktestOutput(nav_df, trades_df, broker.skipped, cfg, strategy.name)
    out.metrics.update(_nonexec_metrics(broker.nonexec, cfg.initial_cash))
    if out.metrics["nonexec_events"]:
        logger.info(
            f"non-execution: {out.metrics['nonexec_events']:.0f} events "
            f"(expired buys {out.metrics['nonexec_expired_buys']:.0f}, "
            f"foregone ≈ {out.metrics['nonexec_foregone_pct']:+.2%} of initial NAV)"
        )
    return out


def _nonexec_metrics(events: list[dict], initial_cash: float) -> dict:
    """Aggregate the broker's blocked/expired order log into flat report metrics.
    foregone_ret is what the name did between the first limit block and order
    expiry — the return a filled order would have captured (buys only)."""
    exp_buys = [e for e in events if e["side"] == "buy" and "foregone_ret" in e]
    foregone_cny = sum(e["value"] * e["foregone_ret"] for e in exp_buys)
    return {
        "nonexec_events": float(len(events)),
        "nonexec_expired_buys": float(len(exp_buys)),
        "nonexec_adv_capped": float(sum(1 for e in events if e["reason"] == "adv_cap")),
        "nonexec_foregone_cny": round(foregone_cny, 0),
        "nonexec_foregone_pct": foregone_cny / initial_cash,
    }
