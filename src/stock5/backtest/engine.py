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
        extras = getattr(strategy, "required_extras", None)
        md = load_market_data(cfg.start, cfg.end, cfg=base, extras=extras)
    slippage = cfg.slippage if cfg.slippage is not None else base.costs.slippage
    broker = Broker(cash=cfg.initial_cash, cost_cfg=base.costs, slippage=slippage)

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
            broker.cancel_all_pending()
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
    return BacktestOutput(nav_df, trades_df, broker.skipped, cfg, strategy.name)
