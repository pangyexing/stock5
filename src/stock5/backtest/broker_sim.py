"""Broker simulator: portfolio state + A-share fill mechanics.

Enforces: T+1 (separate sellable quantity), price-limit no-fills (one-word
boards), suspension carry, 100-share lots, date-aware fees, corporate actions
(bonus shares + cash dividends from the dividend table, with an NAV-continuity
residual adjustment for anything else, e.g. rights issues)."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import numpy as np
from loguru import logger

from stock5.backtest.costs import buy_fees, sell_fees
from stock5.config import CostConfig
from stock5.data.hub import MarketData

LOT = 100
EPS = 1e-9


@dataclass
class Position:
    code: str
    qty: int
    sellable: int
    avg_cost: float
    opened_on: dt.date
    strategy: str = "core"


@dataclass
class Order:
    code: str
    side: str                       # "buy" | "sell"
    decision_date: dt.date
    strategy: str = "core"
    reason: str = ""
    qty: int | None = None          # sells: shares
    value: float | None = None      # buys: target notional CNY
    ttl: int = 5                    # remaining trading days to attempt
    gap_lo: float | None = None     # cancel buy if open gap (vs pre_close) below this
    gap_hi: float | None = None     # cancel buy if open gap above this


@dataclass
class Trade:
    date: dt.date
    code: str
    side: str
    qty: int
    price: float
    notional: float
    fees: float
    strategy: str
    reason: str
    realized_pnl: float = 0.0


@dataclass
class Broker:
    cash: float
    cost_cfg: CostConfig
    slippage: float
    positions: dict[str, Position] = field(default_factory=dict)
    pending: list[Order] = field(default_factory=list)
    trades: list[Trade] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)

    # ---------- daily lifecycle ----------

    def begin_day(self, md: MarketData, t: int) -> None:
        date = md.dates[t]
        self._apply_corporate_actions(md, t, date)
        for pos in self.positions.values():
            pos.sellable = pos.qty  # shares held overnight become sellable (T+1)

    def _apply_corporate_actions(self, md: MarketData, t: int, date: dt.date) -> None:
        if t == 0:
            return
        events = {c: (sd, cd) for c, sd, cd in md.dividends.get(date, [])}
        for code, pos in list(self.positions.items()):
            j = md.code_pos.get(code)
            if j is None:
                continue
            prev_close = md.close_ffill[t - 1, j]
            actual_pre = md.pre_close[t, j]
            if np.isnan(prev_close):
                continue
            qty_old = pos.qty
            v_before = qty_old * prev_close
            cash_div_total = 0.0
            if code in events:
                sd, cd = events[code]
                bonus = int(qty_old * sd)
                cash_div_total = qty_old * cd
                pos.qty += bonus
                pos.sellable += bonus
                self.cash += cash_div_total
                basis = max(pos.avg_cost * qty_old - cash_div_total, 0.0)
                pos.avg_cost = basis / pos.qty if pos.qty else 0.0
            if not np.isnan(actual_pre):
                v_after = pos.qty * actual_pre
                resid = v_before - cash_div_total - v_after
                if abs(resid) > 0.005 * max(v_before, 1.0):
                    self.cash += resid
                    logger.debug(f"{date} {code}: corporate-action residual adj {resid:+.2f} CNY")

    def execute_pending(self, md: MarketData, t: int) -> None:
        """Fill pending orders at today's open. Sells first (frees cash)."""
        date = md.dates[t]
        still_pending: list[Order] = []
        orders = sorted(self.pending, key=lambda o: 0 if o.side == "sell" else 1)
        for order in orders:
            assert order.decision_date < date, "lookahead: order filled on its decision date"
            filled = self._try_fill(order, md, t, date)
            if not filled:
                order.ttl -= 1
                if order.ttl > 0:
                    still_pending.append(order)
                else:
                    logger.debug(f"{date} {order.code} {order.side}: order expired unfilled")
        self.pending = still_pending

    def _try_fill(self, order: Order, md: MarketData, t: int, date: dt.date) -> bool:
        j = md.code_pos.get(order.code)
        if j is None:
            return True  # unknown code: drop silently
        open_px = md.open[t, j]
        if np.isnan(open_px):
            return False  # suspended / no trading today, retry
        up, dn = md.up_limit[t, j], md.down_limit[t, j]

        if order.side == "buy":
            if order.gap_lo is not None or order.gap_hi is not None:
                pre = md.pre_close[t, j]
                gap = open_px / pre - 1.0 if pre and not np.isnan(pre) else 0.0
                if (order.gap_lo is not None and gap < order.gap_lo) or (
                    order.gap_hi is not None and gap > order.gap_hi
                ):
                    return True  # entry condition broken: cancel, don't chase
            if not np.isnan(up) and open_px >= up - EPS:
                return False  # opens at limit-up: unbuyable (one-word board), retry
            fill_px = open_px * (1 + self.slippage)
            if not np.isnan(up):
                fill_px = min(fill_px, up)
            lots = int(min(order.value, self.cash) // (LOT * fill_px))
            if lots <= 0:
                self.skipped.append(f"{date} {order.code}: 1 lot > budget (price {fill_px:.2f})")
                return True  # can't ever afford: drop
            qty = lots * LOT
            notional = qty * fill_px
            fees = buy_fees(notional, date, self.cost_cfg)
            while lots > 0 and notional + fees > self.cash + EPS:
                lots -= 1
                qty = lots * LOT
                notional = qty * fill_px
                fees = buy_fees(notional, date, self.cost_cfg)
            if lots <= 0:
                return True
            self.cash -= notional + fees
            pos = self.positions.get(order.code)
            if pos is None:
                self.positions[order.code] = Position(
                    order.code, qty, 0, (notional + fees) / qty, date, order.strategy
                )
            else:
                basis = pos.avg_cost * pos.qty + notional + fees
                pos.qty += qty
                pos.avg_cost = basis / pos.qty
            self.trades.append(
                Trade(date, order.code, "buy", qty, fill_px, notional, fees, order.strategy, order.reason)
            )
            return True

        # sell
        pos = self.positions.get(order.code)
        if pos is None or pos.qty == 0:
            return True
        if not np.isnan(dn) and open_px <= dn + EPS:
            return False  # opens at limit-down: unsellable, retry
        qty = min(order.qty or pos.qty, pos.sellable)
        if qty <= 0:
            return False  # T+1: nothing sellable yet, retry tomorrow
        fill_px = open_px * (1 - self.slippage)
        if not np.isnan(dn):
            fill_px = max(fill_px, dn)
        notional = qty * fill_px
        fees = sell_fees(notional, date, self.cost_cfg)
        realized = (fill_px - pos.avg_cost) * qty - fees
        self.cash += notional - fees
        pos.qty -= qty
        pos.sellable -= qty
        if pos.qty == 0:
            del self.positions[order.code]
        self.trades.append(
            Trade(date, order.code, "sell", qty, fill_px, notional, fees, order.strategy,
                  order.reason, realized)
        )
        return True

    # ---------- valuation ----------

    def market_value(self, md: MarketData, t: int) -> float:
        mv = 0.0
        for code, pos in self.positions.items():
            j = md.code_pos.get(code)
            px = md.close_ffill[t, j] if j is not None else pos.avg_cost
            if np.isnan(px):
                px = pos.avg_cost
            mv += pos.qty * px
        return mv

    def nav(self, md: MarketData, t: int) -> float:
        return self.cash + self.market_value(md, t)

    def submit(self, orders: list[Order]) -> None:
        self.pending.extend(orders)

    def cancel_all_pending(self) -> None:
        self.pending.clear()
