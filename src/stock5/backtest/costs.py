"""Date-aware A-share transaction costs."""

from __future__ import annotations

import datetime as dt

from stock5.config import CostConfig


def buy_fees(notional: float, date: dt.date, cfg: CostConfig) -> float:
    commission = max(notional * cfg.commission_rate, cfg.commission_min)
    transfer = notional * cfg.transfer_fee
    return commission + transfer


def sell_fees(notional: float, date: dt.date, cfg: CostConfig) -> float:
    commission = max(notional * cfg.commission_rate, cfg.commission_min)
    transfer = notional * cfg.transfer_fee
    switch = dt.date.fromisoformat(cfg.stamp_duty_switch)
    stamp_rate = cfg.stamp_duty_after if date >= switch else cfg.stamp_duty_before
    return commission + transfer + notional * stamp_rate
