"""Convert engine Orders into human-executable OrderSuggestion dicts."""

from __future__ import annotations

import datetime as dt

import numpy as np

from stock5.backtest.broker_sim import Order
from stock5.data.hub import MarketData

LIMIT_BAND = 0.02  # suggested limit-price band around last close


def to_suggestions(
    orders: list[Order], md: MarketData, t: int, exec_date: dt.date, run_id: str
) -> list[dict]:
    out = []
    for o in orders:
        j = md.code_pos.get(o.code)
        if j is None:
            continue
        ref = float(md.close_ffill[t, j])
        if np.isnan(ref) or ref <= 0:
            continue
        if o.side == "buy":
            lots = int((o.value or 0) / (100 * ref))
            if lots <= 0:
                continue
        else:
            lots = int((o.qty or 0) // 100)
            if lots <= 0:
                continue
        out.append({
            "trade_date": exec_date,
            "ts_code": o.code,
            "name": md.names.get(o.code, ""),
            "side": o.side,
            "lots": lots,
            "ref_price": round(ref, 2),
            "lo": round(ref * (1 - LIMIT_BAND), 2),
            "hi": round(ref * (1 + LIMIT_BAND), 2),
            "strategy": o.strategy,
            "reason_zh": o.reason,
            "run_id": run_id,
        })
    out.sort(key=lambda s: (s["side"] != "sell", -s["lots"] * s["ref_price"]))
    return out
