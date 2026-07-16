"""Strategy protocol. Strategies see only an as-of MarketView — no future rows."""

from __future__ import annotations

import datetime as dt
from abc import ABC, abstractmethod
from dataclasses import dataclass

from stock5.backtest.broker_sim import Position
from stock5.data import calendar
from stock5.data.hub import MarketView


@dataclass
class TargetWeight:
    code: str
    weight: float
    reason_zh: str = ""
    strategy: str = "core"
    gap_lo: float | None = None   # entry open-gap guard (satellites)
    gap_hi: float | None = None


@dataclass
class StrategyContext:
    view: MarketView
    positions: dict[str, Position]
    nav: float
    cash: float


class Strategy(ABC):
    name: str = "base"

    def is_rebalance_day(self, date: dt.date, view: MarketView) -> bool:
        """Default: weekly, on the last trading day of each ISO week."""
        return calendar.is_last_trading_day_of_week(date)

    @abstractmethod
    def target_weights(self, ctx: StrategyContext) -> list[TargetWeight]:
        """Full target portfolio for this strategy (weights of NAV)."""


_REGISTRY: dict[str, type[Strategy]] = {}


def register_strategy(cls: type[Strategy]) -> type[Strategy]:
    _REGISTRY[cls.name] = cls
    return cls


def get_strategy(name: str) -> Strategy:
    import stock5.strategies.naive_top10  # noqa: F401  (populate registry)

    for mod in ("core_rotation", "ensemble"):
        try:
            __import__(f"stock5.strategies.{mod}")
        except ImportError:
            pass
    if name not in _REGISTRY:
        raise KeyError(f"unknown strategy '{name}' (available: {sorted(_REGISTRY)})")
    return _REGISTRY[name]()
