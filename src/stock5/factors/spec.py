"""Factor definition and registry."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import numpy as np

if TYPE_CHECKING:
    from stock5.factors.base_panel import FeaturePanel


@dataclass(frozen=True)
class FactorSpec:
    name: str
    category: str
    fn: Callable[["FeaturePanel"], np.ndarray]   # -> matrix aligned to panel dates x codes
    description_zh: str = ""
    lookback: int = 60
    neutralize: bool = True
    min_start: dt.date | None = None             # earliest date the inputs exist
    source: str = "seed"


FACTOR_REGISTRY: dict[str, FactorSpec] = {}


def register_factor(
    name: str,
    category: str,
    description_zh: str = "",
    lookback: int = 60,
    neutralize: bool = True,
    min_start: dt.date | None = None,
    source: str = "seed",
):
    def deco(fn: Callable) -> Callable:
        if name in FACTOR_REGISTRY:
            raise ValueError(f"duplicate factor name: {name}")
        FACTOR_REGISTRY[name] = FactorSpec(
            name=name, category=category, fn=fn, description_zh=description_zh,
            lookback=lookback, neutralize=neutralize, min_start=min_start, source=source,
        )
        return fn

    return deco


def load_library() -> dict[str, FactorSpec]:
    """Import all library modules so the registry is populated."""
    from stock5.factors.library import (  # noqa: F401
        chips, events, growth, holders, liquidity, misc, moneyflow, momentum,
        northbound, quality, reversal, valuation, volatility,
    )

    return FACTOR_REGISTRY
