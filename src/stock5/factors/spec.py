"""Factor definition and registry.

Identity card (factor-innovation roadmap 1c): every NEW factor registration must
fill the four identity-card fields — `hypothesis` (economic mechanism, zh),
`data_sources` (lake tables/columns), `expected_horizon` (e.g. "10-20d"), and
`failure_conditions` (when the factor is expected to stop working, zh). They are
rendered in the factor dashboard and enforced for pinned production factors by
tests/unit/test_identity_cards.py. Pre-2026-07 zoo factors are being backfilled.
"""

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
    # --- identity card (mandatory for new registrations) ---
    hypothesis: str = ""                         # economic mechanism, zh
    data_sources: tuple[str, ...] = ()           # lake tables / columns used
    expected_horizon: str = ""                   # e.g. "1-5d", "10-20d", "1-3m"
    failure_conditions: str = ""                 # regimes/conditions where it should fail, zh

    @property
    def has_identity_card(self) -> bool:
        return bool(self.hypothesis and self.data_sources and self.expected_horizon
                    and self.failure_conditions)


FACTOR_REGISTRY: dict[str, FactorSpec] = {}


def register_factor(
    name: str,
    category: str,
    description_zh: str = "",
    lookback: int = 60,
    neutralize: bool = True,
    min_start: dt.date | None = None,
    source: str = "seed",
    hypothesis: str = "",
    data_sources: tuple[str, ...] = (),
    expected_horizon: str = "",
    failure_conditions: str = "",
):
    def deco(fn: Callable) -> Callable:
        if name in FACTOR_REGISTRY:
            raise ValueError(f"duplicate factor name: {name}")
        FACTOR_REGISTRY[name] = FactorSpec(
            name=name, category=category, fn=fn, description_zh=description_zh,
            lookback=lookback, neutralize=neutralize, min_start=min_start, source=source,
            hypothesis=hypothesis, data_sources=tuple(data_sources),
            expected_horizon=expected_horizon, failure_conditions=failure_conditions,
        )
        return fn

    return deco


def load_library() -> dict[str, FactorSpec]:
    """Import all library modules so the registry is populated."""
    from stock5.factors.library import (  # noqa: F401
        analyst, chips, credibility, events, graph, growth, holders, liquidity,
        misc, moneyflow, momentum, northbound, quality, reversal, valuation,
        volatility,
    )

    return FACTOR_REGISTRY
