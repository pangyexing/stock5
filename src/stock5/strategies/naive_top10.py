"""M1 thin-slice strategy: weekly equal-weight top-10 by 60-day momentum.

Deliberately simple — exists to validate the full pipeline. Superseded by
core_rotation (ML scores + buffer ranks) in M3."""

from __future__ import annotations

import numpy as np

from stock5.strategies.base import Strategy, StrategyContext, TargetWeight, register_strategy

N_POSITIONS = 10
CASH_BUFFER = 0.05
LOOKBACK = 60


@register_strategy
class NaiveTop10(Strategy):
    name = "naive_top10"

    def target_weights(self, ctx: StrategyContext) -> list[TargetWeight]:
        v = ctx.view
        t = v.t
        if t < LOOKBACK:
            return []
        hfq = v.close_hfq
        mom = hfq[t] / hfq[t - LOOKBACK] - 1.0
        eligible = v.tradable[t] & ~np.isnan(mom)
        mom = np.where(eligible, mom, -np.inf)
        top = np.argsort(-mom)[:N_POSITIONS]
        w = (1.0 - CASH_BUFFER) / N_POSITIONS
        return [
            TargetWeight(v.codes[j], w, f"60日动量 {mom[j]:+.1%}，排名第{i + 1}")
            for i, j in enumerate(top)
            if np.isfinite(mom[j])
        ]
