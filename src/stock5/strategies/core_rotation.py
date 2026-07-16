"""Core strategy: weekly rotation on walk-forward ML scores with buffer ranks.

Buy the top-N by model score; keep an existing holding as long as its rank
stays within HOLD_RANK. Decile analysis shows the top ~100 names carry nearly
identical per-name alpha, so a wide hold buffer cuts turnover (and its ~0.35%
round-trip cost) at negligible expected-return cost. Scores are smoothed over
5 days (as-of safe) to stabilize ranks."""

from __future__ import annotations

import datetime as dt

import polars as pl
from loguru import logger

from stock5.strategies.base import Strategy, StrategyContext, TargetWeight, register_strategy

N_POSITIONS = 10
HOLD_RANK = 50
SMOOTH_DAYS = 1   # no smoothing: dominant factors are fast reversal/liquidity; freshness wins
CASH_BUFFER = 0.05


@register_strategy
class CoreRotation(Strategy):
    name = "core_rotation"

    def __init__(self, scores: pl.DataFrame | None = None):
        if scores is None:
            from stock5.models.train import load_scores

            scores = load_scores()
        smoothed = (
            scores.sort("ts_code", "trade_date")
            .with_columns(
                score=pl.col("score").rolling_mean(SMOOTH_DAYS, min_samples=1).over("ts_code")
            )
        )
        # per-date rank maps (1 = best)
        self._by_date: dict[dt.date, pl.DataFrame] = {
            d[0]: g.sort("score", descending=True).with_row_index("rank", offset=1)
            for d, g in smoothed.partition_by("trade_date", as_dict=True).items()
        }
        logger.info(f"core_rotation: scores for {len(self._by_date)} dates")

    def target_weights(
        self, ctx: StrategyContext, n: int | None = None, weight: float | None = None
    ) -> list[TargetWeight]:
        """Book of `n` names (default N_POSITIONS) at `weight` each (default equal split)."""
        n = n or N_POSITIONS
        w = weight if weight is not None else (1.0 - CASH_BUFFER) / n
        v = ctx.view
        ranks = self._by_date.get(v.date)
        if ranks is None:
            held = [c for c, p in ctx.positions.items() if p.strategy == "core"]
            return [TargetWeight(c, w, "维持持仓（无评分）") for c in held[:n]]
        # tradability screen at decision time
        tradable = {v.codes[j] for j in range(len(v.codes)) if v.tradable[v.t, j] > 0}
        ranks = ranks.filter(pl.col("ts_code").is_in(tradable))
        rank_map = dict(zip(ranks["ts_code"].to_list(), ranks["rank"].to_list()))

        core_held = [c for c, p in ctx.positions.items() if p.strategy == "core"]
        held = sorted(
            (c for c in core_held if rank_map.get(c, 10 ** 9) <= HOLD_RANK),
            key=lambda c: rank_map[c],
        )[:n]
        n_new = n - len(held)
        buys = [
            c for c in ranks.head(n * 5)["ts_code"].to_list()
            if c not in ctx.positions
        ][:max(n_new, 0)]

        book = held + buys
        out = []
        for c in book:
            r = rank_map.get(c)
            tag = f"模型评分排名第{r}" if r else "维持持仓"
            out.append(TargetWeight(c, w, tag))
        return out
