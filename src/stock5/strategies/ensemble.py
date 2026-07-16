"""Ensemble: core rotation + daily satellites under regime/drawdown governance.

Exposure is expressed through BREADTH: n_core = round(10 x exposure) full-size
positions (~7% of NAV each, always ≥ 1 lot buyable for a 250k account), never
through thinner slices. Core book refreshes weekly or when breadth changes;
satellites and stops act daily. This is THE production strategy."""

from __future__ import annotations

import datetime as dt

import polars as pl
from loguru import logger

from stock5.data import calendar
from stock5.risk import RiskEngine
from stock5.strategies.base import Strategy, StrategyContext, TargetWeight, register_strategy
from stock5.strategies.core_rotation import CoreRotation
from stock5.strategies.satellites import SAT_EXTRAS, SatDrift, SatLimitUp, SatNorthbound

N_CORE_FULL = 10
CORE_W = 0.0715           # per-name weight (~17.9k CNY on 250k) — integer-lot friendly
MIN_CORE = 3


@register_strategy
class Ensemble(Strategy):
    name = "ensemble"
    required_extras = SAT_EXTRAS

    # Satellites are OFF by default: standalone ablation (2020-2026) showed the current
    # entry/exit rules destroy value (-3.6%/yr, 2x turnover). They stay code-complete for
    # future research; enable only after each shows standalone edge in backtests.
    satellites_enabled = False

    def __init__(self, scores: pl.DataFrame | None = None):
        self.core = CoreRotation(scores)
        self.satellites = (
            [SatNorthbound(), SatLimitUp(), SatDrift()] if self.satellites_enabled else []
        )
        self._core_targets: list[TargetWeight] = []
        self._last_n_core = -1
        self._regime: dict[dt.date, float] = {}
        self._risk: RiskEngine | None = None
        from stock5.regime import load_regime

        for d, tier in load_regime().select("trade_date", "tier").iter_rows():
            self._regime[d] = tier

    def is_rebalance_day(self, date: dt.date, view) -> bool:
        return True  # daily: satellites + stops; core refreshed weekly / on breadth change

    def _industry_map(self) -> dict[str, str]:
        from stock5.data.sync import scan_table

        basic = scan_table("stock_basic").select("ts_code", "industry").collect()
        return dict(zip(basic["ts_code"].to_list(), basic["industry"].to_list()))

    def target_weights(self, ctx: StrategyContext) -> list[TargetWeight]:
        v = ctx.view
        if self._risk is None:
            self._risk = RiskEngine(self._industry_map())

        # Ablation (2020-2026): scaling exposure by regime tier reduced BOTH return and
        # Sharpe — the reversal-heavy alpha pays most in weak/choppy markets. Exposure is
        # therefore governed by the drawdown ladder/kill-switch only; the regime tier is
        # kept as market context (email) and as the gate for future satellites.
        tier = self._regime.get(v.date, 0.6)
        exposure, gov_notes = self._risk.daily_exposure(ctx.nav, 1.0)
        self.last_tier = tier
        n_core = 0 if exposure <= 0 else max(MIN_CORE, round(N_CORE_FULL * exposure))

        refresh = (
            calendar.is_last_trading_day_of_week(v.date)
            or n_core != self._last_n_core
            or not self._core_targets
        )
        if refresh:
            core_raw = self.core.target_weights(ctx, n=n_core, weight=CORE_W) if n_core else []
            self._core_targets = [
                TargetWeight(t.code, t.weight, t.reason_zh, "core") for t in core_raw
            ]
            self._last_n_core = n_core

        targets = list(self._core_targets)
        for sat in self.satellites:
            targets.extend(sat.targets(ctx))

        prices = {}
        for code in ctx.positions:
            j = v.code_pos.get(code)
            if j is not None:
                prices[code] = float(v._md.close_ffill[v.t, j])

        decision = self._risk.apply(targets, ctx.positions, prices, exposure)
        decision.violations_zh = gov_notes + decision.violations_zh
        for note in decision.violations_zh:
            logger.debug(f"{v.date} 风控: {note}")
        self.last_decision = decision
        return decision.targets
