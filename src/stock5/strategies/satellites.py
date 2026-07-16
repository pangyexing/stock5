"""Satellite strategies (daily cadence, small books, own entries/exits):
  S1 sat_northbound — northbound accumulation
  S2 sat_limitup    — limit-up continuation with chip filter
  S3 sat_drift      — earnings-forecast surprise drift

Each returns its own target list; the Ensemble combines them under the regime
gate and RiskEngine. Required MarketData extras:
  hk_ratio, winner_rate, circ_mv, limit_status, open_times, limit_times,
  first_time_min, fc_mid_event, express_yoy_event
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import numpy as np

from stock5.strategies.base import StrategyContext, TargetWeight

SAT_EXTRAS = [
    "hk_ratio", "winner_rate", "circ_mv", "limit_status", "open_times",
    "limit_times", "first_time_min", "fc_mid_event", "express_yoy_event",
]


@dataclass
class SatBook:
    """Internal record of intended satellite holdings (code -> entry info)."""
    entries: dict[str, tuple[dt.date, float]] = field(default_factory=dict)  # code -> (date, ref_close)

    def sync_with_positions(self, positions: dict, strategy: str) -> None:
        # drop records whose position no longer exists (sold / never filled after 3d)
        for code in list(self.entries):
            if code not in positions:
                continue
        held = {c for c, p in positions.items() if p.strategy == strategy}
        for code in list(self.entries):
            if code not in held:
                del self.entries[code]


def _days_held(view, entry_date: dt.date) -> int:
    try:
        i = view.dates.index(entry_date)
    except ValueError:
        return 0
    return view.t - i


class SatNorthbound:
    name = "sat_northbound"
    max_pos, weight, stop = 2, 0.06, 0.08

    def __init__(self):
        self.book = SatBook()

    def targets(self, ctx: StrategyContext) -> list[TargetWeight]:
        v = ctx.view
        t = v.t
        if t < 25:
            return []
        self.book.sync_with_positions(ctx.positions, self.name)
        hk = v.extra("hk_ratio")
        close_hfq = v.close_hfq
        close = v.close
        out: list[TargetWeight] = []

        # exits: held >= 15d, 5d flow reversal, or stop (risk engine also guards)
        for code, (ed, ref) in list(self.book.entries.items()):
            j = v.code_pos.get(code)
            if j is None or code not in ctx.positions:
                if code not in ctx.positions and _days_held(v, ed) > 3:
                    del self.book.entries[code]  # order never filled
                continue
            held_days = _days_held(v, ed)
            d5 = hk[t, j] - hk[t - 5, j] if not np.isnan(hk[t, j]) else 0.0
            if held_days >= 15 or d5 < 0:
                del self.book.entries[code]
                continue
            out.append(TargetWeight(code, self.weight, "北向持仓维持", self.name))

        # entries
        slots = self.max_pos - len(out)
        if slots > 0:
            with np.errstate(all="ignore"):
                d20 = hk[t] - hk[t - 20]
                mom5 = close_hfq[t] / close_hfq[t - 5] - 1.0
                ma20 = np.nanmean(close_hfq[t - 19: t + 1], axis=0)
            elig = (
                (v.tradable[t] > 0)
                & (hk[t] >= 1.0)
                & (d20 >= 0.5)
                & (close_hfq[t] > ma20)
                & (mom5 < 0.08)
            )
            elig &= ~np.isin(np.arange(len(v.codes)),
                             [v.code_pos[c] for c in self.book.entries if c in v.code_pos])
            cand = np.argsort(-np.where(elig, d20, -np.inf))[:slots]
            for j in cand:
                if not elig[j]:
                    continue
                code = v.codes[j]
                if code in ctx.positions:
                    continue
                self.book.entries[code] = (v.date, close[t, j])
                out.append(TargetWeight(code, self.weight,
                                        f"北向20日增持{d20[j]:+.2f}pp", self.name))
        return out


class SatLimitUp:
    name = "sat_limitup"
    max_pos, weight, stop = 2, 0.05, 0.07

    def __init__(self):
        self.book = SatBook()

    def targets(self, ctx: StrategyContext) -> list[TargetWeight]:
        v = ctx.view
        t = v.t
        if t < 10:
            return []
        self.book.sync_with_positions(ctx.positions, self.name)
        close_hfq = v.close_hfq
        out: list[TargetWeight] = []

        # exits: close < MA5, day 5, (hard stop via risk engine)
        for code, (ed, ref) in list(self.book.entries.items()):
            j = v.code_pos.get(code)
            if j is None or code not in ctx.positions:
                if code not in ctx.positions and _days_held(v, ed) > 3:
                    del self.book.entries[code]
                continue
            with np.errstate(all="ignore"):
                ma5 = np.nanmean(close_hfq[t - 4: t + 1, j])
            if _days_held(v, ed) >= 5 or close_hfq[t, j] < ma5:
                del self.book.entries[code]
                continue
            out.append(TargetWeight(code, self.weight, "涨停接力持仓", self.name))

        slots = self.max_pos - len(out)
        if slots > 0:
            status = v.extra("limit_status")
            lt = v.extra("limit_times")
            ot = v.extra("open_times")
            ftm = v.extra("first_time_min")
            wr = v.extra("winner_rate")
            cmv = v.extra("circ_mv")  # 万元
            elig = (
                (v.tradable[t] > 0)
                & (status[t] == 1.0)                        # limit-up today (signal at close)
                & (np.nan_to_num(lt[t]) <= 2)               # at most 2 consecutive boards
                & ((np.nan_to_num(ftm[t]) > 600) | (np.nan_to_num(ot[t]) >= 1))  # buyable board
                & (np.nan_to_num(wr[t]) > 60)               # chip support
                & (cmv[t] >= 3e5) & (cmv[t] <= 3e6)         # 3–30 B CNY circ mv
            )
            score = np.where(elig, np.nan_to_num(wr[t]), -np.inf)
            cand = np.argsort(-score)[:slots]
            for j in cand:
                if not elig[j]:
                    continue
                code = v.codes[j]
                if code in ctx.positions or code in self.book.entries:
                    continue
                self.book.entries[code] = (v.date, v.close[t, j])
                out.append(
                    TargetWeight(code, self.weight,
                                 f"涨停接力（{int(np.nan_to_num(lt[t, j]))}板，获利盘{wr[t, j]:.0f}%）",
                                 self.name, gap_lo=-0.02, gap_hi=0.07)
                )
        return out


class SatDrift:
    name = "sat_drift"
    max_pos, weight, stop = 2, 0.06, 0.08

    def __init__(self):
        self.book = SatBook()

    def targets(self, ctx: StrategyContext) -> list[TargetWeight]:
        v = ctx.view
        t = v.t
        if t < 5:
            return []
        self.book.sync_with_positions(ctx.positions, self.name)
        out: list[TargetWeight] = []

        for code, (ed, ref) in list(self.book.entries.items()):
            if code not in ctx.positions:
                if _days_held(v, ed) > 3:
                    del self.book.entries[code]
                continue
            if _days_held(v, ed) >= 20:
                del self.book.entries[code]
                continue
            out.append(TargetWeight(code, self.weight, "业绩惊喜持仓", self.name))

        slots = self.max_pos - len(out)
        if slots > 0:
            fc = v.extra("fc_mid_event")
            ex = v.extra("express_yoy_event")
            sig = np.fmax(np.nan_to_num(fc[t], nan=-np.inf), np.nan_to_num(ex[t], nan=-np.inf))
            elig = (v.tradable[t] > 0) & np.isfinite(sig) & (sig >= 30.0)
            cand = np.argsort(-np.where(elig, sig, -np.inf))[:slots]
            for j in cand:
                if not elig[j]:
                    continue
                code = v.codes[j]
                if code in ctx.positions or code in self.book.entries:
                    continue
                self.book.entries[code] = (v.date, v.close[t, j])
                out.append(
                    TargetWeight(code, self.weight, f"业绩预告/快报超预期 {sig[j]:+.0f}%",
                                 self.name, gap_hi=0.09)
                )
        return out
