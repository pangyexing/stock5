"""RiskEngine: exposure governance (regime tier x drawdown ladder x kill-switch)
plus per-target checks (stops, satellite gate/cap, single & industry caps).

Position sizing philosophy for a ~250k CNY account: exposure changes breadth
(number of full-size positions), never slice size — a thin slice can't buy one
lot of most stocks. Runs identically inside backtests and the live pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field

from stock5.strategies.base import TargetWeight

STOP_BY_STRATEGY = {"core": 0.15, "sat_northbound": 0.08, "sat_limitup": 0.07, "sat_drift": 0.08}
SINGLE_CAP = 0.15
INDUSTRY_CAP = 0.30
SATELLITE_CAP = 0.25
SATELLITE_MIN_EXPOSURE = 0.7
# Ladder thresholds sized to the strategy's ~25-30% historical DD: a tighter ladder
# (8/12/18) fired constantly and halved returns in ablation tests. This is a tail brake.
DD_LADDER = [(0.24, 0.3), (0.18, 0.5), (0.12, 0.7)]   # (drawdown, exposure cap)
KILL_DD = 0.30
KILL_COOLDOWN_DAYS = 40   # backtest auto-resume; live requires manual restart
RECOVERY_DAYS = 5         # days between re-raising the ladder cap one step


@dataclass
class RiskState:
    nav_peak: float = 0.0
    ladder_cap: float = 1.0
    days_since_change: int = 0
    killed_until: int = -1
    day_counter: int = 0


@dataclass
class RiskDecision:
    targets: list[TargetWeight]
    violations_zh: list[str] = field(default_factory=list)
    exposure: float = 1.0


class RiskEngine:
    def __init__(self, industry_of: dict[str, str] | None = None):
        self.industry_of = industry_of or {}
        self.state = RiskState()

    # ---------- daily exposure governance ----------

    def daily_exposure(self, nav: float, regime_tier: float) -> tuple[float, list[str]]:
        """Update drawdown ladder / kill-switch once per day; return allowed exposure."""
        s = self.state
        notes: list[str] = []
        s.day_counter += 1
        s.nav_peak = max(s.nav_peak, nav)
        dd = 1.0 - nav / s.nav_peak if s.nav_peak > 0 else 0.0

        if s.killed_until >= 0:
            if s.day_counter < s.killed_until:
                return 0.0, [f"风控熔断中（回撤曾达{KILL_DD:.0%}），剩余{s.killed_until - s.day_counter}日"]
            s.killed_until = -1
            s.ladder_cap = 0.3
            s.days_since_change = 0
            notes.append("熔断结束，以30%仓位上限恢复")

        if dd >= KILL_DD:
            s.killed_until = s.day_counter + KILL_COOLDOWN_DAYS
            notes.append(f"触发熔断：回撤{dd:.1%} ≥ {KILL_DD:.0%}，全部转现金")
            return 0.0, notes

        required = 1.0
        for th, cap in DD_LADDER:
            if dd >= th:
                required = cap
                break
        s.days_since_change += 1
        if required < s.ladder_cap:
            s.ladder_cap = required
            s.days_since_change = 0
            notes.append(f"回撤{dd:.1%}，仓位上限降至{required:.0%}")
        elif required > s.ladder_cap and s.days_since_change >= RECOVERY_DAYS:
            steps = [c for _, c in DD_LADDER] + [1.0]
            s.ladder_cap = min(c for c in steps if c > s.ladder_cap)
            s.days_since_change = 0
            notes.append(f"回撤修复，仓位上限提升至{s.ladder_cap:.0%}")
        return min(regime_tier, s.ladder_cap), notes

    # ---------- per-target checks (no exposure scaling here) ----------

    def apply(
        self,
        targets: list[TargetWeight],
        positions: dict,            # code -> Position
        prices: dict[str, float],
        exposure: float,
    ) -> RiskDecision:
        notes: list[str] = []

        # hard stops on held positions override any target
        stopped: set[str] = set()
        for code, pos in positions.items():
            px = prices.get(code)
            if px is None or pos.avg_cost <= 0:
                continue
            stop = STOP_BY_STRATEGY.get(pos.strategy, 0.15)
            if px <= pos.avg_cost * (1 - stop):
                stopped.add(code)
                notes.append(f"止损 {code}：现价较成本 -{(1 - px / pos.avg_cost):.1%}")
        targets = [t for t in targets if t.code not in stopped]

        # satellites gated by exposure + aggregate cap
        if exposure < SATELLITE_MIN_EXPOSURE:
            dropped = [t for t in targets if t.strategy != "core"]
            if dropped:
                notes.append(f"市场状态偏弱，卫星策略暂停（{len(dropped)}只）")
            targets = [t for t in targets if t.strategy == "core"]
        sat_w = sum(t.weight for t in targets if t.strategy != "core")
        if sat_w > SATELLITE_CAP:
            scale = SATELLITE_CAP / sat_w
            targets = [
                TargetWeight(t.code, t.weight * scale, t.reason_zh, t.strategy, t.gap_lo, t.gap_hi)
                if t.strategy != "core" else t
                for t in targets
            ]
            notes.append(f"卫星策略总仓位缩放至{SATELLITE_CAP:.0%}")

        # single-position cap
        targets = [
            TargetWeight(t.code, min(t.weight, SINGLE_CAP), t.reason_zh, t.strategy,
                         t.gap_lo, t.gap_hi)
            for t in targets
        ]

        # industry cap (greedy trim, lowest weights first)
        if self.industry_of:
            by_ind: dict[str, float] = {}
            for t in targets:
                ind = self.industry_of.get(t.code, "未知")
                by_ind[ind] = by_ind.get(ind, 0.0) + t.weight
            for ind, w in by_ind.items():
                if w > INDUSTRY_CAP:
                    members = sorted(
                        (t for t in targets if self.industry_of.get(t.code, "未知") == ind),
                        key=lambda t: t.weight,
                    )
                    excess = w - INDUSTRY_CAP
                    for t in members:
                        if excess <= 0:
                            break
                        cut = min(t.weight, excess)
                        t.weight -= cut
                        excess -= cut
                    notes.append(f"行业「{ind}」超{INDUSTRY_CAP:.0%}上限，已裁剪")
            targets = [t for t in targets if t.weight > 0.005]

        return RiskDecision(targets, notes, exposure)
