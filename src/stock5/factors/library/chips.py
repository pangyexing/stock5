"""Chip-distribution (筹码) factors from cyq_perf. Data from 2018."""

import datetime as dt

from stock5.factors import ops
from stock5.factors.spec import register_factor

MS = dt.date(2018, 6, 1)


@register_factor("winner_rate_f", "chips", "获利盘比例", lookback=1, min_start=MS)
def winner_rate_f(p):
    return p.matrix("winner_rate")


@register_factor("winner_d5", "chips", "获利盘5日变动", lookback=10, min_start=MS)
def winner_d5(p):
    return ops.ts_delta(p.matrix("winner_rate"), 5)


@register_factor("chip_gap", "chips", "价格相对筹码中位成本", lookback=1, min_start=MS)
def chip_gap(p):
    return ops.div_protected(p.matrix("close"), p.matrix("cost_50pct")) - 1.0


@register_factor(
    "chip_conc", "chips", "筹码集中度（分布宽度取负）", lookback=1, min_start=MS,
    hypothesis="持仓成本分布窄=筹码换手充分、抛压一致性低，上行阻力小",
    data_sources=("cyq_perf.cost_15pct", "cyq_perf.cost_50pct", "cyq_perf.cost_85pct"),
    expected_horizon="10-20d",
    failure_conditions="高位集中=拥挤持仓反成风险；已被标记IC衰减（2026-07 consec_fail=1）",
)
def chip_conc(p):
    width = p.matrix("cost_85pct") - p.matrix("cost_15pct")
    return -ops.div_protected(width, p.matrix("cost_50pct"))


@register_factor("close_vs_avgcost", "chips", "价格相对加权平均成本", lookback=1, min_start=MS)
def close_vs_avgcost(p):
    return ops.div_protected(p.matrix("close"), p.matrix("weight_avg")) - 1.0


@register_factor("his_high_gap", "chips", "价格相对历史最高", lookback=1, min_start=MS)
def his_high_gap(p):
    return ops.div_protected(p.matrix("close"), p.matrix("his_high")) - 1.0


@register_factor("chip_conc_d20", "chips", "筹码集中度20日变化", lookback=25, min_start=MS)
def chip_conc_d20(p):
    width = p.matrix("cost_85pct") - p.matrix("cost_15pct")
    conc = -ops.div_protected(width, p.matrix("cost_50pct"))
    return ops.ts_delta(conc, 20)


@register_factor("winner_z_250", "chips", "获利盘相对自身1年Z（取负）", lookback=255, min_start=MS)
def winner_z_250(p):
    wr = p.matrix("winner_rate")
    z = ops.div_protected(wr - ops.ts_mean(wr, 250), ops.ts_std(wr, 250))
    return -z
