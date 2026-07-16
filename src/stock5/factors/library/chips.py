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


@register_factor("chip_conc", "chips", "筹码集中度（分布宽度取负）", lookback=1, min_start=MS)
def chip_conc(p):
    width = p.matrix("cost_85pct") - p.matrix("cost_15pct")
    return -ops.div_protected(width, p.matrix("cost_50pct"))


@register_factor("close_vs_avgcost", "chips", "价格相对加权平均成本", lookback=1, min_start=MS)
def close_vs_avgcost(p):
    return ops.div_protected(p.matrix("close"), p.matrix("weight_avg")) - 1.0


@register_factor("his_high_gap", "chips", "价格相对历史最高", lookback=1, min_start=MS)
def his_high_gap(p):
    return ops.div_protected(p.matrix("close"), p.matrix("his_high")) - 1.0
