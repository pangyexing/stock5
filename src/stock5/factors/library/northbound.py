"""Northbound (沪深港通) holding factors. Data from 2020-01; unheld = 0."""

import datetime as dt

import numpy as np

from stock5.factors import ops
from stock5.factors.spec import register_factor

MS = dt.date(2020, 3, 1)


@register_factor("hk_ratio_lvl", "northbound", "北向持股比例", lookback=1, min_start=MS)
def hk_ratio_lvl(p):
    return p.matrix("hk_ratio")


@register_factor("hk_d5", "northbound", "北向持股5日变动", lookback=10, min_start=MS)
def hk_d5(p):
    return ops.ts_delta(p.matrix("hk_ratio"), 5)


@register_factor("hk_d20", "northbound", "北向持股20日变动", lookback=25, min_start=MS)
def hk_d20(p):
    return ops.ts_delta(p.matrix("hk_ratio"), 20)


@register_factor("hk_d60", "northbound", "北向持股60日变动", lookback=65, min_start=MS)
def hk_d60(p):
    return ops.ts_delta(p.matrix("hk_ratio"), 60)


@register_factor("hk_streak_20", "northbound", "北向连续增持强度（20日）", lookback=25, min_start=MS)
def hk_streak_20(p):
    d1 = ops.ts_delta(p.matrix("hk_ratio"), 1)
    pos = np.where(np.isnan(d1), np.nan, (d1 > 0).astype(np.float64))
    return ops.ts_mean(pos, 20)
