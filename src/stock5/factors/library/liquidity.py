"""Liquidity factors (A-share illiquidity premium: low turnover outperforms)."""

import numpy as np

from stock5.factors import ops
from stock5.factors.spec import register_factor


@register_factor("turn_20", "liquidity", "20日平均自由流通换手率（取负）", lookback=25)
def turn_20(p):
    return -ops.ts_mean(p.matrix("turnover_rate_f"), 20)


@register_factor("turn_bias", "liquidity", "换手率短长期比（取负）", lookback=125)
def turn_bias(p):
    to = p.matrix("turnover_rate_f")
    return -(ops.div_protected(ops.ts_mean(to, 20), ops.ts_mean(to, 120)) - 1.0)


@register_factor("amihud_20", "liquidity", "Amihud非流动性（20日）", lookback=25)
def amihud_20(p):
    illiq = ops.div_protected(np.abs(p.matrix("ret_1")), p.matrix("amount"))
    return ops.ts_mean(illiq, 20) * 1e6


@register_factor("ln_amount_20", "liquidity", "20日成交额对数（取负）", lookback=25)
def ln_amount_20(p):
    with np.errstate(all="ignore"):
        return -np.log(ops.ts_mean(p.matrix("amount"), 20))


@register_factor("volume_ratio_5", "liquidity", "5日量比（取负）", lookback=10)
def volume_ratio_5(p):
    return -ops.ts_mean(p.matrix("volume_ratio"), 5)


@register_factor("turn_std_20", "liquidity", "20日换手率波动（取负）", lookback=25)
def turn_std_20(p):
    return -ops.ts_std(p.matrix("turnover_rate_f"), 20)
