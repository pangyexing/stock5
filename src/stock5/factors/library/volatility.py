"""Volatility factors (low-vol premium: defined negated so higher = calmer stock)."""

import numpy as np

from stock5.factors import ops
from stock5.factors.spec import register_factor


@register_factor("vol_20", "volatility", "20日波动率（取负）", lookback=25)
def vol_20(p):
    return -ops.ts_std(p.matrix("ret_1"), 20)


@register_factor("vol_60", "volatility", "60日波动率（取负）", lookback=65)
def vol_60(p):
    return -ops.ts_std(p.matrix("ret_1"), 60)


@register_factor("downside_vol_20", "volatility", "20日下行波动率（取负）", lookback=25)
def downside_vol_20(p):
    r = p.matrix("ret_1")
    return -ops.ts_std(np.minimum(r, 0.0), 20)


@register_factor("ivol_60", "volatility", "60日特质波动率（取负）", lookback=65)
def ivol_60(p):
    return -ops.rolling_resid_vol(p.matrix("ret_1"), p.bench_ret("000300.SH"), 60)


@register_factor("parkinson_20", "volatility", "20日Parkinson区间波动（取负）", lookback=25)
def parkinson_20(p):
    with np.errstate(all="ignore"):
        rng = np.log(p.matrix("high") / p.matrix("low")) ** 2
    return -ops.ts_mean(rng, 20)


@register_factor("volofvol_60", "volatility", "波动率的波动率（取负）", lookback=65)
def volofvol_60(p):
    return -ops.ts_std(ops.ts_std(p.matrix("ret_1"), 20), 40)
