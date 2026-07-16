"""Size, structure, and market-model factors."""

import numpy as np

from stock5.factors import ops
from stock5.factors.spec import register_factor


@register_factor("ln_circ_mv_neg", "size", "流通市值对数（小市值，取负）", lookback=1, neutralize=False)
def ln_circ_mv_neg(p):
    with np.errstate(all="ignore"):
        return -np.log(p.matrix("circ_mv"))


@register_factor("free_float_ratio", "size", "自由流通股占比", lookback=1)
def free_float_ratio(p):
    return ops.div_protected(p.matrix("free_share"), p.matrix("total_share"))


@register_factor("beta_neg", "size", "60日Beta（低Beta，取负）", lookback=65)
def beta_neg(p):
    return -ops.rolling_beta(p.matrix("ret_1"), p.bench_ret("000300.SH"), 60)


@register_factor("listed_days_log", "size", "上市天数对数", lookback=1, neutralize=False)
def listed_days_log(p):
    traded = ~np.isnan(p.matrix("close"))
    age = np.cumsum(traded, axis=0).astype(np.float64)
    age[age == 0] = np.nan
    return np.log(age)
