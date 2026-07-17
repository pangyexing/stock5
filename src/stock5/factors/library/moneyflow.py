"""Money-flow / smart-money factors (moneyflow table, amounts in 万元)."""

from stock5.factors import ops
from stock5.factors.spec import register_factor


@register_factor("mf_net_ratio_5", "moneyflow", "5日净流入/流通市值", lookback=10)
def mf_net_ratio_5(p):
    return ops.div_protected(ops.ts_sum(p.matrix("net_mf_amount"), 5), p.matrix("circ_mv"))


@register_factor("mf_net_ratio_20", "moneyflow", "20日净流入/流通市值", lookback=25)
def mf_net_ratio_20(p):
    return ops.div_protected(ops.ts_sum(p.matrix("net_mf_amount"), 20), p.matrix("circ_mv"))


@register_factor("mf_lg_ratio_10", "moneyflow", "10日大单净流入占比", lookback=15)
def mf_lg_ratio_10(p):
    return ops.div_protected(ops.ts_sum(p.matrix("mf_lg_net"), 10), ops.ts_sum(p.matrix("amount"), 10))


@register_factor("mf_sm_ratio_10_neg", "moneyflow", "10日小单净流入占比（散户反向）", lookback=15)
def mf_sm_ratio_10_neg(p):
    return -ops.div_protected(ops.ts_sum(p.matrix("mf_sm_net"), 10), ops.ts_sum(p.matrix("amount"), 10))


@register_factor("mf_persist_10", "moneyflow", "10日大单净流入持续性", lookback=15)
def mf_persist_10(p):
    import numpy as np

    lg = p.matrix("mf_lg_net")
    pos = np.where(np.isnan(lg), np.nan, (lg > 0).astype(np.float64))
    return ops.ts_mean(pos, 10)


@register_factor("mf_accel", "moneyflow", "净流入加速度（5日环比）", lookback=15)
def mf_accel(p):
    s5 = ops.ts_sum(p.matrix("net_mf_amount"), 5)
    return ops.div_protected(ops.ts_delta(s5, 5), p.matrix("circ_mv"))


@register_factor("mf_ret_corr_10", "moneyflow", "净流入与收益相关性（拥挤度，取负）", lookback=15)
def mf_ret_corr_10(p):
    return -ops.ts_corr(p.matrix("net_mf_amount"), p.matrix("ret_1"), 10)


@register_factor("mf_lg_consistency_20", "moneyflow", "20日大单净流入一致性（有向/总量）", lookback=25)
def mf_lg_consistency_20(p):
    import numpy as np

    lg = p.matrix("mf_lg_net")
    return ops.div_protected(ops.ts_sum(lg, 20), ops.ts_sum(np.abs(lg), 20))


@register_factor("mf_lg_sm_gap_20", "moneyflow", "主力-散户资金分歧（20日）", lookback=25)
def mf_lg_sm_gap_20(p):
    gap = p.matrix("mf_lg_net") - p.matrix("mf_sm_net")
    return ops.div_protected(ops.ts_sum(gap, 20), ops.ts_sum(p.matrix("amount"), 20))
