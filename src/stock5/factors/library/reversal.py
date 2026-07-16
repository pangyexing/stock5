"""Short-term reversal / lottery factors (defined so higher = expected outperformance)."""

from stock5.factors import ops
from stock5.factors.spec import register_factor


@register_factor("rev_5", "reversal", "5日反转", lookback=10)
def rev_5(p):
    return -ops.ts_pct(p.matrix("close_hfq"), 5)


@register_factor("rev_20", "reversal", "20日反转", lookback=25)
def rev_20(p):
    return -ops.ts_pct(p.matrix("close_hfq"), 20)


@register_factor("max_ret_20", "reversal", "20日最大单日收益（彩票效应，取负）", lookback=25)
def max_ret_20(p):
    return -ops.ts_max(p.matrix("ret_1"), 20)


@register_factor("overnight_rev_10", "reversal", "10日隔夜收益反转", lookback=15)
def overnight_rev_10(p):
    return -ops.ts_sum(p.matrix("ret_overnight"), 10)


@register_factor("intraday_rev_10", "reversal", "10日日内收益反转", lookback=15)
def intraday_rev_10(p):
    return -ops.ts_sum(p.matrix("ret_intraday"), 10)
