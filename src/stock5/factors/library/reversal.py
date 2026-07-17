"""Short-term reversal / lottery factors (defined so higher = expected outperformance)."""

import numpy as np

from stock5.factors import ops
from stock5.factors.library.util import streak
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


@register_factor("turn_cut_rev_20", "reversal", "理想反转（高低换手日收益差，取负）", lookback=25)
def turn_cut_rev_20(p):
    # split the 20d window by daily turnover: momentum earned on crowded days
    # reverts hardest, so a large (high-turn - low-turn) return gap is bad
    return -ops.ts_split_diff(p.matrix("ret_1"), p.matrix("turnover_rate_f"), 20, agg="sum")


@register_factor("down_streak", "reversal", "连续下跌天数（超卖反弹）", lookback=15)
def down_streak(p):
    r = p.matrix("ret_1")
    flag = np.where(np.isnan(r), np.nan, (r < 0).astype(np.float64))
    return np.minimum(streak(flag), 10.0)


@register_factor("overnight_cum_20", "reversal", "20日隔夜收益累计（取负）", lookback=25)
def overnight_cum_20(p):
    return -ops.ts_sum(p.matrix("ret_overnight"), 20)


@register_factor("vwap_dev_10", "reversal", "收盘相对VWAP溢价10日均（取负）", lookback=15)
def vwap_dev_10(p):
    dev = ops.div_protected(p.matrix("close"), p.matrix("vwap")) - 1.0
    return -ops.ts_mean(dev, 10)
