"""Short-term reversal / lottery factors (defined so higher = expected outperformance)."""

import numpy as np

from stock5.factors import ops
from stock5.factors.library.util import streak
from stock5.factors.spec import register_factor


@register_factor(
    "rev_5", "reversal", "5日反转", lookback=10,
    hypothesis="A股散户主导下短期过度反应系统性回归：近5日超跌反弹、超涨回落",
    data_sources=("daily.close", "adj_factor.adj_factor"),
    expected_horizon="1-10d",
    failure_conditions="连板/题材接力生态活跃期强者恒强；流动性危机中下跌延续不回归",
)
def rev_5(p):
    return -ops.ts_pct(p.matrix("close_hfq"), 5)


@register_factor("rev_20", "reversal", "20日反转", lookback=25)
def rev_20(p):
    return -ops.ts_pct(p.matrix("close_hfq"), 20)


@register_factor(
    "max_ret_20", "reversal", "20日最大单日收益（彩票效应，取负）", lookback=25,
    hypothesis="彩票偏好：近期出现过大单日涨幅的股票被散户追捧而定价过高，随后跑输",
    data_sources=("daily.pct_chg",),
    expected_horizon="10-20d",
    failure_conditions="妖股/连板生态强化期高波动彩票股继续上涨；反弹初期高beta领涨",
)
def max_ret_20(p):
    return -ops.ts_max(p.matrix("ret_1"), 20)


@register_factor(
    "overnight_rev_10", "reversal", "10日隔夜收益反转", lookback=15,
    hypothesis="隔夜跳空多由情绪/消息定价，日内交易证伪：隔夜累计涨幅高者随后回落",
    data_sources=("daily.open", "daily.pre_close"),
    expected_horizon="5-10d",
    failure_conditions="真实利好逐步落地的突破行情；批量复牌/除权期隔夜收益噪声大",
)
def overnight_rev_10(p):
    return -ops.ts_sum(p.matrix("ret_overnight"), 10)


@register_factor(
    "intraday_rev_10", "reversal", "10日日内收益反转", lookback=15,
    hypothesis="日内涨幅由主动买盘推动、易过度反应，累计日内强势后短期回落",
    data_sources=("daily.close", "daily.open"),
    expected_horizon="5-10d",
    failure_conditions="单边趋势市中日内强势延续；风格急速切换期",
)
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
