"""Liquidity factors (A-share illiquidity premium: low turnover outperforms)."""

import numpy as np

from stock5.factors import ops
from stock5.factors.spec import register_factor


@register_factor("turn_20", "liquidity", "20日平均自由流通换手率（取负）", lookback=25)
def turn_20(p):
    return -ops.ts_mean(p.matrix("turnover_rate_f"), 20)


@register_factor(
    "turn_bias", "liquidity", "换手率短长期比（取负）", lookback=125,
    hypothesis="近期换手相对自身长期水平抬升=关注度与交易拥挤上升，A股高关注个股随后系统性跑输（非流动性溢价+散户追高过度反应）",
    data_sources=("daily_basic.turnover_rate_f",),
    expected_horizon="10-20d",
    failure_conditions="强趋势/题材牛市中放量上涨可持续，因子反向；全市场成交活跃度骤变期失真",
)
def turn_bias(p):
    to = p.matrix("turnover_rate_f")
    return -(ops.div_protected(ops.ts_mean(to, 20), ops.ts_mean(to, 120)) - 1.0)


@register_factor(
    "amihud_20", "liquidity", "Amihud非流动性（20日）", lookback=25,
    hypothesis="单位成交额撬动的价格变动越大，流动性越差，持有人要求非流动性溢价补偿→未来收益更高",
    data_sources=("daily.pct_chg", "daily.amount"),
    expected_horizon="10-20d",
    failure_conditions="流动性危机/微盘股踩踏期（如2024-01）低流动股折价加深；与小市值暴露高度重叠",
)
def amihud_20(p):
    illiq = ops.div_protected(np.abs(p.matrix("ret_1")), p.matrix("amount"))
    return ops.ts_mean(illiq, 20) * 1e6


@register_factor(
    "ln_amount_20", "liquidity", "20日成交额对数（取负）", lookback=25,
    hypothesis="成交额规模是关注度与机构覆盖的代理，低成交额冷门股具有非流动性/低关注溢价",
    data_sources=("daily.amount",),
    expected_horizon="10-20d",
    failure_conditions="与小市值高度相关——微盘股崩塌期大幅回撤；题材牛市中热门放量股持续领涨",
)
def ln_amount_20(p):
    with np.errstate(all="ignore"):
        return -np.log(ops.ts_mean(p.matrix("amount"), 20))


@register_factor("volume_ratio_5", "liquidity", "5日量比（取负）", lookback=10)
def volume_ratio_5(p):
    return -ops.ts_mean(p.matrix("volume_ratio"), 5)


@register_factor(
    "turn_std_20", "liquidity", "20日换手率波动（取负）", lookback=25,
    hypothesis="换手率波动大=投机资金进出、筹码结构不稳，散户博弈定价偏高；稳定换手代表持仓结构稳定→未来收益更好",
    data_sources=("daily_basic.turnover_rate_f",),
    expected_horizon="10-20d",
    failure_conditions="普涨行情中高换手波动股（高beta）领涨；业绩/重组公告的正常放量被误伤",
)
def turn_std_20(p):
    return -ops.ts_std(p.matrix("turnover_rate_f"), 20)


@register_factor("pv_corr_20", "liquidity", "量价相关拥挤度（取负）", lookback=25)
def pv_corr_20(p):
    return -ops.ts_corr(p.matrix("turnover_rate_f"), p.matrix("ret_1"), 20)


@register_factor("abn_turn_z", "liquidity", "异常换手（5日均相对自身1年Z，取负）", lookback=255)
def abn_turn_z(p):
    to = p.matrix("turnover_rate_f")
    z = ops.div_protected(ops.ts_mean(to, 5) - ops.ts_mean(to, 250), ops.ts_std(to, 250))
    return -z


@register_factor("turn_std_ratio_5_60", "liquidity", "换手波动短长比（取负）", lookback=65)
def turn_std_ratio_5_60(p):
    to = p.matrix("turnover_rate_f")
    return -ops.div_protected(ops.ts_std(to, 5), ops.ts_std(to, 60))


@register_factor("amihud_trend_120", "liquidity", "Amihud非流动性趋势", lookback=125)
def amihud_trend_120(p):
    illiq = ops.div_protected(np.abs(p.matrix("ret_1")), p.matrix("amount"))
    return ops.div_protected(ops.ts_mean(illiq, 20), ops.ts_mean(illiq, 120)) - 1.0


@register_factor("turn_autocorr_20", "liquidity", "换手率自相关（成交聚集，取负）", lookback=30)
def turn_autocorr_20(p):
    to = p.matrix("turnover_rate_f")
    return -ops.ts_corr(to, ops.ts_delay(to, 1), 20)
