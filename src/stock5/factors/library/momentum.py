"""Momentum factors."""


from stock5.factors import ops
from stock5.factors.library.util import industry_demean
from stock5.factors.spec import register_factor


@register_factor("mom_20", "momentum", "20日动量", lookback=25)
def mom_20(p):
    return ops.ts_pct(p.matrix("close_hfq"), 20)


@register_factor("mom_60", "momentum", "60日动量", lookback=65)
def mom_60(p):
    return ops.ts_pct(p.matrix("close_hfq"), 60)


@register_factor("mom_120_20", "momentum", "120-20日动量（剔除近月反转）", lookback=125)
def mom_120_20(p):
    hfq = p.matrix("close_hfq")
    return ops.div_protected(ops.ts_delay(hfq, 20), ops.ts_delay(hfq, 120)) - 1.0


@register_factor("sharpe_mom_60", "momentum", "60日夏普动量（收益/波动）", lookback=65)
def sharpe_mom_60(p):
    r = p.matrix("ret_1")
    return ops.div_protected(ops.ts_mean(r, 60), ops.ts_std(r, 60))


@register_factor(
    "exp_mom_60", "momentum", "60日指数衰减动量", lookback=65,
    hypothesis="经典动量假设信息扩散渐进；A股实证IC为负（拥挤反转主导），模型实际利用其反向信息",
    data_sources=("daily.pct_chg",),
    expected_horizon="10-60d（实证反向）",
    failure_conditions="趋势牛市中动量转正、反向利用失效；风格切换点两头挨打",
)
def exp_mom_60(p):
    return ops.decay_linear(p.matrix("ret_1"), 60)


@register_factor("high52w_dist", "momentum", "距52周高点距离", lookback=245)
def high52w_dist(p):
    return ops.div_protected(p.matrix("close_hfq"), ops.ts_max(p.matrix("high_hfq"), 240)) - 1.0


@register_factor("price_ma60_gap", "momentum", "价格与60日均线乖离", lookback=65)
def price_ma60_gap(p):
    c = p.matrix("close_hfq")
    return ops.div_protected(c, ops.ts_mean(c, 60)) - 1.0


@register_factor("ind_rel_mom_20", "momentum", "20日行业相对动量", lookback=25, neutralize=False)
def ind_rel_mom_20(p):
    return industry_demean(p, ops.ts_pct(p.matrix("close_hfq"), 20))
