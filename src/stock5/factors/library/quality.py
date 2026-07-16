"""Quality factors — all point-in-time from fina_indicator (ann_date-lagged)."""

from stock5.factors import ops
from stock5.factors.spec import register_factor


@register_factor("roe_dt_q", "quality", "扣非ROE（PIT）", lookback=1)
def roe_dt_q(p):
    return p.pit("roe_dt")


@register_factor("roic_q", "quality", "投入资本回报率（PIT）", lookback=1)
def roic_q(p):
    return p.pit("roic")


@register_factor("gross_margin_q", "quality", "毛利率（PIT）", lookback=1)
def gross_margin_q(p):
    return p.pit("grossprofit_margin")


@register_factor("ocf_to_or_q", "quality", "经营现金流/营业收入（PIT）", lookback=1)
def ocf_to_or_q(p):
    return p.pit("ocf_to_or")


@register_factor("debt_assets_neg", "quality", "资产负债率（取负）", lookback=1)
def debt_assets_neg(p):
    return -p.pit("debt_to_assets")


@register_factor("ocf_to_opincome_q", "quality", "经营现金流/经营利润（盈余质量）", lookback=1)
def ocf_to_opincome_q(p):
    import numpy as np

    m = p.pit("ocf_to_opincome")
    return np.clip(m, -5.0, 5.0)


@register_factor("roe_stability", "quality", "ROE稳定性（2年滚动波动取负）", lookback=505)
def roe_stability(p):
    return -ops.ts_std(p.pit("roe"), 500)


@register_factor("assets_turn_q", "quality", "总资产周转率（PIT）", lookback=1)
def assets_turn_q(p):
    return p.pit("assets_turn")
