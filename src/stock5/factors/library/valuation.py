"""Valuation factors (yield-style: higher = cheaper)."""

import numpy as np

from stock5.factors import ops
from stock5.factors.spec import register_factor


def _yield(m: np.ndarray) -> np.ndarray:
    """1/x for positive x, NaN otherwise (loss-making companies excluded)."""
    with np.errstate(all="ignore"):
        out = 1.0 / m
    out[~(m > 0)] = np.nan
    return out


@register_factor(
    "ep_ttm", "valuation", "盈利收益率 E/P (TTM)", lookback=1,
    hypothesis="盈利收益率高（估值便宜）的公司获得价值溢价；均值回归+错误定价修复",
    data_sources=("daily_basic.pe_ttm",),
    expected_horizon="1-3m",
    failure_conditions="成长/流动性牛市价值风格持续跑输；盈利下修期高E/P是价值陷阱",
)
def ep_ttm(p):
    return _yield(p.matrix("pe_ttm"))


@register_factor(
    "bp", "valuation", "账面市值比 B/P", lookback=1,
    hypothesis="高账面市值比=便宜+破净修复期权；经典价值溢价",
    data_sources=("daily_basic.pb",),
    expected_horizon="1-3m",
    failure_conditions="高B/P集中于金融地产强周期——行业系统性下行期失效；成长牛市跑输",
)
def bp(p):
    return _yield(p.matrix("pb"))


@register_factor(
    "sp_ttm", "valuation", "营收市值比 S/P (TTM)", lookback=1,
    hypothesis="收入端便宜的公司具价值溢价；对亏损公司仍有定义，补足E/P盲区",
    data_sources=("daily_basic.ps_ttm",),
    expected_horizon="1-3m",
    failure_conditions="低毛利行业占比高时区分度差；成长行情跑输",
)
def sp_ttm(p):
    return _yield(p.matrix("ps_ttm"))


@register_factor(
    "dv_ttm_f", "valuation", "股息率 (TTM)", lookback=1,
    hypothesis="持续现金分红能力=盈利质量+治理约束，红利风格防御溢价",
    data_sources=("daily_basic.dv_ttm",),
    expected_horizon="1-3m",
    failure_conditions="利率上行或成长牛市红利跑输；周期顶部高股息陷阱（分红不可持续）",
)
def dv_ttm_f(p):
    return p.matrix("dv_ttm")


@register_factor(
    "ep_hist_z", "valuation", "E/P相对自身2年历史Z分位", lookback=505,
    hypothesis="以自身历史为锚剥离个股/行业常态估值水平，捕捉相对自身的估值修复",
    data_sources=("daily_basic.pe_ttm",),
    expected_horizon="20d-3m",
    failure_conditions="盈利大幅下修导致的被动便宜；商业模式改变后历史锚失效",
)
def ep_hist_z(p):
    ep = _yield(p.matrix("pe_ttm"))
    return ops.div_protected(ep - ops.ts_mean(ep, 500), ops.ts_std(ep, 500))


@register_factor(
    "bp_hist_z", "valuation", "B/P相对自身2年历史Z分位", lookback=505,
    hypothesis="以自身历史为锚的B/P分位，捕捉净资产折价相对自身常态的修复",
    data_sources=("daily_basic.pb",),
    expected_horizon="20d-3m",
    failure_conditions="资产减值/商誉暴雷使账面值失真；历史锚在再融资摊薄后漂移",
)
def bp_hist_z(p):
    b = _yield(p.matrix("pb"))
    return ops.div_protected(b - ops.ts_mean(b, 500), ops.ts_std(b, 500))


@register_factor("peg_proxy", "valuation", "PEG代理（盈利收益率×净利增速）", lookback=1)
def peg_proxy(p):
    ep = _yield(p.matrix("pe_ttm"))
    growth = p.pit("netprofit_yoy")
    return ep * np.clip(growth, -100.0, 300.0)
