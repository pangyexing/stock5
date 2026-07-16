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


@register_factor("ep_ttm", "valuation", "盈利收益率 E/P (TTM)", lookback=1)
def ep_ttm(p):
    return _yield(p.matrix("pe_ttm"))


@register_factor("bp", "valuation", "账面市值比 B/P", lookback=1)
def bp(p):
    return _yield(p.matrix("pb"))


@register_factor("sp_ttm", "valuation", "营收市值比 S/P (TTM)", lookback=1)
def sp_ttm(p):
    return _yield(p.matrix("ps_ttm"))


@register_factor("dv_ttm_f", "valuation", "股息率 (TTM)", lookback=1)
def dv_ttm_f(p):
    return p.matrix("dv_ttm")


@register_factor("ep_hist_z", "valuation", "E/P相对自身2年历史Z分位", lookback=505)
def ep_hist_z(p):
    ep = _yield(p.matrix("pe_ttm"))
    return ops.div_protected(ep - ops.ts_mean(ep, 500), ops.ts_std(ep, 500))


@register_factor("bp_hist_z", "valuation", "B/P相对自身2年历史Z分位", lookback=505)
def bp_hist_z(p):
    b = _yield(p.matrix("pb"))
    return ops.div_protected(b - ops.ts_mean(b, 500), ops.ts_std(b, 500))


@register_factor("peg_proxy", "valuation", "PEG代理（盈利收益率×净利增速）", lookback=1)
def peg_proxy(p):
    ep = _yield(p.matrix("pe_ttm"))
    growth = p.pit("netprofit_yoy")
    return ep * np.clip(growth, -100.0, 300.0)
