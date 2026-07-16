"""Growth factors — point-in-time from fina_indicator / express."""

import datetime as dt

import numpy as np

from stock5.factors import ops
from stock5.factors.spec import register_factor


def _clip(m: np.ndarray, lo=-200.0, hi=500.0) -> np.ndarray:
    return np.clip(m, lo, hi)


@register_factor("or_yoy_q", "growth", "营收同比增速（PIT）", lookback=1)
def or_yoy_q(p):
    return _clip(p.pit("or_yoy"))


@register_factor("np_yoy_q", "growth", "扣非净利同比增速（PIT）", lookback=1)
def np_yoy_q(p):
    return _clip(p.pit("dt_netprofit_yoy"))


@register_factor("q_profit_yoy_q", "growth", "单季净利同比（PIT）", lookback=1)
def q_profit_yoy_q(p):
    return _clip(p.pit("q_profit_yoy"))


@register_factor("q_profit_qoq_q", "growth", "单季净利环比（PIT）", lookback=1)
def q_profit_qoq_q(p):
    return _clip(p.pit("q_profit_qoq"))


@register_factor("np_accel", "growth", "净利增速加速度（当季-上季）", lookback=70)
def np_accel(p):
    return ops.ts_delta(_clip(p.pit("q_profit_yoy")), 65)


@register_factor("sue_proxy", "growth", "标准化盈余惊喜（近似SUE）", lookback=255)
def sue_proxy(p):
    g = _clip(p.pit("q_profit_yoy"))
    return ops.div_protected(g - ops.ts_mean(g, 250), ops.ts_std(g, 250))


@register_factor("express_np_yoy", "growth", "业绩快报扣非净利同比", lookback=1,
                 min_start=dt.date(2018, 1, 1))
def express_np_yoy(p):
    return _clip(p.pit("yoy_dedu_np", table="express"))
