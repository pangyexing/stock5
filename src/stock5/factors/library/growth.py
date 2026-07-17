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


@register_factor("express_np_yoy", "growth", "业绩快报净利同比", lookback=1,
                 min_start=dt.date(2018, 1, 1))
def express_np_yoy(p):
    # yoy_dedu_np is 100% null in the source; yoy_net_profit is populated
    return _clip(p.pit("yoy_net_profit", table="express"))


@register_factor("rev_sue_8q", "growth", "营收增速标准化惊喜（~8季）", lookback=505)
def rev_sue_8q(p):
    g = _clip(p.pit("q_sales_yoy"))
    return ops.div_protected(g - ops.ts_mean(g, 500), ops.ts_std(g, 500))


@register_factor("pead_np_20", "growth", "盈余公告后漂移（20日窗口）", lookback=25)
def pead_np_20(p):
    import polars as pl

    from stock5.data.sync import scan_table
    from stock5.factors.library.util import ffill_limited, fill_zero_where_traded

    fi = (
        scan_table("fina_indicator")
        .filter(pl.col("ann_date").is_not_null(), pl.col("q_profit_yoy").is_not_null())
        .sort("end_date")
        .group_by("ann_date", "ts_code")
        .agg(pl.col("q_profit_yoy").last())
        .collect()
    )
    m = p._pivot(fi.select("ann_date", "ts_code", "q_profit_yoy"),
                 "q_profit_yoy", date_col="ann_date")
    m = ffill_limited(ops.ts_delay(m, 1), 20)   # surprise lives 20 trading days
    m = fill_zero_where_traded(p, m)            # off-window = no fresh news, not missing
    return _clip(m, lo=-200.0, hi=200.0)
