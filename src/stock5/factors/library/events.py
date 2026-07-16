"""Event-driven factors: limit-up dynamics, dragon-tiger institutions, hot lists,
earnings forecasts. Mostly 2020+ data."""

import datetime as dt

import numpy as np
import polars as pl

from stock5.factors import ops
from stock5.factors.library.util import ffill_limited, fill_zero_where_traded, streak
from stock5.factors.spec import register_factor

MS = dt.date(2020, 3, 1)


@register_factor("limitup_cnt_20", "events", "20日涨停次数", lookback=25, min_start=MS)
def limitup_cnt_20(p):
    return ops.ts_sum(p.matrix("limit_up_flag"), 20)


@register_factor("days_since_limitup", "events", "距最近涨停天数（60日内，取负）", lookback=65, min_start=MS)
def days_since_limitup(p):
    flag = p.matrix("limit_up_flag")
    age = ops.ts_argmax_age(flag, 60)
    has = ops.ts_max(flag, 60) > 0
    return np.where(has, -age, np.nan)


@register_factor("limit_times_cur", "events", "当前连板数", lookback=10, min_start=MS)
def limit_times_cur(p):
    return streak(p.matrix("limit_up_flag"))


@register_factor("dt_inst_net_5", "events", "龙虎榜机构5日净买入/流通市值", lookback=10, min_start=MS)
def dt_inst_net_5(p):
    from stock5.data.sync import scan_table

    inst = (
        scan_table("top_inst")
        .filter(pl.col("trade_date").is_between(p.dates[0], p.dates[-1]),
                pl.col("exalter").str.contains("机构"))
        .group_by("trade_date", "ts_code")
        .agg(pl.col("net_buy").sum())
        .collect()
    )
    m = p._pivot(inst, "net_buy")  # 元
    m = fill_zero_where_traded(p, m)
    return ops.div_protected(ops.ts_sum(m, 5), p.matrix("circ_mv") * 1e4)


@register_factor("hot_rank_score", "events", "同花顺热榜强度（5日）", lookback=10,
                 min_start=dt.date(2023, 12, 1))
def hot_rank_score(p):
    from stock5.data.sync import scan_table

    hot = (
        scan_table("ths_hot")
        .filter(pl.col("trade_date").is_between(p.dates[0], p.dates[-1]),
                pl.col("ts_code").str.contains(r"\.(SZ|SH|BJ)$"))
        .group_by("trade_date", "ts_code")
        .agg(pl.col("rank").min())
        .with_columns(score=(100.0 - pl.col("rank")) / 100.0)
        .collect()
    )
    m = p._pivot(hot.select("trade_date", "ts_code", "score"), "score")
    return ops.ts_mean(fill_zero_where_traded(p, m), 5)


@register_factor("forecast_surprise", "events", "业绩预告幅度（20日内有效）", lookback=25,
                 min_start=dt.date(2018, 1, 1))
def forecast_surprise(p):
    from stock5.data.sync import scan_table

    fc = (
        scan_table("forecast")
        .filter(pl.col("ann_date").is_not_null())
        .with_columns(
            mid=(pl.col("p_change_min").fill_null(pl.col("p_change_max"))
                 + pl.col("p_change_max").fill_null(pl.col("p_change_min"))) / 2.0
        )
        .drop_nulls("mid")
        .group_by("ann_date", "ts_code")
        .agg(pl.col("mid").last())
        .collect()
    )
    m = p._pivot(fc.select("ann_date", "ts_code", "mid"), "mid", date_col="ann_date")
    m = ops.ts_delay(np.clip(m, -300, 300), 1)  # usable next trading day
    return ffill_limited(m, 20)
