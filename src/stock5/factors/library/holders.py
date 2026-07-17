"""Shareholder-behavior factors (PIT on announcement dates)."""


import numpy as np
import polars as pl

from stock5.factors import ops
from stock5.factors.library.util import ffill_limited, fill_zero_where_traded
from stock5.factors.spec import register_factor


@register_factor("holder_num_dchg", "holders", "股东户数变化率（筹码集中，取负）", lookback=70)
def holder_num_dchg(p):
    m = p.pit("holder_num", table="stk_holdernumber")
    return -ops.ts_pct(m, 65)


@register_factor("holdertrade_net_30", "holders", "重要股东30日净增减持", lookback=35)
def holdertrade_net_30(p):
    from stock5.data.sync import scan_table

    ht = (
        scan_table("stk_holdertrade")
        .filter(pl.col("ann_date").is_not_null())
        .with_columns(
            signed=pl.when(pl.col("in_de") == "IN")
            .then(pl.col("change_vol"))
            .otherwise(-pl.col("change_vol"))
        )
        .group_by("ann_date", "ts_code")
        .agg(pl.col("signed").sum())
        .collect()
    )
    m = p._pivot(ht.select("ann_date", "ts_code", "signed"), "signed", date_col="ann_date")
    m = ops.ts_delay(m, 1)
    m = fill_zero_where_traded(p, m)
    ratio = ops.div_protected(ops.ts_sum(m, 30), p.matrix("free_share") * 1e4)
    return np.clip(ratio, -0.2, 0.2)


@register_factor("repurchase_60", "holders", "60日回购金额/流通市值", lookback=65)
def repurchase_60(p):
    from stock5.data.sync import scan_table

    rp = (
        scan_table("repurchase")
        .filter(pl.col("ann_date").is_not_null(), pl.col("amount").is_not_null())
        .group_by("ann_date", "ts_code")
        .agg(pl.col("amount").sum())
        .collect()
    )
    m = p._pivot(rp.select("ann_date", "ts_code", "amount"), "amount", date_col="ann_date")  # 元
    m = ops.ts_delay(m, 1)
    m = fill_zero_where_traded(p, m)
    return ops.div_protected(ops.ts_sum(m, 60), p.matrix("circ_mv") * 1e4)


@register_factor("pledge_ratio_neg", "holders", "股权质押比例（取负）", lookback=10)
def pledge_ratio_neg(p):
    return -p.pit("pledge_ratio", table="pledge_stat", ann_col="end_date", lag_days=5)


@register_factor("holder_num_accel", "holders", "股东户数变化加速度", lookback=135)
def holder_num_accel(p):
    m = p.pit("holder_num", table="stk_holdernumber")
    d = -ops.ts_pct(m, 65)          # concentration speed (fewer holders = better)
    return ops.ts_delta(d, 65)      # is the concentration accelerating?


@register_factor("insider_buy_dip_30", "holders", "重要股东逢低增持", lookback=65)
def insider_buy_dip_30(p):
    from stock5.data.sync import scan_table

    ht = (
        scan_table("stk_holdertrade")
        .filter(pl.col("ann_date").is_not_null(), pl.col("in_de") == "IN")
        .group_by("ann_date", "ts_code")
        .agg(pl.col("change_vol").sum())
        .collect()
    )
    m = p._pivot(ht.select("ann_date", "ts_code", "change_vol"), "change_vol",
                 date_col="ann_date")
    m = fill_zero_where_traded(p, ops.ts_delay(m, 1))
    buy = ops.div_protected(ops.ts_sum(m, 30), p.matrix("free_share") * 1e4)
    buy = np.clip(buy, 0.0, 0.2)
    # buying near the 60d price low is the informative variant
    return buy * (1.0 - ops.ts_rank(p.matrix("close_hfq"), 60))


@register_factor("top10_float_conc", "holders", "前十大流通股东持股比例变动", lookback=70)
def top10_float_conc(p):
    from stock5.data.sync import scan_table

    schema = scan_table("top10_floatholders").collect_schema()
    ratio_col = "hold_ratio" if "hold_ratio" in schema else None
    lf = scan_table("top10_floatholders").filter(pl.col("ann_date").is_not_null())
    if ratio_col:
        agg = lf.group_by("ann_date", "ts_code").agg(pl.col(ratio_col).sum().alias("conc")).collect()
    else:
        agg = (
            lf.group_by("ann_date", "ts_code")
            .agg(pl.col("hold_amount").sum().alias("conc"))
            .collect()
        )
    m = p._pivot(agg.select("ann_date", "ts_code", "conc"), "conc", date_col="ann_date")
    m = ffill_limited(ops.ts_delay(m, 1), 130)
    if not ratio_col:  # convert shares to ratio of free float
        m = ops.div_protected(m, p.matrix("float_share") * 1e4) * 100.0
    return ops.ts_delta(m, 65)
