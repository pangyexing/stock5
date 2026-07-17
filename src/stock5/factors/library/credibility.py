"""Fundamental-credibility factors (roadmap 3c): judge the credibility of
reported numbers, not their level. All fundamental access is PIT — pit() for
table fields, and a local event-matrix helper (effective next trading day,
last event wins, pre-panel events seed row 0) for derived event series."""

import datetime as dt

import numpy as np
import polars as pl

from stock5.data.sync import scan_table
from stock5.factors import ops
from stock5.factors.spec import register_factor


def _event_matrix(p, df: pl.DataFrame) -> np.ndarray:
    """(eff_date, ts_code, value) events -> panel-aligned matrix: each value
    becomes visible from the first trading day AFTER eff_date and persists
    until overwritten (ascending order, last event wins)."""
    m = np.full((len(p.dates), len(p.codes)), np.nan)
    dates = np.array(p.dates)
    for eff, code, val in df.sort("eff_date").iter_rows():
        j = p.code_pos.get(code)
        if j is None or val is None:
            continue
        i = int(np.searchsorted(dates, eff, side="right"))  # next trading day
        if i >= len(dates):
            continue  # effective after the panel ends — never visible here
        m[i, j] = val
    # forward-fill down the date axis
    for t in range(1, m.shape[0]):
        row = m[t]
        nan = np.isnan(row)
        row[nan] = m[t - 1][nan]
    return m


@register_factor(
    "droic_4q", "credibility", "ROIC边际变化（约4个季度）",
    lookback=1,
    hypothesis="资本回报率的边际改善比水平更难粉饰、更少被定价：ΔROIC捕捉质量的变化量而非拥挤的水平值",
    data_sources=("fina_indicator.roic",),
    expected_horizon="20d-3m",
    failure_conditions="一次性损益推高的ROIC跳变是噪声；行业景气反转期边际改善不可持续",
)
def droic_4q(p):
    return ops.ts_delta(p.pit("roic"), 250)


@register_factor(
    "dedt_ratio", "credibility", "扣非净利占比（盈余含金量）",
    lookback=1,
    hypothesis="扣非净利占净利比重高=盈余来自持续经营而非一次性项目，盈余持续性强、可信度高",
    data_sources=("fina_indicator.profit_dedt", "income.n_income"),
    expected_horizon="20d-3m",
    failure_conditions="净利接近零时比值失真（已按净利>0过滤）；重组转型期一次性项目未必是负面信号",
)
def dedt_ratio(p):
    dedt = p.pit("profit_dedt")
    np_ = p.pit("n_income", table="income")
    with np.errstate(all="ignore"):
        ratio = dedt / np_
    ratio[~(np_ > 0)] = np.nan
    return np.clip(ratio, -1.0, 2.0)


@register_factor(
    "guidance_mae", "credibility", "业绩预告兑现度（历史预告误差取负）",
    lookback=1,
    hypothesis="管理层历史预告与实际的偏差衡量其信息披露可信度：常年精准的公司其后续预告/报表更可信，市场给可信度溢价",
    data_sources=("forecast.p_change_min", "forecast.p_change_max", "fina_indicator.netprofit_yoy"),
    expected_horizon="1-3m",
    failure_conditions="预告本身有强制披露触发条件（业绩变脸才预告）——样本有选择偏差；低盈利基数使yoy误差爆炸（已截断）",
)
def guidance_mae(p):
    fc = (
        scan_table("forecast")
        .filter(
            pl.col("ann_date").is_not_null(),
            pl.col("p_change_min").is_not_null(),
            pl.col("p_change_max").is_not_null(),
        )
        .select(
            "ts_code", "end_date",
            fc_ann=pl.col("ann_date"),
            mid=(pl.col("p_change_min") + pl.col("p_change_max")) / 2,
        )
        .collect()
    )
    real = (
        scan_table("fina_indicator")
        .filter(pl.col("ann_date").is_not_null(), pl.col("netprofit_yoy").is_not_null())
        .select("ts_code", "end_date", r_ann=pl.col("ann_date"), yoy=pl.col("netprofit_yoy"))
        .unique(subset=["ts_code", "end_date"], keep="last")
        .collect()
    )
    j = (
        fc.join(real, on=["ts_code", "end_date"], how="inner")
        .with_columns(
            err=(pl.col("mid") - pl.col("yoy")).abs().clip(0.0, 300.0),
            # the error is knowable only once BOTH forecast and realized are out
            eff_date=pl.max_horizontal("fc_ann", "r_ann"),
        )
        .sort("ts_code", "eff_date")
        .with_columns(
            mae=pl.col("err").rolling_mean(6, min_samples=2).over("ts_code")
        )
        .drop_nulls("mae")
        .select("eff_date", "ts_code", val=-pl.col("mae"))
    )
    return _event_matrix(p, j)


@register_factor(
    "audit_clean", "credibility", "审计意见非标惩罚（非标=−1）",
    lookback=1,
    hypothesis="非标准审计意见（保留/无法表示/否定/带强调事项）是报表可信度的硬信号，市场对其定价不足",
    data_sources=("fina_audit.audit_result",),
    expected_horizon="1-3m",
    failure_conditions="非标样本仅约4%——截面方差小，更适合做持仓黑名单而非连续排序信号",
)
def audit_clean(p):
    fa = (
        scan_table("fina_audit")
        .filter(pl.col("ann_date").is_not_null(), pl.col("audit_result").is_not_null())
        .select(
            eff_date=pl.col("ann_date"),
            ts_code=pl.col("ts_code"),
            val=pl.when(pl.col("audit_result") == "标准无保留意见")
            .then(0.0).otherwise(-1.0),
        )
        .collect()
    )
    return _event_matrix(p, fa)
