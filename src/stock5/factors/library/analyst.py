"""Analyst-expectation factors (roadmap 4a) from report_rc (as-published
per-report rows, 2018→now, ~600 reports/day; no intraday timestamp so events
take effect the trading day AFTER report_date).

The medium-horizon (10–30d) expectation-revision style is the zoo's known gap.
Ratings vocabulary is heterogeneous across brokers — mapped to a 4-level score.
Target prices (max_price/min_price) are mostly null at the source: no
target-price factor.
"""

import datetime as dt

import numpy as np
import polars as pl

from stock5.data.sync import scan_table
from stock5.factors import ops
from stock5.factors.spec import register_factor

MS = dt.date(2018, 7, 1)  # data starts 2018-01; give trailing windows warmup

RATING_SCORE = {
    # strong buy / buy
    "买入": 2.0, "强烈推荐": 2.0, "强推": 2.0, "推荐": 2.0, "买入-A": 2.0,
    # overweight-ish
    "增持": 1.0, "审慎增持": 1.0, "谨慎增持": 1.0, "优于大市": 1.0, "跑赢行业": 1.0,
    "强于大市": 1.0, "谨慎推荐": 1.0,
    # neutral
    "中性": 0.0, "持有": 0.0, "观望": 0.0, "同步大市": 0.0, "中性-A": 0.0,
    # underweight / sell
    "减持": -1.0, "卖出": -1.0, "回避": -1.0, "弱于大市": -1.0,
}


def _reports(p) -> pl.DataFrame:
    """report_rc rows mapped to their effective panel date (next trading day)."""
    df = (
        scan_table("report_rc")
        .select("ts_code", "report_date", "org_name", "quarter", "eps", "rating")
        .filter(pl.col("report_date").is_not_null())
        .collect()
    )
    dates = np.array(p.dates)
    eff_idx = np.searchsorted(dates, df["report_date"].to_numpy(), side="right")
    df = df.with_columns(pl.Series("t", eff_idx)).filter(pl.col("t") < len(dates))
    return df


def _daily_sum_matrix(p, df: pl.DataFrame, value_col: str) -> np.ndarray:
    """Sum value_col per (effective day t, stock) into a dense matrix (0 where
    no events) — feed to ops.ts_sum for trailing-window aggregates."""
    m = np.zeros((len(p.dates), len(p.codes)))
    agg = df.group_by("t", "ts_code").agg(v=pl.col(value_col).sum())
    for t, code, v in agg.iter_rows():
        j = p.code_pos.get(code)
        if j is not None and v is not None:
            m[t, j] += v
    return m


def _cache(p, key: str, build):
    store = getattr(p, "_analyst_cache", None)
    if store is None:
        store = {}
        object.__setattr__(p, "_analyst_cache", store)
    if key not in store:
        store[key] = build()
    return store[key]


def _rev_events(p) -> pl.DataFrame:
    """Same-org same-(stock, quarter) EPS revisions: direction & signed pct
    magnitude (noise floor 1%, magnitude clipped at ±50%)."""
    def build():
        df = _reports(p).drop_nulls(["eps", "quarter"])
        df = (
            df.sort("ts_code", "quarter", "org_name", "t")
            .with_columns(prev=pl.col("eps").shift(1).over("ts_code", "quarter", "org_name"))
            .drop_nulls("prev")
            .filter(pl.col("prev").abs() > 1e-3)
            .with_columns(chg=(pl.col("eps") - pl.col("prev")) / pl.col("prev").abs())
            .filter(pl.col("chg").abs() > 0.01)
            .with_columns(
                up=(pl.col("chg") > 0).cast(pl.Float64),
                down=(pl.col("chg") < 0).cast(pl.Float64),
                mag=pl.col("chg").clip(-0.5, 0.5),
            )
        )
        return df.select("t", "ts_code", "up", "down", "mag")
    return _cache(p, "rev_events", build)


@register_factor(
    "eps_rev_ratio_90", "analyst", "分析师EPS上调净占比（90日）",
    lookback=1, min_start=MS,
    hypothesis="同一机构对同一(股票,财年)的EPS前后调整方向聚合成上调净占比；预期修正动量填补10-30d中期风格空档，市场对修正反应不足。实证IC单调升至60d（+0.028）——慢扩散确认",
    data_sources=("report_rc.eps", "report_rc.org_name", "report_rc.quarter"),
    expected_horizon="10-40d",
    failure_conditions="分析师只覆盖约六成universe——覆盖率是硬约束（60d窗/4次修正版仅34%）；预期已充分定价的白马修正无增量",
)
def eps_rev_ratio_90(p):
    ev = _rev_events(p)
    up = ops.ts_sum(_daily_sum_matrix(p, ev, "up"), 90)
    dn = ops.ts_sum(_daily_sum_matrix(p, ev, "down"), 90)
    n = up + dn
    with np.errstate(all="ignore"):
        ratio = (up - dn) / n
    ratio[~(n >= 2)] = np.nan
    return ratio


@register_factor(
    "eps_rev_mag_90", "analyst", "分析师EPS修正幅度均值（90日）",
    lookback=1, min_start=MS,
    hypothesis="修正的带符号幅度比方向包含更多强度信息：大幅上修=基本面拐点，市场消化需要数周",
    data_sources=("report_rc.eps", "report_rc.org_name", "report_rc.quarter"),
    expected_horizon="10-40d",
    failure_conditions="低基数EPS的百分比修正爆炸（已截断±50%）；同eps_rev_ratio_60的覆盖偏差",
)
def eps_rev_mag_90(p):
    ev = _rev_events(p)
    mag = ops.ts_sum(_daily_sum_matrix(p, ev, "mag"), 90)
    cnt = ops.ts_sum(_daily_sum_matrix(p, ev.with_columns(one=pl.lit(1.0)), "one"), 90)
    with np.errstate(all="ignore"):
        out = mag / cnt
    out[~(cnt >= 2)] = np.nan
    return out


@register_factor(
    "rating_mom_120", "analyst", "评级动量（近60日均值−前60日均值）",
    lookback=1, min_start=MS,
    hypothesis="券商评级的边际变化（而非水平——水平被卖方乐观偏差污染）反映预期方向的迁移",
    data_sources=("report_rc.rating",),
    expected_horizon="20-60d",
    failure_conditions="评级词表异质、卖方几乎不下调——下调信号稀缺而上调信息弱；牛市末期评级集体上调失去区分度",
)
def rating_mom_120(p):
    def build():
        df = _reports(p).with_columns(
            score=pl.col("rating").replace_strict(RATING_SCORE, default=None)
        ).drop_nulls("score")
        s = _daily_sum_matrix(p, df, "score")
        c = _daily_sum_matrix(p, df.with_columns(one=pl.lit(1.0)), "one")
        return s, c
    s, c = _cache(p, "rating_mats", build)
    s60, c60 = ops.ts_sum(s, 60), ops.ts_sum(c, 60)
    s_prev, c_prev = ops.ts_sum(ops.ts_delay(s, 60), 60), ops.ts_sum(ops.ts_delay(c, 60), 60)
    with np.errstate(all="ignore"):
        out = s60 / c60 - s_prev / c_prev
    out[~((c60 >= 2) & (c_prev >= 2))] = np.nan
    return out


@register_factor(
    "analyst_cov_chg", "analyst", "分析师覆盖动量（报告数量60日环比）",
    lookback=1, min_start=MS,
    hypothesis="覆盖报告数量的边际变化代表机构关注度迁移；A股关注度上升常伴随拥挤（预期为负向），由数据定方向",
    data_sources=("report_rc.org_name",),
    expected_horizon="20-60d",
    failure_conditions="财报季覆盖量的机械性脉冲（横截面共同性部分被中性化吸收）；零覆盖股票无值",
)
def analyst_cov_chg(p):
    def build():
        df = _reports(p).with_columns(one=pl.lit(1.0))
        return _daily_sum_matrix(p, df, "one")
    c = _cache(p, "cov_mat", build)
    n60 = ops.ts_sum(c, 60)
    n_prev = ops.ts_sum(ops.ts_delay(c, 60), 60)
    out = np.log1p(n60) - np.log1p(n_prev)
    out[~((n60 + n_prev) >= 2)] = np.nan
    return out
