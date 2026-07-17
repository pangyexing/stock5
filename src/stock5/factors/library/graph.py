"""Concept-graph factors (roadmap 3b): neighbor aggregation over 同花顺 concept
boards via ops.peer_mean. Membership is a static snapshot (see membership.py
for the PIT caveat) — candidates must clear the gate with that handicap."""

from stock5.factors import ops
from stock5.factors.membership import ths_concept_membership
from stock5.factors.spec import register_factor


def _B(p):
    return ths_concept_membership(tuple(p.codes))


@register_factor(
    "peer_mom_5", "graph", "概念板块同伴5日动量溢出（滞后1日，剔除自身）",
    lookback=10,
    hypothesis="信息在概念板块内渐进扩散：同伴近期强势而自身未动时，滞后的关联股随后跟涨（事件传导的板块近似）",
    data_sources=("ths_member.con_code", "daily.close", "adj_factor.adj_factor"),
    expected_horizon="1-10d",
    failure_conditions="题材全面退潮期同伴动量变同伴风险；静态成分快照使历史早期的板块归属含未来信息",
)
def peer_mom_5(p):
    r5 = ops.ts_pct(p.matrix("close_hfq"), 5)
    return ops.peer_mean(ops.ts_delay(r5, 1), _B(p))


@register_factor(
    "peer_gap_20", "graph", "概念板块内落后收敛（同伴20日收益−自身）",
    lookback=25,
    hypothesis="同概念股票共享基本面冲击但价格反应不同步：落后于板块同伴的股票向板块收敛（板块内均值回归）",
    data_sources=("ths_member.con_code", "daily.close", "adj_factor.adj_factor"),
    expected_horizon="10-20d",
    failure_conditions="板块内分化由真实基本面差异驱动时（龙头集中行情）落后者不收敛",
)
def peer_gap_20(p):
    r20 = ops.ts_pct(p.matrix("close_hfq"), 20)
    return ops.peer_mean(r20, _B(p)) - r20


@register_factor(
    "peer_crowd_20", "graph", "概念板块拥挤度（板块换手热度，取负）",
    lookback=65,
    hypothesis="板块级交易拥挤（相对自身常态的换手放大）标志题材过热，随后板块整体回落；个股自身换手已有因子，这里取板块维度",
    data_sources=("ths_member.con_code", "daily_basic.turnover_rate_f"),
    expected_horizon="10-20d",
    failure_conditions="主升浪初段热度持续自我强化；静态成分快照缺陷同上",
)
def peer_crowd_20(p):
    to = p.matrix("turnover_rate_f")
    heat = ops.div_protected(ops.ts_mean(to, 5), ops.ts_mean(to, 60)) - 1.0
    return -ops.peer_mean(heat, _B(p), exclude_self=False)
