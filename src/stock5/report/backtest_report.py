"""Interactive backtest HTML report (plotly, Chinese labels, self-contained)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import plotly.graph_objects as go
from plotly.subplots import make_subplots

METRIC_LABELS = [
    ("total_return", "累计收益", "{:.1%}"),
    ("ann_return", "年化收益", "{:.1%}"),
    ("bench_ann_return", "基准年化", "{:.1%}"),
    ("excess_ann_return", "超额年化", "{:+.1%}"),
    ("ann_vol", "年化波动", "{:.1%}"),
    ("sharpe", "夏普比率", "{:.2f}"),
    ("sortino", "索提诺比率", "{:.2f}"),
    ("max_drawdown", "最大回撤", "{:.1%}"),
    ("max_dd_days", "最长回撤天数", "{:.0f}"),
    ("calmar", "卡玛比率", "{:.2f}"),
    ("monthly_win_rate", "月度胜率", "{:.0%}"),
    ("trade_win_rate", "交易胜率", "{:.0%}"),
    ("annual_turnover", "年换手率(单边)", "{:.1f}x"),
    ("total_fees", "总交易费用", "{:,.0f} 元"),
    ("n_trades", "交易笔数", "{:.0f}"),
    ("avg_exposure", "平均仓位", "{:.0%}"),
    ("nonexec_events", "不可成交事件数", "{:.0f}"),
    ("nonexec_foregone_pct", "不可成交损失(占初始净值)", "{:+.2%}"),
]

BENCH_NAMES = {"000300.SH": "沪深300", "000905.SH": "中证500"}


def _nav_figure(nav_df: pl.DataFrame, benchmarks: list[str]) -> go.Figure:
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28],
        vertical_spacing=0.04, subplot_titles=("净值曲线（归一化）", "回撤"),
    )
    dates = nav_df["trade_date"].to_list()
    nav = nav_df["nav"].to_numpy()
    fig.add_trace(
        go.Scatter(x=dates, y=nav / nav[0], name="策略", line=dict(width=2.2, color="#c0392b")),
        row=1, col=1,
    )
    for b in benchmarks:
        if b not in nav_df.columns:
            continue
        s = nav_df[b].to_numpy().astype(float)
        base = s[~np.isnan(s)]
        if len(base) == 0:
            continue
        fig.add_trace(
            go.Scatter(x=dates, y=s / base[0], name=BENCH_NAMES.get(b, b),
                       line=dict(width=1.4, dash="dot")),
            row=1, col=1,
        )
    peak = np.maximum.accumulate(nav)
    fig.add_trace(
        go.Scatter(x=dates, y=nav / peak - 1, name="回撤", fill="tozeroy",
                   line=dict(width=1, color="#7f8c8d"), showlegend=False),
        row=2, col=1,
    )
    fig.update_layout(
        height=620, template="plotly_white", legend=dict(orientation="h", y=1.06),
        margin=dict(l=60, r=30, t=60, b=40), yaxis=dict(type="log"),
    )
    fig.update_yaxes(tickformat=".0%", row=2, col=1)
    return fig


def _monthly_heatmap(nav_df: pl.DataFrame) -> go.Figure:
    monthly = (
        nav_df.select("trade_date", "nav")
        .group_by_dynamic("trade_date", every="1mo")
        .agg(pl.col("nav").last())
        .with_columns(ret=pl.col("nav").pct_change())
        .drop_nulls("ret")
        .with_columns(
            year=pl.col("trade_date").dt.year(),
            month=pl.col("trade_date").dt.month(),
        )
    )
    years = sorted(monthly["year"].unique().to_list())
    z = np.full((len(years), 12), np.nan)
    for y, mth, r in monthly.select("year", "month", "ret").iter_rows():
        z[years.index(y), mth - 1] = r * 100
    fig = go.Figure(
        go.Heatmap(
            z=z, x=[f"{m}月" for m in range(1, 13)], y=[str(y) for y in years],
            colorscale="RdYlGn", zmid=0, text=np.where(np.isnan(z), "", np.round(z, 1)),
            texttemplate="%{text}", colorbar=dict(title="%"),
        )
    )
    fig.update_layout(title="月度收益（%）", height=90 + 42 * len(years),
                      template="plotly_white", margin=dict(l=60, r=30, t=50, b=40))
    return fig


def _fmt_metrics_table(metrics: dict) -> str:
    cells = []
    for key, label, fmt in METRIC_LABELS:
        if key in metrics:
            cells.append(f"<tr><td>{label}</td><td class='v'>{fmt.format(metrics[key])}</td></tr>")
    half = (len(cells) + 1) // 2
    return (
        "<div class='mrow'><table class='metrics'>" + "".join(cells[:half]) + "</table>"
        "<table class='metrics'>" + "".join(cells[half:]) + "</table></div>"
    )


def _trades_table(trades_df: pl.DataFrame, names: dict[str, str], top_n: int = 15) -> str:
    if trades_df.is_empty():
        return "<p>无交易记录</p>"
    sells = trades_df.filter(pl.col("side") == "sell").sort("realized_pnl")
    rows = pl.concat([sells.tail(top_n).reverse(), sells.head(top_n)]).unique(maintain_order=True)
    trs = []
    for r in rows.iter_rows(named=True):
        name = names.get(r["code"], "")
        pnl_cls = "pos" if r["realized_pnl"] > 0 else "neg"
        trs.append(
            f"<tr><td>{r['date']}</td><td>{r['code']} {name}</td><td>{r['qty']}</td>"
            f"<td>{r['price']:.2f}</td><td class='{pnl_cls}'>{r['realized_pnl']:+,.0f}</td>"
            f"<td>{r['reason']}</td></tr>"
        )
    return (
        "<table class='trades'><thead><tr><th>卖出日期</th><th>股票</th><th>数量</th>"
        "<th>价格</th><th>已实现盈亏(元)</th><th>买入理由</th></tr></thead><tbody>"
        + "".join(trs) + "</tbody></table>"
    )


CSS = """
body{font-family:'Noto Sans SC','Microsoft YaHei',sans-serif;max-width:1100px;margin:24px auto;
     padding:0 16px;color:#212529}
h1{font-size:26px} h2{font-size:19px;margin-top:34px;border-left:4px solid #c0392b;padding-left:10px}
.mrow{display:flex;gap:28px;flex-wrap:wrap}
table.metrics{border-collapse:collapse;flex:1;min-width:320px}
table.metrics td{padding:7px 12px;border-bottom:1px solid #e9ecef}
table.metrics td.v{text-align:right;font-weight:600;font-variant-numeric:tabular-nums}
table.trades{border-collapse:collapse;width:100%;font-size:13px}
table.trades th,table.trades td{padding:6px 9px;border-bottom:1px solid #e9ecef;text-align:left}
td.pos{color:#c0392b;font-weight:600} td.neg{color:#27ae60;font-weight:600}
.meta{color:#868e96;font-size:13px}
"""


def render_report(
    nav_df: pl.DataFrame,
    trades_df: pl.DataFrame,
    metrics: dict,
    *,
    strategy_name: str,
    benchmarks: list[str],
    names: dict[str, str],
    out_path: Path,
    extra_html: str = "",
) -> Path:
    nav_fig = _nav_figure(nav_df, benchmarks)
    hm_fig = _monthly_heatmap(nav_df)
    d0, d1 = nav_df["trade_date"][0], nav_df["trade_date"][-1]
    html = f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>回测报告 — {strategy_name}</title><style>{CSS}</style></head><body>
<h1>回测报告 · {strategy_name}</h1>
<p class="meta">区间 {d0} ~ {d1} ｜ 初始资金 {nav_df["nav"][0]:,.0f} 元 ｜ 期末净值 {nav_df["nav"][-1]:,.0f} 元
（注意：A股历史数据存在幸存者偏差，回测收益偏乐观）</p>
<h2>绩效指标</h2>{_fmt_metrics_table(metrics)}
<h2>净值与回撤</h2>{nav_fig.to_html(full_html=False, include_plotlyjs="inline")}
<h2>月度收益</h2>{hm_fig.to_html(full_html=False, include_plotlyjs=False)}
<h2>盈亏最大交易（各前15）</h2>{_trades_table(trades_df, names)}
{extra_html}
</body></html>"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path
