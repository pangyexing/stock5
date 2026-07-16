"""Daily Chinese HTML email: 组合概览 / 市场状态 / 明日交易指令 / 持仓 / 模型十强 / 风险提示."""

from __future__ import annotations

import datetime as dt
import smtplib
import ssl
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

from loguru import logger

from stock5.config import get_settings

CSS = """
body{font-family:'Microsoft YaHei','Noto Sans SC',sans-serif;color:#212529;max-width:760px;margin:0 auto}
h2{font-size:16px;border-left:4px solid #c0392b;padding-left:8px;margin:22px 0 8px}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{padding:6px 8px;border-bottom:1px solid #e9ecef;text-align:right}
th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){text-align:left}
th{background:#f8f9fa}
.buy{color:#c0392b;font-weight:700}.sell{color:#27ae60;font-weight:700}
.pos{color:#c0392b}.neg{color:#27ae60}
.kpi{display:inline-block;margin:0 18px 8px 0}.kpi b{font-size:20px}
.warn{background:#fff3cd;padding:8px 12px;border-radius:4px;margin:4px 0;font-size:13px}
.meta{color:#868e96;font-size:12px}
"""

TIER_LABEL = {0.0: "空仓防御", 0.3: "低仓谨慎", 0.7: "谨慎乐观", 1.0: "积极进攻"}


def _pct(x: float | None, signed=True) -> str:
    if x is None:
        return "—"
    cls = "pos" if x >= 0 else "neg"
    return f"<span class='{cls}'>{x:+.2%}</span>" if signed else f"{x:.2%}"


def render_daily_email(
    *,
    date: dt.date,
    nav: float,
    ret_1d: float | None,
    ret_ytd: float | None,
    bench_ret_1d: float | None,
    cash: float,
    regime: dict,
    orders: list[dict],       # side, ts_code, name, lots, ref_price, lo, hi, strategy, reason_zh
    positions: list[dict],    # ts_code, name, qty, avg_cost, price, pnl_pct, days, stop_price
    top_scores: list[dict],   # ts_code, name, rank, reasons ([str])
    warnings: list[str],
) -> str:
    tier = regime.get("tier", 0.7)
    order_rows = "".join(
        f"<tr><td class='{o['side']}'>{'买入' if o['side'] == 'buy' else '卖出'}</td>"
        f"<td>{o['ts_code']} {o['name']}</td><td>{o['lots']}手</td>"
        f"<td>{o['ref_price']:.2f}</td><td>{o['lo']:.2f}~{o['hi']:.2f}</td>"
        f"<td>{o['strategy']}</td><td style='text-align:left'>{o['reason_zh']}</td></tr>"
        for o in orders
    ) or "<tr><td colspan='7' style='text-align:center'>今日无交易指令</td></tr>"

    pos_rows = "".join(
        f"<tr><td>{p['ts_code']}</td><td>{p['name']}</td><td>{p['qty']}</td>"
        f"<td>{p['avg_cost']:.2f}</td><td>{p['price']:.2f}</td><td>{_pct(p['pnl_pct'])}</td>"
        f"<td>{p['days']}</td><td>{p['stop_price']:.2f}</td></tr>"
        for p in positions
    ) or "<tr><td colspan='8' style='text-align:center'>当前空仓</td></tr>"

    score_rows = "".join(
        f"<tr><td>{s['rank']}</td><td>{s['ts_code']} {s['name']}</td>"
        f"<td style='text-align:left'>{'；'.join(s['reasons']) or '—'}</td></tr>"
        for s in top_scores
    )

    warn_html = "".join(f"<div class='warn'>⚠️ {w}</div>" for w in warnings)
    comp = regime
    return f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8"><style>{CSS}</style></head><body>
<h1 style="font-size:20px">stock5 每日报告 · {date}</h1>

<h2>组合概览</h2>
<div>
<span class="kpi">最新净值<br><b>{nav:,.0f}</b> 元</span>
<span class="kpi">当日收益<br><b>{_pct(ret_1d)}</b></span>
<span class="kpi">基准(沪深300)当日<br><b>{_pct(bench_ret_1d)}</b></span>
<span class="kpi">今年以来<br><b>{_pct(ret_ytd)}</b></span>
<span class="kpi">现金<br><b>{cash:,.0f}</b> 元</span>
</div>

<h2>市场状态</h2>
<p>综合评分 <b>{comp.get("score", 0):.2f}</b> → 仓位档位 <b>{tier:.0%}（{TIER_LABEL.get(tier, "")}）</b></p>
<p class="meta">指数趋势 {comp.get("trend", 0):.2f} ｜ 市场宽度 {comp.get("breadth", 0):.2f} ｜
涨停梯队 {comp.get("limitup", 0):.2f} ｜ 波动率 {comp.get("volatility", 0):.2f}</p>

<h2>明日交易指令</h2>
<table><thead><tr><th>方向</th><th>股票</th><th>数量</th><th>参考价</th><th>限价区间</th>
<th>策略</th><th>理由</th></tr></thead><tbody>{order_rows}</tbody></table>
<p class="meta">建议开盘后以限价区间内挂单；涨停开盘的买入指令自动作废，跌停开盘的卖出指令顺延。</p>

<h2>当前持仓</h2>
<table><thead><tr><th>代码</th><th>名称</th><th>数量</th><th>成本</th><th>现价</th>
<th>盈亏</th><th>持有天数</th><th>止损价</th></tr></thead><tbody>{pos_rows}</tbody></table>

<h2>模型评分十强</h2>
<table><thead><tr><th>排名</th><th>股票</th><th>主要驱动因子</th></tr></thead><tbody>{score_rows}</tbody></table>

<h2>风险提示</h2>{warn_html or "<p class='meta'>无</p>"}
<p class="meta">本邮件由 stock5 量化系统自动生成，仅供参考，不构成投资建议。历史回测存在幸存者偏差。</p>
</body></html>"""


def send_email(subject: str, html: str, to: str | None = None) -> None:
    s = get_settings()
    if not s.smtp_server or not s.smtp_user:
        logger.warning("SMTP not configured; email skipped")
        return
    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = s.smtp_user
    msg["To"] = to or s.smtp_user
    msg.attach(MIMEText(html, "html", "utf-8"))
    ctx = ssl.create_default_context()
    with smtplib.SMTP_SSL(s.smtp_server, s.smtp_port, context=ctx, timeout=30) as server:
        server.login(s.smtp_user, s.smtp_password)
        server.sendmail(s.smtp_user, [to or s.smtp_user], msg.as_string())
    logger.info(f"email sent: {subject}")
