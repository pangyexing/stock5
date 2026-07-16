"""Failure alerting for live jobs."""

from __future__ import annotations

import traceback

from loguru import logger

from stock5.report.daily_email import send_email


def alert_failure(job: str, exc: Exception) -> None:
    tb = traceback.format_exc(limit=12)
    html = f"""<html><body style="font-family:monospace">
<h2>[stock5 错误] {job} 运行失败</h2>
<p><b>{type(exc).__name__}: {exc}</b></p>
<pre style="background:#f8f9fa;padding:12px;font-size:12px">{tb}</pre>
</body></html>"""
    try:
        send_email(f"[stock5 错误] {job} 运行失败", html)
    except Exception as e:  # pragma: no cover
        logger.error(f"alert email failed too: {e}")
