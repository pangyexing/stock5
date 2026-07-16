"""Monthly refit job: re-evaluate factor zoo, retrain walk-forward tail, report."""

from __future__ import annotations

import datetime as dt

from loguru import logger

from stock5.live.alerts import alert_failure


def run_refit() -> None:
    try:
        from stock5.factors.evaluate import evaluate_cli
        from stock5.models.train import walk_forward_train
        from stock5.models.registry import latest_model_id
        from stock5.models.explain import gain_importance
        from stock5.report.daily_email import send_email

        evaluate_cli(all_=True)          # refresh gate with latest data
        walk_forward_train()             # full walk-forward keeps scores store consistent
        model_id = latest_model_id()
        imp = gain_importance(model_id, top=20)
        rows = "".join(
            f"<tr><td>{r['factor']}</td><td>{r['desc']}</td><td>{r['gain']:.0f}</td></tr>"
            for r in imp.iter_rows(named=True)
        )
        html = f"""<html><body style="font-family:'Microsoft YaHei',sans-serif">
<h2>stock5 月度重训完成 · {dt.date.today()}</h2>
<p>最新模型：<b>{model_id}</b></p>
<h3>前20重要因子（增益）</h3>
<table border="0" cellpadding="6" style="border-collapse:collapse;font-size:13px">
<tr><th>因子</th><th>说明</th><th>增益</th></tr>{rows}</table>
</body></html>"""
        send_email(f"[stock5] 月度重训报告 {dt.date.today()}", html)
        logger.info("refit complete")
    except Exception as e:
        logger.exception("refit failed")
        alert_failure("月度重训", e)
        raise
