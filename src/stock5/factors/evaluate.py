"""Factor evaluation: RankIC / ICIR / decay / quintile portfolios / correlation,
acceptance gate, and HTML dashboard."""

from __future__ import annotations

import json

import numpy as np
import polars as pl
from loguru import logger

from stock5.config import get_base_config, load_yaml
from stock5.factors.compute import load_factor
from stock5.factors.labels import load_labels
from stock5.factors.spec import load_library
from stock5.utils import db

HORIZONS = (1, 5, 10, 20)


def _rank_ic_by_date(joined: pl.DataFrame, horizon: int) -> pl.DataFrame:
    """Spearman IC per date = Pearson corr of within-date ranks."""
    col = f"exc_{horizon}"
    df = joined.drop_nulls(["value", col]).filter(
        pl.col(col).is_not_nan(), pl.col("value").is_not_nan()
    ).with_columns(
        rv=pl.col("value").rank().over("trade_date"),
        rr=pl.col(col).rank().over("trade_date"),
    )
    return (
        df.group_by("trade_date")
        .agg(ic=pl.corr("rv", "rr"), n=pl.len())
        .filter(pl.col("n") >= 100)
        .sort("trade_date")
    )


def evaluate_factor(name: str, labels: pl.DataFrame | None = None) -> dict:
    fac = load_factor(name, std=True)
    labels = labels if labels is not None else load_labels()
    joined = fac.join(labels, on=["trade_date", "ts_code"], how="inner")

    metrics: dict = {"name": name}
    for h in HORIZONS:
        ics = _rank_ic_by_date(joined, h)
        if ics.is_empty():
            continue
        arr = ics["ic"].to_numpy()
        metrics[f"rankic_{h}"] = float(np.nanmean(arr))
        std = float(np.nanstd(arr))
        metrics[f"icir_{h}"] = float(np.nanmean(arr) / std) if std > 0 else 0.0
    # annualized ICIR on 10d horizon (sqrt(24) ~ non-overlapping periods/yr)
    if "icir_10" in metrics:
        metrics["icir_10_ann"] = metrics["icir_10"] * np.sqrt(24)

    # coverage: factor rows / label rows per date
    cov = (
        joined.group_by("trade_date").len().rename({"len": "nf"})
        .join(labels.group_by("trade_date").len().rename({"len": "nu"}), on="trade_date")
        .select((pl.col("nf") / pl.col("nu")).mean())
        .item()
    )
    metrics["coverage"] = float(cov)

    # quintile spread (10d horizon, weekly sampled dates)
    q = (
        joined.drop_nulls(["value", "exc_10"])
        .with_columns(
            qt=(pl.col("value").rank("ordinal").over("trade_date") * 5
                / pl.len().over("trade_date")).ceil().clip(1, 5)
        )
        .group_by("qt")
        .agg(pl.col("exc_10").mean())
        .sort("qt")
    )
    if len(q) == 5:
        spread = q["exc_10"][-1] - q["exc_10"][0]
        metrics["q5_minus_q1_10d"] = float(spread)
        vals = q["exc_10"].to_numpy()
        metrics["monotonicity"] = float(np.corrcoef(np.arange(5), vals)[0, 1])

    # factor autocorrelation (5d), sampled
    dates = sorted(fac["trade_date"].unique().to_list())[::21]
    acs = []
    fac_idx = fac.partition_by("trade_date", as_dict=True)
    for d in dates:
        d5 = [x for x in fac_idx if x[0] > d]
        if not d5:
            continue
        a = fac_idx[(d,)]
        b = fac_idx[d5[0]]
        m = a.join(b, on="ts_code", suffix="_b")
        if len(m) > 200:
            acs.append(m.select(pl.corr(pl.col("value").rank(), pl.col("value_b").rank())).item())
    if acs:
        metrics["autocorr"] = float(np.nanmean(np.array(acs, dtype=float)))
    return metrics


def zoo_correlation(names: list[str], sample_every: int = 10) -> pl.DataFrame:
    """Pairwise rank-corr of std factor values on sampled dates."""
    frames = []
    for n in names:
        f = load_factor(n, std=True).rename({"value": n})
        frames.append(f)
    merged = frames[0]
    for f in frames[1:]:
        merged = merged.join(f, on=["trade_date", "ts_code"], how="full", coalesce=True)
    dates = sorted(merged["trade_date"].unique().to_list())[::sample_every]
    merged = merged.filter(pl.col("trade_date").is_in(dates))
    return merged


def gate_and_persist(all_metrics: list[dict]) -> pl.DataFrame:
    """Apply acceptance gate incl. redundancy check; persist status to q5_factor_meta."""
    cfg = load_yaml("factors").get("gate", {})
    min_ic = cfg.get("min_abs_rankic_10", 0.02)
    min_icir = cfg.get("min_icir_10", 0.30)
    max_corr = cfg.get("max_corr_vs_zoo", 0.70)
    min_cov = cfg.get("min_coverage", 0.50)

    df = pl.DataFrame(all_metrics)
    df = df.with_columns(
        ic_ok=pl.col("rankic_10").abs() >= min_ic,
        icir_ok=(pl.col("icir_10").abs() >= min_icir) if "icir_10" in df.columns else pl.lit(False),
        cov_ok=pl.col("coverage") >= min_cov,
    ).with_columns(passed=pl.col("ic_ok") & pl.col("icir_ok") & pl.col("cov_ok"))

    # redundancy: greedy keep in |rankic_10| order
    candidates = (
        df.filter(pl.col("passed")).sort(pl.col("rankic_10").abs(), descending=True)["name"].to_list()
    )
    kept: list[str] = []
    if candidates:
        merged = zoo_correlation(candidates)
        for n in candidates:
            redundant = False
            for k in kept:
                sub = merged.drop_nulls([n, k])
                if len(sub) > 500:
                    c = sub.select(pl.corr(pl.col(n).rank(), pl.col(k).rank())).item()
                    if c is not None and abs(c) > max_corr:
                        redundant = True
                        break
            if not redundant:
                kept.append(n)

    df = df.with_columns(
        status=pl.when(pl.col("name").is_in(kept))
        .then(pl.lit("accepted"))
        .when(pl.col("passed"))
        .then(pl.lit("redundant"))
        .otherwise(pl.lit("candidate"))
    )
    for row in df.iter_rows(named=True):
        db.execute(
            "UPDATE q5_factor_meta SET status = %s, eval_metrics = %s, updated_at = now() "
            "WHERE name = %s",
            (row["status"], json.dumps({k: v for k, v in row.items()
                                        if isinstance(v, (int, float)) and v == v}), row["name"]),
        )
    return df


def evaluate_cli(name: str | None = None, all_: bool = False) -> None:
    registry = load_library()
    labels = load_labels()
    names = list(registry) if all_ or not name else [name]
    results = []
    for i, n in enumerate(names, 1):
        try:
            m = evaluate_factor(n, labels)
            results.append(m)
            logger.info(
                f"[{i}/{len(names)}] {n}: RankIC10={m.get('rankic_10', float('nan')):+.3f} "
                f"ICIR10={m.get('icir_10', float('nan')):+.2f} cov={m.get('coverage', 0):.0%}"
            )
        except FileNotFoundError:
            logger.warning(f"{n}: not computed yet")
        except Exception as e:
            logger.error(f"{n}: eval failed: {e}")
    if all_ and results:
        df = gate_and_persist(results)
        out = get_base_config().paths.reports / "factor_zoo.html"
        _render_dashboard(df, out)
        n_acc = df.filter(pl.col("status") == "accepted").height
        logger.info(f"accepted {n_acc}/{len(df)} factors -> {out}")


def _render_dashboard(df: pl.DataFrame, out_path) -> None:
    registry = load_library()
    rows = []
    for r in df.sort(pl.col("rankic_10").abs(), descending=True).iter_rows(named=True):
        spec = registry.get(r["name"])
        badge = {"accepted": "✅", "redundant": "♻️", "candidate": "—"}.get(r["status"], "?")
        rows.append(
            f"<tr><td>{badge}</td><td>{r['name']}</td><td>{spec.category if spec else ''}</td>"
            f"<td>{spec.description_zh if spec else ''}</td>"
            f"<td>{r.get('rankic_10') or 0:+.3f}</td><td>{r.get('icir_10') or 0:+.2f}</td>"
            f"<td>{r.get('rankic_5') or 0:+.3f}</td><td>{r.get('rankic_20') or 0:+.3f}</td>"
            f"<td>{(r.get('q5_minus_q1_10d') or 0) * 100:+.2f}%</td>"
            f"<td>{r.get('monotonicity') or 0:+.2f}</td>"
            f"<td>{r.get('autocorr') or 0:.2f}</td><td>{r.get('coverage') or 0:.0%}</td></tr>"
        )
    html = f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>因子库评估看板</title><style>
body{{font-family:'Noto Sans SC',sans-serif;max-width:1250px;margin:24px auto;padding:0 12px}}
table{{border-collapse:collapse;width:100%;font-size:13px}}
th,td{{padding:6px 8px;border-bottom:1px solid #e9ecef;text-align:right}}
td:nth-child(-n+4),th:nth-child(-n+4){{text-align:left}}
th{{background:#f8f9fa;position:sticky;top:0}}
</style></head><body>
<h1>因子库评估看板</h1>
<p>评估区间：2018 →（10日超额收益 RankIC）｜ ✅ 已入选 ♻️ 冗余（与更强因子相关>0.7） — 未达标</p>
<table><thead><tr><th>状态</th><th>因子</th><th>类别</th><th>说明</th><th>RankIC10</th>
<th>ICIR10</th><th>RankIC5</th><th>RankIC20</th><th>Q5-Q1(10日)</th><th>单调性</th>
<th>自相关</th><th>覆盖率</th></tr></thead><tbody>{"".join(rows)}</tbody></table>
</body></html>"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
