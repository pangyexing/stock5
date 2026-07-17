"""Factor evaluation: RankIC / ICIR / decay / quintile portfolios / correlation,
acceptance gate (multi-horizon entry + trailing-IC retirement), HTML dashboard.

Status lifecycle (q5_factor_meta.status):
    candidate -> accepted | redundant     fresh pass of the entry gate at any
                                          configured horizon (10d or 20d)
    accepted/redundant -> retired         trailing-12m |RankIC| below
                                          ic_frac * bar on every accepted
                                          horizon for consec_evals spaced evals
Zoo members (accepted/redundant) are grandfathered past the full-sample entry
gate — they exit only through retirement. `retired` is sticky; revival is a
manual `UPDATE q5_factor_meta SET status='candidate', consec_fail=0 WHERE ...`.
"""

from __future__ import annotations

import datetime as dt
import json
from typing import Callable

import numpy as np
import polars as pl
from loguru import logger

from stock5.config import get_base_config, load_yaml
from stock5.factors.compute import load_factor
from stock5.factors.labels import load_labels
from stock5.factors.spec import load_library
from stock5.utils import db

HORIZONS = (1, 5, 10, 20, 40, 60)  # 40/60 measure decay only — the gate stays 10/20
REGIME_SLICE_HORIZONS = (10, 20)   # gate horizons only — keeps eval_metrics compact
REGIME_MIN_DATES = 30              # skip tier slices with fewer IC observations


def decay_metrics(metrics: dict) -> dict:
    """IC term-structure summary from the multi-horizon RankICs.

    peak_h      — horizon with the largest |RankIC|
    half_life_h — first horizon after the peak where |RankIC| falls to half the
                  peak level (linear interpolation between measured horizons);
                  absent if |IC| never halves within the measured range
    reversal_h  — first measured horizon after the peak where the IC sign flips;
                  absent if the sign never flips
    """
    pts = [
        (h, metrics[f"rankic_{h}"]) for h in HORIZONS
        if f"rankic_{h}" in metrics and metrics[f"rankic_{h}"] == metrics[f"rankic_{h}"]
    ]
    if len(pts) < 2:
        return {}
    hs = np.array([p[0] for p in pts], dtype=float)
    ics = np.array([p[1] for p in pts], dtype=float)
    k = int(np.argmax(np.abs(ics)))
    out: dict = {"peak_h": float(hs[k]), "peak_ic": float(ics[k])}
    half = abs(ics[k]) / 2.0
    for i in range(k + 1, len(pts)):
        if abs(ics[i]) <= half:
            prev_v, cur_v = abs(ics[i - 1]), abs(ics[i])
            frac = (prev_v - half) / max(prev_v - cur_v, 1e-12)
            out["half_life_h"] = float(hs[i - 1] + frac * (hs[i] - hs[i - 1]))
            break
    for i in range(k + 1, len(pts)):
        if ics[i] != 0 and np.sign(ics[i]) != np.sign(ics[k]):
            out["reversal_h"] = float(hs[i])
            break
    return out


def regime_slices(ics: pl.DataFrame, regime: pl.DataFrame, horizon: int) -> dict:
    """Mean RankIC per regime tier -> {'rankic_<h>_tier<int(tier*100)>': ic}."""
    j = ics.join(regime.select("trade_date", "tier"), on="trade_date", how="inner")
    out = {}
    for (tier,), g in j.group_by("tier"):
        arr = g["ic"].to_numpy()
        if arr.size >= REGIME_MIN_DATES:
            out[f"rankic_{horizon}_tier{int(round(tier * 100))}"] = float(np.nanmean(arr))
    return out


def _load_regime_or_none() -> pl.DataFrame | None:
    from stock5.regime import load_regime

    try:
        return load_regime()
    except FileNotFoundError:
        logger.warning("regime.parquet missing — per-regime IC slices skipped (run `stock5 regime`)")
        return None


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


def evaluate_factor(
    name: str,
    labels: pl.DataFrame | None = None,
    trailing_days: int = 365,
    regime: pl.DataFrame | None = None,
) -> dict:
    fac = load_factor(name, std=True)
    labels = labels if labels is not None else load_labels()
    joined = fac.join(labels, on=["trade_date", "ts_code"], how="inner")

    metrics: dict = {"name": name}
    asof = joined["trade_date"].max() if not joined.is_empty() else None
    for h in HORIZONS:
        ics = _rank_ic_by_date(joined, h)
        if ics.is_empty():
            continue
        arr = ics["ic"].to_numpy()
        metrics[f"rankic_{h}"] = float(np.nanmean(arr))
        std = float(np.nanstd(arr))
        metrics[f"icir_{h}"] = float(np.nanmean(arr) / std) if std > 0 else 0.0
        # trailing window (~12m) feeds the retirement check
        cut = asof - dt.timedelta(days=trailing_days)
        tail = ics.filter(pl.col("trade_date") >= cut)["ic"].to_numpy()
        if tail.size:
            metrics[f"rankic_{h}_12m"] = float(np.nanmean(tail))
            tstd = float(np.nanstd(tail))
            metrics[f"icir_{h}_12m"] = float(np.nanmean(tail) / tstd) if tstd > 0 else 0.0
        if regime is not None and h in REGIME_SLICE_HORIZONS:
            metrics.update(regime_slices(ics, regime, h))
    # annualized ICIR on 10d horizon (sqrt(24) ~ non-overlapping periods/yr)
    if "icir_10" in metrics:
        metrics["icir_10_ann"] = metrics["icir_10"] * np.sqrt(24)
    metrics.update(decay_metrics(metrics))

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


def _parse_horizons(val: str | None) -> list[int]:
    return [int(x) for x in str(val).split(",") if x] if val else []


def apply_gate(
    all_metrics: list[dict],
    prev: dict[str, dict],
    cfg: dict,
    asof: dt.date,
    corr_provider: Callable[[list[str]], pl.DataFrame],
) -> pl.DataFrame:
    """Pure gate logic (no DB / parquet): entry at any configured horizon,
    grandfathering for zoo members, trailing-IC retirement with hysteresis,
    and the greedy redundancy pass.

    prev: per-name {status, accepted_horizon, consec_fail, last_fail_date}
    corr_provider: names -> wide frame of std values (production: zoo_correlation)
    """
    horizons_cfg = {int(k): dict(v) for k, v in (cfg.get("horizons") or {}).items()}
    min_cov = float(cfg.get("min_coverage", 0.50))
    max_corr = float(cfg.get("max_corr_vs_zoo", 0.70))
    retire = cfg.get("retire") or {}
    ic_frac = float(retire.get("ic_frac", 0.50))
    consec_evals = int(retire.get("consec_evals", 2))
    min_gap = int(retire.get("min_days_between_evals", 20))

    rows = []
    for m in all_metrics:
        name = m["name"]
        p = prev.get(name) or {}
        prev_status = p.get("status") or "candidate"
        in_zoo = prev_status in ("accepted", "redundant")

        fresh = [
            h for h, thr in horizons_cfg.items()
            if abs(m.get(f"rankic_{h}") or 0.0) >= float(thr["min_abs_rankic"])
            and abs(m.get(f"icir_{h}") or 0.0) >= float(thr["min_icir"])
        ]
        cov_ok = (m.get("coverage") or 0.0) >= min_cov
        fresh_pass = bool(fresh) and cov_ok

        # retirement bookkeeping (zoo members only)
        consec_fail = int(p.get("consec_fail") or 0)
        last_fail = p.get("last_fail_date")
        decayed = False
        if in_zoo:
            check_h = _parse_horizons(p.get("accepted_horizon")) or fresh or [10]
            trailing_ok = any(
                h in horizons_cfg
                and abs(m.get(f"rankic_{h}_12m") or 0.0)
                >= ic_frac * float(horizons_cfg[h]["min_abs_rankic"])
                for h in check_h
            )
            decayed = not trailing_ok
            if trailing_ok:
                consec_fail, last_fail = 0, None
            elif last_fail is None or (asof - last_fail).days >= min_gap:
                consec_fail, last_fail = consec_fail + 1, asof

        retired = prev_status == "retired" or (in_zoo and consec_fail >= consec_evals)
        eligible = (fresh_pass or in_zoo) and not retired

        # threshold-normalized strength: 20d factors compete fairly with 10d ones
        strength = max(
            (abs(m.get(f"rankic_{h}") or 0.0) / float(thr["min_abs_rankic"])
             for h, thr in horizons_cfg.items()),
            default=0.0,
        )
        acc_h = ",".join(str(h) for h in sorted(fresh)) if fresh else (
            p.get("accepted_horizon") or None
        )
        rows.append({
            "name": name, "eligible": eligible, "retired": retired,
            "fresh_pass": fresh_pass, "decayed": decayed, "strength": strength,
            "accepted_horizon": acc_h, "consec_fail": consec_fail,
            "last_fail_date": last_fail,
        })

    # redundancy: greedy keep in threshold-normalized strength order
    order = [r["name"] for r in sorted(rows, key=lambda r: -r["strength"]) if r["eligible"]]
    kept: list[str] = []
    if order:
        merged = corr_provider(order)
        for n in order:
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

    for r in rows:
        if r["retired"]:
            r["status"] = "retired"
        elif r["name"] in kept:
            r["status"] = "accepted"
        elif r["eligible"]:
            r["status"] = "redundant"
        else:
            r["status"] = "candidate"
        if r["status"] == "candidate":
            r["accepted_horizon"] = None

    status_df = pl.DataFrame(
        rows,
        schema_overrides={"accepted_horizon": pl.Utf8, "last_fail_date": pl.Date},
    ).drop("retired")
    return pl.DataFrame(all_metrics).join(status_df, on="name", how="left")


def gate_and_persist(all_metrics: list[dict], asof: dt.date | None = None) -> pl.DataFrame:
    """Load previous statuses, apply the gate, persist to q5_factor_meta."""
    cfg = load_yaml("factors").get("gate", {})
    if asof is None:
        asof = load_labels()["trade_date"].max()
    prev = {
        r[0]: {"status": r[1], "accepted_horizon": r[2],
               "consec_fail": r[3], "last_fail_date": r[4]}
        for r in db.fetch_all(
            "SELECT name, status, accepted_horizon, consec_fail, last_fail_date "
            "FROM q5_factor_meta"
        )
    }
    df = apply_gate(all_metrics, prev, cfg, asof, zoo_correlation)
    skip = {"name", "status", "accepted_horizon", "last_fail_date", "consec_fail"}
    for row in df.iter_rows(named=True):
        metrics_json = json.dumps({
            k: v for k, v in row.items()
            if k not in skip and isinstance(v, (int, float)) and v == v
        })
        db.execute(
            "UPDATE q5_factor_meta SET status = %s, eval_metrics = %s, "
            "accepted_horizon = %s, consec_fail = %s, last_fail_date = %s, "
            "updated_at = now() WHERE name = %s",
            (row["status"], metrics_json, row["accepted_horizon"],
             row["consec_fail"], row["last_fail_date"], row["name"]),
        )
    return df


def evaluate_cli(name: str | None = None, all_: bool = False) -> None:
    registry = load_library()
    labels = load_labels()
    retire_cfg = load_yaml("factors").get("gate", {}).get("retire") or {}
    trailing = int(retire_cfg.get("trailing_days", 365))
    names = list(registry) if all_ or not name else [name]
    regime = _load_regime_or_none()
    results = []
    for i, n in enumerate(names, 1):
        try:
            m = evaluate_factor(n, labels, trailing_days=trailing, regime=regime)
            results.append(m)
            logger.info(
                f"[{i}/{len(names)}] {n}: RankIC10={m.get('rankic_10', float('nan')):+.3f} "
                f"ICIR10={m.get('icir_10', float('nan')):+.2f} "
                f"RankIC20={m.get('rankic_20', float('nan')):+.3f} "
                f"cov={m.get('coverage', 0):.0%}"
            )
        except FileNotFoundError:
            logger.warning(f"{n}: not computed yet")
        except Exception as e:
            logger.error(f"{n}: eval failed: {e}")
    if all_ and results:
        df = gate_and_persist(results, asof=labels["trade_date"].max())
        out = get_base_config().paths.reports / "factor_zoo.html"
        _render_dashboard(df, out)
        n_acc = df.filter(pl.col("status") == "accepted").height
        n_ret = df.filter(pl.col("status") == "retired").height
        logger.info(f"accepted {n_acc}/{len(df)} factors ({n_ret} retired) -> {out}")


def _identity_tooltip(spec) -> str:
    if spec is None or not spec.has_identity_card:
        return ""
    return (
        f"机制: {spec.hypothesis}&#10;数据: {', '.join(spec.data_sources)}&#10;"
        f"预期周期: {spec.expected_horizon}&#10;失效条件: {spec.failure_conditions}"
    )


def _decay_cells(r: dict) -> tuple[str, str]:
    """-> (peak, half-life/reversal) display cells for the dashboard."""
    if r.get("peak_h") is None:
        return "—", "—"
    peak = f"{r['peak_h']:.0f}d"
    hl = f"{r['half_life_h']:.0f}d" if r.get("half_life_h") is not None else f"&gt;{max(HORIZONS)}d"
    rev = f"↩{r['reversal_h']:.0f}" if r.get("reversal_h") is not None else "—"
    return peak, f"{hl}/{rev}"


def _regime_cell(r: dict) -> str:
    """IC10 per regime tier, ×100, weakest→strongest (0.5/0.7/0.9/1.0)."""
    vals = [r.get(f"rankic_10_tier{t}") for t in (50, 70, 90, 100)]
    if all(v is None for v in vals):
        return "—"
    return "/".join("·" if v is None else f"{v * 100:+.1f}" for v in vals)


_SORT_JS = """document.querySelectorAll('th').forEach((th,i)=>{th.style.cursor='pointer';
th.onclick=()=>{const tb=th.closest('table').tBodies[0];const rows=[...tb.rows];
const asc=th.dataset.asc!=='1';th.dataset.asc=asc?'1':'0';
rows.sort((a,b)=>{const x=a.cells[i].innerText,y=b.cells[i].innerText;
const nx=parseFloat(x.replace(/[^\\d.+-]/g,'')),ny=parseFloat(y.replace(/[^\\d.+-]/g,''));
const c=(isNaN(nx)||isNaN(ny))?x.localeCompare(y):nx-ny;return asc?c:-c;});
rows.forEach(r=>tb.appendChild(r));};});"""


def _render_dashboard(df: pl.DataFrame, out_path) -> None:
    registry = load_library()
    rows = []
    for r in df.sort("strength", descending=True).iter_rows(named=True):
        spec = registry.get(r["name"])
        badge = {"accepted": "✅", "redundant": "♻️", "candidate": "—",
                 "retired": "🛑"}.get(r["status"], "?")
        decay = f"⚠️×{r['consec_fail']}" if r.get("decayed") else "—"
        card = _identity_tooltip(spec)
        name_cell = f'<span title="{card}">📇{r["name"]}</span>' if card else r["name"]
        peak, hl = _decay_cells(r)
        rows.append(
            f"<tr><td>{badge}</td><td>{name_cell}</td><td>{spec.category if spec else ''}</td>"
            f"<td>{spec.description_zh if spec else ''}</td>"
            f"<td>{r.get('accepted_horizon') or '—'}</td>"
            f"<td>{peak}</td><td>{hl}</td>"
            f"<td>{r.get('rankic_10') or 0:+.3f}</td><td>{r.get('icir_10') or 0:+.2f}</td>"
            f"<td>{r.get('rankic_20') or 0:+.3f}</td><td>{r.get('icir_20') or 0:+.2f}</td>"
            f"<td>{r.get('rankic_10_12m') or 0:+.3f}</td>"
            f"<td>{r.get('rankic_20_12m') or 0:+.3f}</td>"
            f"<td>{decay}</td>"
            f"<td>{_regime_cell(r)}</td>"
            f"<td>{(r.get('q5_minus_q1_10d') or 0) * 100:+.2f}%</td>"
            f"<td>{r.get('monotonicity') or 0:+.2f}</td>"
            f"<td>{r.get('coverage') or 0:.0%}</td></tr>"
        )
    html = f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>因子库评估看板</title><style>
body{{font-family:'Noto Sans SC',sans-serif;max-width:1600px;margin:24px auto;padding:0 12px}}
table{{border-collapse:collapse;width:100%;font-size:13px}}
th,td{{padding:6px 8px;border-bottom:1px solid #e9ecef;text-align:right}}
td:nth-child(-n+4),th:nth-child(-n+4){{text-align:left}}
th{{background:#f8f9fa;position:sticky;top:0}}
</style></head><body>
<h1>因子库评估看板</h1>
<p>评估区间：2018 →（多周期准入：10日或20日 RankIC 达标）｜ ✅ 已入选 ♻️ 冗余（与更强因子相关&gt;0.7）
🛑 已退役（近1年IC持续衰减） — 未达标｜衰减列 ⚠️×N = 连续 N 次月评未过近1年IC检查</p>
<p>📇 = 有因子身份证（悬停因子名查看机制/数据/预期周期/失效条件）｜峰值 = |IC|最大的持有期，
半衰/反转 = 峰值后|IC|降至一半的持有期 / IC变号的持有期｜分市态IC10×100 按市场状态档
（0.5弱→1.0强，来自regime模型）切片｜点击表头排序（如按峰值周期分组）</p>
<table><thead><tr><th>状态</th><th>因子</th><th>类别</th><th>说明</th><th>入选周期</th>
<th>峰值</th><th>半衰/反转</th>
<th>RankIC10</th><th>ICIR10</th><th>RankIC20</th><th>ICIR20</th>
<th>IC10近1年</th><th>IC20近1年</th><th>衰减</th><th>分市态IC10×100</th>
<th>Q5-Q1(10日)</th><th>单调性</th><th>覆盖率</th></tr></thead><tbody>{"".join(rows)}</tbody></table>
<script>{_SORT_JS}</script>
</body></html>"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
