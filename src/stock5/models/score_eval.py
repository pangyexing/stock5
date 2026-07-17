"""Cross-sectional score-set evaluation — the experiment decision harness.

Single-path backtest deltas < ~3pp/yr are noise (measured across benign scoring
changes), so experiments are judged on cross-sectional statistics instead:
RankIC, the decile curve (does the TOP separate?), top-k capture, and above all
the per-date PAIRED diff of top-10 capture vs a baseline score set — pairing on
identical dates removes most market noise. Newey–West t-stats throughout
(overlapping forward-return windows induce serial correlation up to the horizon).
"""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path

import numpy as np
import polars as pl
from loguru import logger

from stock5.config import get_base_config
from stock5.factors.labels import load_labels

HORIZONS = (5, 10, 20)
TOP_KS = (10, 20, 50)
CHURN_STRIDE = 5  # ~weekly


def nw_tstat(x: np.ndarray, lag: int) -> float:
    """t-stat of mean(x) with Newey–West (Bartlett) standard errors up to `lag`."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < lag + 2:
        return float("nan")
    xc = x - x.mean()
    s = float(xc @ xc) / n
    for k in range(1, lag + 1):
        gamma_k = float(xc[k:] @ xc[:-k]) / n
        s += 2.0 * (1.0 - k / (lag + 1.0)) * gamma_k
    se = math.sqrt(max(s, 0.0) / n)
    return float(x.mean() / (se + 1e-18))


def _ranked(scores: pl.DataFrame) -> pl.DataFrame:
    """Add per-date descending ordinal rank (1 = best score, ties broken stably —
    mirrors the strategy's sort) and per-date decile 0..9 of the score."""
    return scores.with_columns(
        rank=pl.col("score").rank(method="ordinal", descending=True).over("trade_date"),
        n=pl.col("score").count().over("trade_date"),
    ).with_columns(
        decile=((pl.col("n") - pl.col("rank")) * 10 // pl.col("n")).clip(0, 9)
    )


def _join_labels(
    scores: pl.DataFrame, start: dt.date | None, end: dt.date | None
) -> pl.DataFrame:
    labels = load_labels().select(
        "trade_date", "ts_code", *[f"exc_{h}" for h in HORIZONS]
    ).with_columns(pl.col(f"exc_{h}").fill_nan(None) for h in HORIZONS)
    j = scores.join(labels, on=["trade_date", "ts_code"], how="left")
    if start:
        j = j.filter(pl.col("trade_date") >= start)
    if end:
        j = j.filter(pl.col("trade_date") <= end)
    return _ranked(j)


def _daily_ic(j: pl.DataFrame, h: int) -> pl.DataFrame:
    """-> (trade_date, ic) daily cross-sectional RankIC series for horizon h."""
    return (
        j.drop_nulls(f"exc_{h}")
        .with_columns(
            rs=pl.col("score").rank().over("trade_date"),
            ry=pl.col(f"exc_{h}").rank().over("trade_date"),
        )
        .group_by("trade_date")
        .agg(ic=pl.corr("rs", "ry"))
        .filter(pl.col("ic").is_not_nan())
        .sort("trade_date")
    )


def _daily_capture(j: pl.DataFrame, h: int, k: int) -> pl.DataFrame:
    """-> (trade_date, cap) daily mean excess fwd return (pp) of the top-k picks."""
    return (
        j.filter(pl.col("rank") <= k)
        .drop_nulls(f"exc_{h}")
        .group_by("trade_date")
        .agg(cap=pl.col(f"exc_{h}").mean() * 100)
        .sort("trade_date")
    )


def _by_year(daily: pl.DataFrame, col: str) -> dict[str, float]:
    out = daily.group_by(pl.col("trade_date").dt.year().alias("year")).agg(
        v=pl.col(col).mean()
    ).sort("year")
    return {str(y): round(float(v), 4) for y, v in out.iter_rows()}


def _regime_tiers() -> pl.DataFrame | None:
    """(trade_date, tier) from the regime model, or None if not built yet."""
    from stock5.regime import load_regime

    try:
        return load_regime().select("trade_date", "tier")
    except FileNotFoundError:
        return None


def _by_regime(daily: pl.DataFrame, col: str, tiers: pl.DataFrame) -> dict[str, float]:
    """Mean of a daily series per regime tier (mirrors _by_year; keyed '0.5'..'1.0')."""
    out = (
        daily.join(tiers, on="trade_date", how="inner")
        .group_by("tier")
        .agg(v=pl.col(col).mean(), n=pl.len())
        .sort("tier")
    )
    return {f"{t:.1f}": round(float(v), 4) for t, v, n in out.iter_rows() if n >= 30}


def _churn(j: pl.DataFrame, k: int) -> float:
    """Mean Jaccard overlap of consecutive ~weekly top-k sets (higher = stabler)."""
    dates = sorted(j["trade_date"].unique().to_list())[::CHURN_STRIDE]
    tops = {
        d: set(g.filter(pl.col("rank") <= k)["ts_code"].to_list())
        for d, g in j.filter(pl.col("trade_date").is_in(dates))
        .partition_by("trade_date", as_dict=True).items()
    }
    tops = {d[0] if isinstance(d, tuple) else d: v for d, v in tops.items()}
    ordered = [tops[d] for d in sorted(tops)]
    jac = [
        len(a & b) / max(len(a | b), 1)
        for a, b in zip(ordered, ordered[1:])
        if a or b
    ]
    return float(np.mean(jac)) if jac else float("nan")


def _paired_diff(a: pl.DataFrame, b: pl.DataFrame, col: str, lag: int) -> dict:
    """Per-date paired diff (a − b) on common dates: mean + NW t of the diff series."""
    m = a.join(b, on="trade_date", how="inner", suffix="_b").sort("trade_date")
    d = (m[col] - m[f"{col}_b"]).to_numpy()
    return {
        "n_common_dates": len(m),
        "mean_diff": round(float(np.nanmean(d)), 5) if len(m) else float("nan"),
        "nw_t": round(nw_tstat(d, lag), 2),
    }


def evaluate_scores(
    scores_file: Path,
    baseline_file: Path | None = None,
    start: dt.date | None = None,
    end: dt.date | None = None,
) -> dict:
    scores = pl.read_parquet(scores_file).select("trade_date", "ts_code", "score")
    j = _join_labels(scores, start, end)
    dates = j["trade_date"].unique()
    report: dict = {
        "scores": str(scores_file),
        "start": str(dates.min()), "end": str(dates.max()),
        "n_dates": len(dates),
        "avg_names_per_date": round(len(j) / max(len(dates), 1)),
        # near-constant scores (degenerate refits) show up as massive tie fractions
        "tie_fraction": round(
            float(
                j.group_by("trade_date")
                .agg(t=1 - pl.col("score").n_unique() / pl.col("score").count())["t"]
                .mean()
            ),
            4,
        ),
        "horizons": {},
    }

    tiers = _regime_tiers()
    for h in HORIZONS:
        ic = _daily_ic(j, h)
        ics = ic["ic"].to_numpy()
        deciles = (
            j.drop_nulls(f"exc_{h}")
            .group_by("decile")
            .agg(v=pl.col(f"exc_{h}").mean() * 100)
            .sort("decile")["v"]
            .to_list()
        )
        top_sep = deciles[9] - float(np.mean(deciles[4:9])) if len(deciles) == 10 else float("nan")
        entry = {
            "rank_ic": round(float(np.mean(ics)), 4),
            "icir": round(float(np.mean(ics) / (np.std(ics) + 1e-12)), 3),
            "ic_nw_t": round(nw_tstat(ics, h), 2),
            "ic_by_year": _by_year(ic, "ic"),
            "deciles_pp": [round(d, 3) for d in deciles],
            "top_sep_pp": round(top_sep, 4),
            "capture": {},
        }
        if tiers is not None:
            entry["ic_by_regime"] = _by_regime(ic, "ic", tiers)
        for k in TOP_KS:
            cap = _daily_capture(j, h, k)
            entry["capture"][str(k)] = {
                "mean_pp": round(float(cap["cap"].mean()), 4),
                "nw_t": round(nw_tstat(cap["cap"].to_numpy(), h), 2),
                "by_year": _by_year(cap, "cap"),
            }
            if tiers is not None:
                entry["capture"][str(k)]["by_regime"] = _by_regime(cap, "cap", tiers)
        report["horizons"][str(h)] = entry

    report["churn"] = {f"top{k}_jaccard": round(_churn(j, k), 3) for k in (10, 50)}

    if baseline_file and Path(baseline_file).resolve() != Path(scores_file).resolve():
        bl = pl.read_parquet(baseline_file).select("trade_date", "ts_code", "score")
        jb = _join_labels(bl, start, end)
        report["baseline"] = str(baseline_file)
        report["paired_vs_baseline"] = {}
        for h in HORIZONS:
            report["paired_vs_baseline"][str(h)] = {
                "capture10_diff_pp": _paired_diff(
                    _daily_capture(j, h, 10), _daily_capture(jb, h, 10), "cap", h
                ),
                "ic_diff": _paired_diff(_daily_ic(j, h), _daily_ic(jb, h), "ic", h),
            }
    return report


def _fmt_report(r: dict) -> str:
    lines = [
        f"== {Path(r['scores']).name}  {r['start']} → {r['end']}  "
        f"({r['n_dates']} dates, ~{r['avg_names_per_date']} names/date, "
        f"ties {r['tie_fraction']:.1%})"
    ]
    for h, e in r["horizons"].items():
        cap = e["capture"]
        lines.append(
            f"  {h:>2}d  IC {e['rank_ic']:+.4f} (ICIR {e['icir']:.2f}, t {e['ic_nw_t']:.1f})"
            f"  top_sep {e['top_sep_pp']:+.3f}pp"
            + "".join(
                f"  cap@{k} {cap[k]['mean_pp']:+.3f}pp(t {cap[k]['nw_t']:.1f})" for k in cap
            )
        )
        lines.append(f"       deciles(pp): {' '.join(f'{d:+.2f}' for d in e['deciles_pp'])}")
    c = r["churn"]
    lines.append(f"  churn: top10 jaccard {c['top10_jaccard']:.2f}, top50 {c['top50_jaccard']:.2f}")
    for h, p in r.get("paired_vs_baseline", {}).items():
        cd, icd = p["capture10_diff_pp"], p["ic_diff"]
        lines.append(
            f"  paired vs baseline {h:>2}d ({cd['n_common_dates']} dates): "
            f"cap@10 diff {cd['mean_diff']:+.4f}pp (NW t {cd['nw_t']:+.2f}) | "
            f"IC diff {icd['mean_diff']:+.5f} (NW t {icd['nw_t']:+.2f})"
        )
    yr = r["horizons"].get("10", {}).get("capture", {}).get("10", {}).get("by_year", {})
    if yr:
        lines.append(
            "  cap@10 10d by year: " + " | ".join(f"{y} {v:+.2f}" for y, v in yr.items())
        )
    reg = r["horizons"].get("10", {}).get("capture", {}).get("10", {}).get("by_regime", {})
    if reg:
        lines.append(
            "  cap@10 10d by regime tier: "
            + " | ".join(f"{t} {v:+.2f}" for t, v in reg.items())
        )
    return "\n".join(lines)


def evaluate_cli(
    scores_file: Path,
    baseline: Path | None = None,
    start: dt.date | None = None,
    end: dt.date | None = None,
    with_backtest: bool = False,
) -> dict:
    from stock5.models.train import scores_path

    if baseline is None and Path(scores_file).resolve() != scores_path().resolve():
        baseline = scores_path() if scores_path().exists() else None
    report = evaluate_scores(scores_file, baseline_file=baseline, start=start, end=end)

    if with_backtest:
        from stock5.backtest.engine import BacktestConfig, run_backtest
        from stock5.backtest.metrics import compute_metrics
        from stock5.data import calendar
        from stock5.strategies.core_rotation import CoreRotation

        base = get_base_config()
        cfg = BacktestConfig(
            start=start or dt.date.fromisoformat(base.primary_start),
            end=end or calendar.latest_trading_day(),
        )
        out = run_backtest(cfg, CoreRotation(scores=pl.read_parquet(scores_file)))
        m = compute_metrics(out.nav, out.trades, base.benchmarks[0])
        report["backtest_sanity"] = {
            k: round(float(m[k]), 4)
            for k in ("ann_return", "excess_ann_return", "sharpe", "max_drawdown",
                      "annual_turnover")
            if k in m
        }
        report["backtest_sanity"]["note"] = "single-path, ±3pp/yr noise — NOT a decision metric"

    out_dir = get_base_config().paths.runs.parent / "experiments" / Path(scores_file).stem
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(_fmt_report(report))
    if "backtest_sanity" in report:
        print(f"  backtest (sanity only): {report['backtest_sanity']}")
    logger.info(f"eval report -> {out_dir / 'eval.json'}")
    return report


def blend_score_files(
    inputs: list[Path], weights: list[float] | None, out: Path
) -> pl.DataFrame:
    """Per-date z-score each input score set, weighted mean over common
    (trade_date, ts_code) rows -> new score parquet."""
    if weights is None:
        weights = [1.0 / len(inputs)] * len(inputs)
    if len(weights) != len(inputs):
        raise ValueError("weights must match inputs")
    merged: pl.DataFrame | None = None
    for i, p in enumerate(inputs):
        z = (
            pl.read_parquet(p)
            .select("trade_date", "ts_code", "score")
            .with_columns(
                (
                    (pl.col("score") - pl.col("score").mean().over("trade_date"))
                    / (pl.col("score").std(ddof=0).over("trade_date") + 1e-12)
                ).alias(f"z{i}")
            )
            .drop("score")
        )
        merged = z if merged is None else merged.join(z, on=["trade_date", "ts_code"], how="inner")
    blended = merged.with_columns(
        score=pl.sum_horizontal(
            [pl.col(f"z{i}") * w for i, w in enumerate(weights)]
        ).cast(pl.Float32),
        model_id=pl.lit("blend:" + ",".join(f"{p.stem}*{w:g}" for p, w in zip(inputs, weights))),
    ).select("trade_date", "ts_code", "score", "model_id")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    blended.write_parquet(out, compression="zstd")
    logger.info(f"blend: {len(blended):,} rows -> {out}")
    return blended
