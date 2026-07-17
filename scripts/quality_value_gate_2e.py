"""Phase-2e (article Experiment 2): liquidity-gated quality-valuation overlay.

BaseAlpha qv = z(quality) - z(valuation), quality = mean(roe_dt_q, gpa_proxy,
roic_q), valuation = mean(ep_ttm, bp) — all std factors, re-z-scored per date.
Gate w_t = st_liq - 0.5 (2a REVERSED the article's direction: quality earns its
IC in HIGH-liquidity states, so the overlay is up-weighted when liquidity is
high and flipped when low).

Produces three score sets and prints their paired evals vs production:
  qv_static  — production z + 0.1 * qv           (ungated control)
  qv_gated   — production z + 0.2 * (w_t * qv)   (the experiment; w in [-.5,.5])
plus the "when it works" documentation: RankIC of qv by liquidity tercile.

Usage: $PY/python scripts/quality_value_gate_2e.py
Output: artifacts/experiments/qv_gate_2e/results.json + score parquets under
data/labels/experiments/
"""

from __future__ import annotations

import json

import numpy as np
import polars as pl

from stock5.config import get_base_config
from stock5.factors.compute import load_factor
from stock5.factors.evaluate import _rank_ic_by_date
from stock5.factors.labels import load_labels
from stock5.models.score_eval import evaluate_scores, nw_tstat
from stock5.models.state_features import market_state_features
from stock5.models.train import scores_path

QUALITY = ["roe_dt_q", "gpa_proxy", "roic_q"]
VALUATION = ["ep_ttm", "bp"]


def _composite(names: list[str]) -> pl.DataFrame:
    """Mean of std factors -> per-date z-score -> (trade_date, ts_code, z)."""
    merged: pl.DataFrame | None = None
    for i, n in enumerate(names):
        f = load_factor(n, std=True).rename({"value": f"v{i}"})
        merged = f if merged is None else merged.join(f, on=["trade_date", "ts_code"], how="full", coalesce=True)
    merged = merged.with_columns(
        raw=pl.mean_horizontal([pl.col(f"v{i}") for i in range(len(names))])
    )
    return merged.with_columns(
        z=(
            (pl.col("raw") - pl.col("raw").mean().over("trade_date"))
            / (pl.col("raw").std(ddof=0).over("trade_date") + 1e-12)
        )
    ).select("trade_date", "ts_code", "z")


def main() -> None:
    q = _composite(QUALITY).rename({"z": "zq"})
    v = _composite(VALUATION).rename({"z": "zv"})
    qv = (
        q.join(v, on=["trade_date", "ts_code"], how="inner")
        .with_columns(qv=pl.col("zq") - pl.col("zv").fill_nan(0.0))
        .drop_nulls("qv")
        .filter(pl.col("qv").is_not_nan())
        .select("trade_date", "ts_code", "qv")
    )
    states = market_state_features().select("trade_date", "st_liq")
    qv = qv.join(states, on="trade_date", how="inner").with_columns(
        w=(pl.col("st_liq") - 0.5)
    )

    # ---- "when it works": RankIC of qv by liquidity tercile ----
    labels = load_labels()
    joined = qv.rename({"qv": "value"}).join(labels, on=["trade_date", "ts_code"], how="inner")
    doc: dict = {"quality": QUALITY, "valuation": VALUATION, "ic_by_liq": {}}
    for h in (10, 20):
        ics = _rank_ic_by_date(joined, h)
        ics = ics.join(states, on="trade_date", how="inner").with_columns(
            bucket=pl.when(pl.col("st_liq") < 1 / 3).then(pl.lit("low"))
            .when(pl.col("st_liq") > 2 / 3).then(pl.lit("high"))
            .otherwise(pl.lit("mid"))
        )
        out = {}
        for b in ("low", "mid", "high"):
            arr = ics.filter(pl.col("bucket") == b)["ic"].to_numpy()
            if arr.size >= 60:
                out[b] = {"ic": round(float(np.nanmean(arr)), 4),
                          "t": round(nw_tstat(arr, h), 2), "n": int(arr.size)}
        allarr = ics["ic"].to_numpy()
        out["all"] = {"ic": round(float(np.nanmean(allarr)), 4),
                      "t": round(nw_tstat(allarr, h), 2), "n": int(allarr.size)}
        doc["ic_by_liq"][f"{h}d"] = out
        print(f"qv RankIC {h}d: " + "  ".join(f"{k}:{s['ic']:+.4f}(t{s['t']:+.1f})" for k, s in out.items()))

    # ---- overlay blends vs production ----
    prod = pl.read_parquet(scores_path()).select("trade_date", "ts_code", "score")
    prod_z = prod.with_columns(
        z=(
            (pl.col("score") - pl.col("score").mean().over("trade_date"))
            / (pl.col("score").std(ddof=0).over("trade_date") + 1e-12)
        )
    ).drop("score")
    exp_dir = get_base_config().paths.labels / "experiments"
    exp_dir.mkdir(parents=True, exist_ok=True)
    variants = {
        "qv_static": (pl.col("qv"), 0.1),
        "qv_gated": (pl.col("w") * pl.col("qv"), 0.2),
    }
    doc["paired"] = {}
    for name, (expr, lam) in variants.items():
        overlay = qv.with_columns(ov=expr).select("trade_date", "ts_code", "ov")
        blended = (
            prod_z.join(overlay, on=["trade_date", "ts_code"], how="left")
            .with_columns(score=pl.col("z") + lam * pl.col("ov").fill_null(0.0))
            .select("trade_date", "ts_code", "score")
        )
        p = exp_dir / f"{name}.parquet"
        blended.write_parquet(p, compression="zstd")
        rep = evaluate_scores(p, baseline_file=scores_path())
        doc["paired"][name] = {
            "lambda": lam,
            **{h: rep["paired_vs_baseline"][h]["capture10_diff_pp"] for h in ("5", "10", "20")},
        }
        print(f"{name} (λ={lam}): " + "  ".join(
            f"{h}d cap@10 {d['mean_diff']:+.4f}pp (t {d['nw_t']:+.2f})"
            for h, d in doc["paired"][name].items() if h != "lambda"
        ))

    out_dir = get_base_config().paths.runs.parent / "experiments" / "qv_gate_2e"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False))
    print(f"results -> {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
