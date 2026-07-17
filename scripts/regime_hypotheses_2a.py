"""Phase-2a (factor-innovation roadmap): direct tests of the article's four
regime hypotheses on daily RankIC series sliced by market states. No training.

H1 quality x low-liquidity   — quality factor IC should be higher when market
                               liquidity is LOW (mispricing persists, flight to quality)
H2 reversal x trendless      — reversal IC should be higher in TRENDLESS markets
H3 momentum x breadth        — momentum IC should depend on breadth (broad
                               participation sustains trends; narrow markets revert)
H4 small-cap x liquidity     — the size premium (ln_circ_mv_neg) should vary with
                               market liquidity (illiquidity compensation)

States built from existing data only (250d rolling percentile, terciles):
  liquidity — 20d mean of the cross-sectional median turnover_rate_f
  trend     — |60d return of 000300.SH| (low tercile = trendless)
  breadth   — regime model's breadth component (share of stocks above MA20)

Usage: $PY/python scripts/regime_hypotheses_2a.py
Output: printed tables + artifacts/experiments/regime_hypotheses_2a/results.json
"""

from __future__ import annotations

import json

import numpy as np
import polars as pl

from stock5.config import get_base_config
from stock5.data.sync import scan_table
from stock5.factors.compute import load_factor
from stock5.factors.evaluate import _rank_ic_by_date
from stock5.factors.labels import load_labels
from stock5.models.score_eval import nw_tstat
from stock5.regime import load_regime

HORIZONS = (10, 20)
MIN_DATES = 60  # per bucket, else the slice is reported as n/a

HYPOTHESES = {
    "H1_quality_x_low_liquidity": {
        "state": "liquidity",
        "factors": ["roe_dt_q", "roe_stability", "gpa_proxy", "gross_margin_q",
                    "accruals_neg", "ocf_to_opincome_q", "roic_q"],
        "expect": "IC higher in LOW liquidity",
        "diff": ("low", "high"),
    },
    "H2_reversal_x_trendless": {
        "state": "trend",
        "factors": ["rev_5", "rev_20", "max_ret_20", "overnight_rev_10",
                    "intraday_rev_10", "turn_cut_rev_20"],
        "expect": "IC higher in TRENDLESS (low |trend|) markets",
        "diff": ("low", "high"),
    },
    "H3_momentum_x_breadth": {
        "state": "breadth",
        "factors": ["mom_20", "mom_60", "exp_mom_60", "mom_120_20",
                    "sharpe_mom_60", "high52w_dist"],
        "expect": "IC differs by breadth (direction is the question)",
        "diff": ("high", "low"),
    },
    "H4_smallcap_x_liquidity": {
        "state": "liquidity",
        "factors": ["ln_circ_mv_neg"],
        "expect": "size premium varies with market liquidity",
        "diff": ("low", "high"),
    },
}


def _rolling_pct(x: np.ndarray, window: int = 250) -> np.ndarray:
    """Trailing-window percentile of each value (same approach as regime.py)."""
    out = np.full(len(x), np.nan)
    for i in range(len(x)):
        lo = max(0, i - window)
        w = x[lo:i + 1]
        w = w[~np.isnan(w)]
        if w.size >= 60:
            out[i] = (w < x[i]).mean()
    return out


def _tercile(pct: np.ndarray) -> list[str | None]:
    return [
        None if np.isnan(v) else ("low" if v < 1 / 3 else "high" if v > 2 / 3 else "mid")
        for v in pct
    ]


def build_states() -> pl.DataFrame:
    """-> (trade_date, liquidity, trend, breadth) tercile labels per day."""
    # market liquidity: cross-sectional median free-float turnover, 20d smoothed
    liq = (
        scan_table("daily_basic")
        .select("trade_date", "turnover_rate_f")
        .group_by("trade_date")
        .agg(med_turn=pl.col("turnover_rate_f").median())
        .sort("trade_date")
        .collect()
        .with_columns(liq20=pl.col("med_turn").rolling_mean(20))
    )
    liq = liq.with_columns(
        liquidity=pl.Series(_tercile(_rolling_pct(liq["liq20"].to_numpy())))
    ).select("trade_date", "liquidity")

    # trendness: |60d return| of CSI300 — low tercile = trendless / oscillating
    idx = (
        scan_table("index_daily")
        .filter(pl.col("ts_code") == "000300.SH")
        .select("trade_date", "close")
        .sort("trade_date")
        .collect()
        .with_columns(t60=(pl.col("close") / pl.col("close").shift(60) - 1).abs())
    )
    idx = idx.with_columns(
        trend=pl.Series(_tercile(_rolling_pct(idx["t60"].to_numpy())))
    ).select("trade_date", "trend")

    # breadth: regime component (share of stocks above MA20)
    reg = load_regime().select("trade_date", "breadth").sort("trade_date")
    reg = reg.with_columns(
        breadth=pl.Series(_tercile(_rolling_pct(reg["breadth"].to_numpy())))
    ).select("trade_date", "breadth")

    return liq.join(idx, on="trade_date", how="inner").join(reg, on="trade_date", how="inner")


def _bucket_stats(ics: pl.DataFrame, states: pl.DataFrame, state_col: str, h: int) -> dict:
    j = ics.join(states.select("trade_date", state_col), on="trade_date", how="inner")
    out = {}
    for bucket in ("low", "mid", "high"):
        arr = j.filter(pl.col(state_col) == bucket)["ic"].to_numpy()
        if arr.size >= MIN_DATES:
            m = float(np.nanmean(arr))
            t = nw_tstat(arr, h)
            out[bucket] = {"ic": m, "t": t, "n": int(arr.size),
                           "se": abs(m / t) if t == t and t != 0 else float("nan")}
    return out


def main() -> None:
    labels = load_labels()
    states = build_states()
    results: dict = {}

    for hname, spec in HYPOTHESES.items():
        rows = []
        for fname in spec["factors"]:
            try:
                fac = load_factor(fname, std=True)
            except FileNotFoundError:
                print(f"  {fname}: not computed, skipped")
                continue
            joined = fac.join(labels, on=["trade_date", "ts_code"], how="inner")
            for h in HORIZONS:
                ics = _rank_ic_by_date(joined, h)
                buckets = _bucket_stats(ics, states, spec["state"], h)
                a, b = spec["diff"]
                entry = {"factor": fname, "horizon": h, "buckets": buckets}
                if a in buckets and b in buckets:
                    d = buckets[a]["ic"] - buckets[b]["ic"]
                    se = float(np.hypot(buckets[a]["se"], buckets[b]["se"]))
                    entry["diff"] = {"pair": f"{a}-{b}", "value": d,
                                     "t": d / se if se > 0 else float("nan")}
                rows.append(entry)
        results[hname] = {"expect": spec["expect"], "state": spec["state"], "rows": rows}

        print(f"\n=== {hname} — {spec['expect']} (state: {spec['state']}) ===")
        for r in rows:
            b = r["buckets"]
            cells = "  ".join(
                f"{k}:{b[k]['ic']:+.4f}(t{b[k]['t']:+.1f},n{b[k]['n']})"
                for k in ("low", "mid", "high") if k in b
            )
            dtxt = ""
            if "diff" in r:
                dtxt = f"  diff[{r['diff']['pair']}] {r['diff']['value']:+.4f} (t {r['diff']['t']:+.2f})"
            print(f"  {r['factor']:<18} {r['horizon']:>2}d  {cells}{dtxt}")

    out_dir = get_base_config().paths.runs.parent / "experiments" / "regime_hypotheses_2a"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nresults -> {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
