"""Eval harness on synthetic data with planted structure: known decile curve,
top-k capture, paired diffs, churn, blending."""

import datetime as dt

import numpy as np
import polars as pl
import pytest

from stock5.models import score_eval

N_DATES, N_NAMES = 40, 100
DATES = [dt.date(2024, 1, 1) + dt.timedelta(days=i) for i in range(N_DATES)]
CODES = [f"{i:06d}.SZ" for i in range(N_NAMES)]


def _planted_scores() -> pl.DataFrame:
    """score = name index (constant through time -> churn jaccard 1.0)."""
    return pl.DataFrame(
        [
            {"trade_date": d, "ts_code": c, "score": float(i)}
            for d in DATES
            for i, c in enumerate(CODES)
        ]
    )


def _planted_labels() -> pl.DataFrame:
    """exc_h exactly linear in the score: exc = (i - mean_i) / 1000."""
    center = (N_NAMES - 1) / 2
    rows = []
    for d in DATES:
        for i, c in enumerate(CODES):
            exc = (i - center) / 1000
            rows.append(
                {"trade_date": d, "ts_code": c, "exc_5": exc, "exc_10": exc, "exc_20": exc}
            )
    return pl.DataFrame(rows)


@pytest.fixture()
def patched(monkeypatch):
    monkeypatch.setattr(score_eval, "load_labels", _planted_labels)


def _write(tmp_path, df, name):
    p = tmp_path / f"{name}.parquet"
    df.write_parquet(p)
    return p


class TestEvaluate:
    def test_planted_structure_recovered(self, patched, tmp_path, monkeypatch):
        monkeypatch.setattr(score_eval, "get_base_config", score_eval.get_base_config)
        p = _write(tmp_path, _planted_scores(), "planted")
        r = score_eval.evaluate_scores(p)
        h10 = r["horizons"]["10"]
        assert h10["rank_ic"] == pytest.approx(1.0)
        # top decile = names 90..99 -> mean exc = (94.5 - 49.5)/1000 = 4.5% = 4.5pp
        assert h10["deciles_pp"][9] == pytest.approx(4.5, abs=1e-6)
        assert h10["deciles_pp"][0] == pytest.approx(-4.5, abs=1e-6)
        assert h10["deciles_pp"] == sorted(h10["deciles_pp"])
        # top_sep = 4.5 - mean(D5..D9 = deciles idx 4..8 -> {-0.5,0.5,1.5,2.5,3.5})
        assert h10["top_sep_pp"] == pytest.approx(4.5 - 1.5, abs=1e-6)
        # top-10 capture = mean exc of names 90..99 = 4.5pp
        assert h10["capture"]["10"]["mean_pp"] == pytest.approx(4.5, abs=1e-6)
        assert r["churn"]["top10_jaccard"] == pytest.approx(1.0)
        assert r["tie_fraction"] == pytest.approx(0.0)
        assert r["n_dates"] == N_DATES

    def test_paired_diff_detects_improvement(self, patched, tmp_path):
        good = _write(tmp_path, _planted_scores(), "good")
        # baseline: scores shuffled within each date with a fixed permutation ->
        # random top-10, capture ~0
        rng = np.random.default_rng(0)
        perm = rng.permutation(N_NAMES)
        shuffled = pl.DataFrame(
            [
                {"trade_date": d, "ts_code": c, "score": float(perm[i])}
                for d in DATES
                for i, c in enumerate(CODES)
            ]
        )
        bad = _write(tmp_path, shuffled, "bad")
        r = score_eval.evaluate_scores(good, baseline_file=bad)
        diff = r["paired_vs_baseline"]["10"]["capture10_diff_pp"]
        assert diff["n_common_dates"] == N_DATES
        assert diff["mean_diff"] > 2.0, "planted alpha must beat shuffled baseline"

    def test_paired_diff_zero_vs_self(self, patched, tmp_path):
        a = _write(tmp_path, _planted_scores(), "a")
        b = _write(tmp_path, _planted_scores(), "b")
        r = score_eval.evaluate_scores(a, baseline_file=b)
        assert r["paired_vs_baseline"]["10"]["capture10_diff_pp"]["mean_diff"] == pytest.approx(0.0)

    def test_nan_labels_dropped_not_poisoning(self, patched, tmp_path, monkeypatch):
        labels = _planted_labels().with_columns(
            pl.when(pl.col("trade_date") > DATES[29])
            .then(float("nan"))
            .otherwise(pl.col("exc_10"))
            .alias("exc_10")
        )
        monkeypatch.setattr(score_eval, "load_labels", lambda: labels)
        p = _write(tmp_path, _planted_scores(), "tail_nan")
        r = score_eval.evaluate_scores(p)
        assert r["horizons"]["10"]["rank_ic"] == pytest.approx(1.0), (
            "NaN forward returns must be excluded, not ranked"
        )


class TestBlend:
    def test_blend_with_self_preserves_ranks(self, patched, tmp_path):
        a = _write(tmp_path, _planted_scores(), "x1")
        b = _write(tmp_path, _planted_scores(), "x2")
        out = score_eval.blend_score_files([a, b], None, tmp_path / "blend.parquet")
        one_day = out.filter(pl.col("trade_date") == DATES[0]).sort("ts_code")
        assert one_day["score"].to_list() == sorted(one_day["score"].to_list())
        assert len(out) == N_DATES * N_NAMES

    def test_blend_weights(self, tmp_path):
        d = DATES[0]
        s1 = pl.DataFrame({"trade_date": [d] * 3, "ts_code": CODES[:3], "score": [1.0, 2.0, 3.0]})
        s2 = pl.DataFrame({"trade_date": [d] * 3, "ts_code": CODES[:3], "score": [3.0, 2.0, 1.0]})
        a, b = _write(tmp_path, s1, "s1"), _write(tmp_path, s2, "s2")
        out = score_eval.blend_score_files([a, b], [1.0, 0.0], tmp_path / "w.parquet")
        assert out.sort("ts_code")["score"].to_list() == sorted(
            out.sort("ts_code")["score"].to_list()
        ), "weight 0 input must not affect ordering"

    def test_weight_length_mismatch_raises(self, tmp_path):
        a = _write(tmp_path, _planted_scores(), "m1")
        with pytest.raises(ValueError):
            score_eval.blend_score_files([a], [0.5, 0.5], tmp_path / "no.parquet")
