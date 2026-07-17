"""IC term-structure summary (decay_metrics) and per-regime IC slicing
(factor-level regime_slices, score-level _by_regime)."""

import datetime as dt

import polars as pl
import pytest

from stock5.factors.evaluate import REGIME_MIN_DATES, decay_metrics, regime_slices
from stock5.models.score_eval import _by_regime


def _m(ic1=None, ic5=None, ic10=None, ic20=None):
    d = {"name": "x"}
    for h, v in ((1, ic1), (5, ic5), (10, ic10), (20, ic20)):
        if v is not None:
            d[f"rankic_{h}"] = v
    return d


class TestDecayMetrics:
    def test_peak_and_half_life_interpolated(self):
        out = decay_metrics(_m(ic1=0.02, ic5=0.05, ic10=0.04, ic20=0.02))
        assert out["peak_h"] == 5
        assert out["peak_ic"] == 0.05
        # half = 0.025, crossed between h=10 (0.04) and h=20 (0.02)
        assert out["half_life_h"] == pytest.approx(17.5)
        assert "reversal_h" not in out

    def test_reversal_detected_after_peak(self):
        out = decay_metrics(_m(ic1=0.05, ic5=0.02, ic10=-0.01, ic20=-0.03))
        assert out["peak_h"] == 1
        assert out["reversal_h"] == 10
        # half = 0.025, crossed between h=1 (0.05) and h=5 (0.02)
        assert out["half_life_h"] == pytest.approx(1 + (0.025 / 0.03) * 4)

    def test_negative_ic_factor_uses_abs(self):
        out = decay_metrics(_m(ic1=-0.06, ic5=-0.05, ic10=-0.02, ic20=-0.01))
        assert out["peak_h"] == 1
        assert out["peak_ic"] == -0.06
        assert out["half_life_h"] == pytest.approx(5 + (0.02 / 0.03) * 5)
        assert "reversal_h" not in out

    def test_no_half_life_when_ic_never_halves(self):
        out = decay_metrics(_m(ic1=0.03, ic5=0.04, ic10=0.05, ic20=0.045))
        assert out["peak_h"] == 10
        assert "half_life_h" not in out
        assert "reversal_h" not in out

    def test_too_few_horizons_returns_empty(self):
        assert decay_metrics(_m(ic10=0.05)) == {}
        assert decay_metrics(_m()) == {}


def _daily(dates, vals, col="ic"):
    return pl.DataFrame({"trade_date": dates, col: vals})


def _tiers(dates, tiers):
    return pl.DataFrame({"trade_date": dates, "tier": tiers})


class TestRegimeSlices:
    def test_mean_ic_per_tier(self):
        n = REGIME_MIN_DATES
        dates = [dt.date(2024, 1, 1) + dt.timedelta(days=i) for i in range(2 * n)]
        ics = _daily(dates, [0.10] * n + [-0.02] * n)
        regime = _tiers(dates, [0.5] * n + [1.0] * n)
        out = regime_slices(ics, regime, 10)
        assert out["rankic_10_tier50"] == pytest.approx(0.10)
        assert out["rankic_10_tier100"] == pytest.approx(-0.02)

    def test_thin_tiers_dropped(self):
        n = REGIME_MIN_DATES
        dates = [dt.date(2024, 1, 1) + dt.timedelta(days=i) for i in range(n + 5)]
        ics = _daily(dates, [0.05] * (n + 5))
        regime = _tiers(dates, [1.0] * n + [0.5] * 5)  # only 5 dates in tier 0.5
        out = regime_slices(ics, regime, 10)
        assert "rankic_10_tier100" in out
        assert "rankic_10_tier50" not in out

    def test_score_eval_by_regime_mirrors(self):
        n = REGIME_MIN_DATES
        dates = [dt.date(2024, 1, 1) + dt.timedelta(days=i) for i in range(2 * n)]
        cap = _daily(dates, [1.0] * n + [3.0] * n, col="cap")
        tiers = _tiers(dates, [0.7] * n + [1.0] * n)
        out = _by_regime(cap, "cap", tiers)
        assert out == {"0.7": 1.0, "1.0": 3.0}
