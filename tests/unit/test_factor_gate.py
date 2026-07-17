"""Acceptance gate logic (factors/evaluate.py apply_gate): multi-horizon entry,
grandfathering, trailing-IC retirement hysteresis, redundancy ordering."""

import datetime as dt

import numpy as np
import polars as pl

from stock5.factors.evaluate import apply_gate

ASOF = dt.date(2026, 7, 1)

CFG = {
    "min_coverage": 0.50,
    "max_corr_vs_zoo": 0.70,
    "horizons": {
        10: {"min_abs_rankic": 0.02, "min_icir": 0.30},
        20: {"min_abs_rankic": 0.03, "min_icir": 0.45},
    },
    "retire": {
        "trailing_days": 365,
        "ic_frac": 0.50,
        "consec_evals": 2,
        "min_days_between_evals": 20,
    },
}


def m(name, ic10=0.0, icir10=0.0, ic20=0.0, icir20=0.0, cov=1.0,
      ic10_12m=None, ic20_12m=None):
    d = {"name": name, "rankic_10": ic10, "icir_10": icir10,
         "rankic_20": ic20, "icir_20": icir20, "coverage": cov}
    if ic10_12m is not None:
        d["rankic_10_12m"] = ic10_12m
    if ic20_12m is not None:
        d["rankic_20_12m"] = ic20_12m
    return d


def make_corr_provider(groups=()):
    """Stub zoo_correlation: names within a group are ~perfectly correlated,
    everything else independent. 600 rows so the >500 row guard passes."""
    def provider(names):
        rng = np.random.default_rng(0)
        base = {}
        cols = {}
        for name in names:
            g = next((i for i, grp in enumerate(groups) if name in grp), None)
            if g is None:
                cols[name] = rng.normal(size=600)
            else:
                if g not in base:
                    base[g] = rng.normal(size=600)
                cols[name] = base[g] + rng.normal(scale=1e-6, size=600)
        return pl.DataFrame(cols)
    return provider


def gate(metrics, prev=None, asof=ASOF, groups=()):
    return apply_gate(metrics, prev or {}, CFG, asof, make_corr_provider(groups))


def row(df, name):
    return df.filter(pl.col("name") == name).to_dicts()[0]


class TestEntry:
    def test_accept_at_10d_only(self):
        df = gate([m("a", ic10=0.025, icir10=0.35)])
        r = row(df, "a")
        assert r["status"] == "accepted" and r["accepted_horizon"] == "10"

    def test_20d_bar_is_higher_than_10d(self):
        # would pass the 10d thresholds, but at 20d the bar is 0.03 / 0.45
        df = gate([m("weak", ic20=0.025, icir20=0.35),
                   m("strong", ic20=0.035, icir20=0.50)])
        assert row(df, "weak")["status"] == "candidate"
        r = row(df, "strong")
        assert r["status"] == "accepted" and r["accepted_horizon"] == "20"

    def test_both_horizons_recorded(self):
        df = gate([m("a", ic10=0.03, icir10=0.5, ic20=0.05, icir20=0.6)])
        assert row(df, "a")["accepted_horizon"] == "10,20"

    def test_coverage_blocks_all_horizons(self):
        df = gate([m("a", ic10=0.05, icir10=0.8, ic20=0.06, icir20=0.9, cov=0.3)])
        r = row(df, "a")
        assert r["status"] == "candidate" and r["accepted_horizon"] is None

    def test_negative_ic_accepted_by_abs(self):
        df = gate([m("a", ic10=-0.04, icir10=-0.5)])
        assert row(df, "a")["status"] == "accepted"


class TestRedundancy:
    def test_threshold_normalized_order(self):
        # b is weaker in raw |rankic_10| terms but stronger relative to its
        # horizon's bar (0.09/0.03 = 3.0 vs 0.04/0.02 = 2.0) -> b wins the pair
        df = gate(
            [m("a", ic10=0.04, icir10=0.5), m("b", ic20=0.09, icir20=0.6)],
            groups=[("a", "b")],
        )
        assert row(df, "b")["status"] == "accepted"
        assert row(df, "a")["status"] == "redundant"

    def test_uncorrelated_both_accepted(self):
        df = gate([m("a", ic10=0.04, icir10=0.5), m("b", ic10=0.03, icir10=0.4)])
        assert row(df, "a")["status"] == "accepted"
        assert row(df, "b")["status"] == "accepted"

    def test_retired_excluded_from_competition(self):
        # retired twin of a passing factor must not shadow it
        prev = {"dead": {"status": "retired", "accepted_horizon": "10",
                         "consec_fail": 2, "last_fail_date": ASOF}}
        df = gate(
            [m("dead", ic10=0.06, icir10=0.9), m("a", ic10=0.04, icir10=0.5)],
            prev=prev, groups=[("dead", "a")],
        )
        assert row(df, "dead")["status"] == "retired"
        assert row(df, "a")["status"] == "accepted"


class TestGrandfatherAndRetirement:
    def test_grandfathered_zoo_member_stays(self):
        # full-sample metrics now below the entry bar, but trailing IC healthy
        prev = {"a": {"status": "accepted", "accepted_horizon": "10",
                      "consec_fail": 0, "last_fail_date": None}}
        df = gate([m("a", ic10=0.015, icir10=0.2, ic10_12m=0.015)], prev=prev)
        r = row(df, "a")
        assert r["status"] == "accepted"
        assert r["consec_fail"] == 0 and not r["decayed"]

    def test_first_trailing_fail_marks_decay_not_retire(self):
        prev = {"a": {"status": "accepted", "accepted_horizon": "10",
                      "consec_fail": 0, "last_fail_date": None}}
        df = gate([m("a", ic10=0.03, icir10=0.5, ic10_12m=0.005)], prev=prev)
        r = row(df, "a")
        assert r["status"] == "accepted"
        assert r["decayed"] and r["consec_fail"] == 1 and r["last_fail_date"] == ASOF

    def test_second_spaced_fail_retires(self):
        prev = {"a": {"status": "accepted", "accepted_horizon": "10",
                      "consec_fail": 1, "last_fail_date": ASOF}}
        df = gate([m("a", ic10=0.03, icir10=0.5, ic10_12m=0.005)],
                  prev=prev, asof=ASOF + dt.timedelta(days=30))
        r = row(df, "a")
        assert r["status"] == "retired" and r["consec_fail"] == 2

    def test_rerun_within_gap_does_not_double_count(self):
        prev = {"a": {"status": "accepted", "accepted_horizon": "10",
                      "consec_fail": 1, "last_fail_date": ASOF}}
        df = gate([m("a", ic10=0.03, icir10=0.5, ic10_12m=0.005)],
                  prev=prev, asof=ASOF + dt.timedelta(days=5))
        r = row(df, "a")
        assert r["status"] == "accepted" and r["consec_fail"] == 1

    def test_trailing_recovery_resets_counter(self):
        prev = {"a": {"status": "accepted", "accepted_horizon": "10",
                      "consec_fail": 1, "last_fail_date": ASOF}}
        df = gate([m("a", ic10=0.03, icir10=0.5, ic10_12m=0.02)],
                  prev=prev, asof=ASOF + dt.timedelta(days=30))
        r = row(df, "a")
        assert r["consec_fail"] == 0 and r["last_fail_date"] is None
        assert not r["decayed"]

    def test_missing_trailing_metric_counts_as_fail(self):
        prev = {"a": {"status": "accepted", "accepted_horizon": "10",
                      "consec_fail": 0, "last_fail_date": None}}
        df = gate([m("a", ic10=0.03, icir10=0.5)], prev=prev)
        assert row(df, "a")["consec_fail"] == 1

    def test_multi_horizon_member_survives_on_either(self):
        # accepted at both horizons; 10d trailing died but 20d trailing is fine
        prev = {"a": {"status": "accepted", "accepted_horizon": "10,20",
                      "consec_fail": 0, "last_fail_date": None}}
        df = gate([m("a", ic10=0.03, icir10=0.5, ic20=0.05, icir20=0.6,
                     ic10_12m=0.001, ic20_12m=0.02)], prev=prev)
        r = row(df, "a")
        assert not r["decayed"] and r["consec_fail"] == 0

    def test_retired_is_sticky(self):
        prev = {"a": {"status": "retired", "accepted_horizon": "10",
                      "consec_fail": 2, "last_fail_date": ASOF}}
        df = gate([m("a", ic10=0.08, icir10=1.0, ic10_12m=0.08)], prev=prev)
        assert row(df, "a")["status"] == "retired"

    def test_redundant_member_can_retire_too(self):
        prev = {"a": {"status": "redundant", "accepted_horizon": "10",
                      "consec_fail": 1, "last_fail_date": ASOF}}
        df = gate([m("a", ic10=0.03, icir10=0.5, ic10_12m=0.001)],
                  prev=prev, asof=ASOF + dt.timedelta(days=30))
        assert row(df, "a")["status"] == "retired"
