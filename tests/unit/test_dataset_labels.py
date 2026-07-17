"""Label-variant math and walk-forward purge invariants (synthetic data —
load_labels/load_factor are monkeypatched, no lake required)."""

import datetime as dt

import polars as pl
import pytest

from stock5.models import dataset

D1, D2 = dt.date(2024, 1, 2), dt.date(2024, 1, 3)
CODES = [f"{i:06d}.SZ" for i in range(10)]


def _labels_frame(horizon: int = 10) -> pl.DataFrame:
    """Two dates x 10 names; exc rises with code index on D1; D2 is all-NaN
    (unrealized forward window)."""
    rows = []
    for code_i, code in enumerate(CODES):
        rows.append({"trade_date": D1, "ts_code": code, f"exc_{horizon}": float(code_i) / 100})
        rows.append({"trade_date": D2, "ts_code": code, f"exc_{horizon}": float("nan")})
    return pl.DataFrame(rows)


def _factor_frame(name: str = "f1") -> pl.DataFrame:
    rows = [
        {"trade_date": d, "ts_code": c, "value": float(i)}
        for d in (D1, D2)
        for i, c in enumerate(CODES)
    ]
    return pl.DataFrame(rows)


@pytest.fixture()
def patched(monkeypatch):
    def fake_load_factor(name, std=True):
        if name == "vol_20" and not std:
            # raw vol_20 is stored NEGATED (low-vol premium). Codes 0-4 calm
            # (vol .01), 5-8 wild (vol .10), code 9 missing (NaN).
            rows = []
            for d in (D1, D2):
                for i, c in enumerate(CODES):
                    v = float("nan") if i == 9 else (-0.01 if i < 5 else -0.10)
                    rows.append({"trade_date": d, "ts_code": c, "value": v})
            return pl.DataFrame(rows)
        return _factor_frame(name)

    monkeypatch.setattr(dataset, "load_labels", lambda: _labels_frame())
    monkeypatch.setattr(dataset, "load_factor", fake_load_factor)


class TestRankLabel:
    def test_nan_exc_gives_null_y_never_nan(self, patched):
        df = dataset.build_dataset(["f1"])
        d2 = df.filter(pl.col("trade_date") == D2)
        assert d2["y"].is_null().all(), "unrealized labels must be null"
        assert not d2["y"].is_nan().any(), "NaN must never leak into y (polars rank trap)"
        assert len(d2) == len(CODES), "unlabeled rows must be kept for scoring"

    def test_rank_label_range_and_order(self, patched):
        d1 = dataset.build_dataset(["f1"]).filter(pl.col("trade_date") == D1).sort("ts_code")
        y = d1["y"].to_list()
        assert y[0] == pytest.approx(-1.0) and y[-1] == pytest.approx(1.0)
        assert y == sorted(y), "y must be monotone in exc"


class TestVolScaledLabel:
    def test_high_vol_demoted_null_vol_null_y(self, patched):
        spec = {"kind": "rank_vol_scaled", "vol_floor_q": 0.0}
        d1 = (
            dataset.build_dataset(["f1"], label_spec=spec)
            .filter(pl.col("trade_date") == D1)
            .sort("ts_code")
        )
        y = d1["y"].to_list()
        assert y[9] is None, "null vol must give null y"
        # exc/vol: calm codes 0-4 -> exc*100, wild codes 5-8 -> exc*10:
        # code 4 (.04/.01=4.0) must outrank code 8 (.08/.10=0.8)
        assert y[4] > y[8]
        # ranking is still monotone within each vol group
        assert y[0] < y[1] < y[2] < y[3] < y[4]
        assert y[5] < y[6] < y[7] < y[8]

    def test_vol_floor_applies(self, patched):
        # floor at the per-date 90% quantile -> everyone shares (nearly) one vol,
        # ordering collapses back to plain exc ordering
        spec = {"kind": "rank_vol_scaled", "vol_floor_q": 0.9}
        d1 = (
            dataset.build_dataset(["f1"], label_spec=spec)
            .filter(pl.col("trade_date") == D1, pl.col("ts_code") != CODES[9])
            .sort("ts_code")
        )
        y = d1["y"].to_list()
        assert y == sorted(y)


class TestClippedLabel:
    def test_top_tail_collapses_into_ties(self, patched):
        spec = {"kind": "rank_clipped", "clip_q": 0.75}
        d1 = (
            dataset.build_dataset(["f1"], label_spec=spec)
            .filter(pl.col("trade_date") == D1)
            .sort("ts_code")
        )
        y = d1["y"].to_list()
        # exc values above the 75% quantile clip to the same bound -> tied ranks
        assert y[8] == pytest.approx(y[9]), "clipped tail must tie"
        assert y[0] == pytest.approx(y[1]), "lower tail clips symmetrically"
        assert y[4] < y[8], "middle stays ordered below the clipped top"


class TestHorizonAndPurge:
    def test_horizon_override_reads_other_column(self, patched, monkeypatch):
        monkeypatch.setattr(dataset, "load_labels", lambda: _labels_frame(horizon=20))
        df = dataset.build_dataset(["f1"], horizon=20)
        assert "y" in df.columns and len(df) == 20

    def test_purge_covers_label_horizon(self):
        # ~15 months of weekdays
        dates, d = [], dt.date(2023, 1, 2)
        while len(dates) < 320:
            if d.weekday() < 5:
                dates.append(d)
            d += dt.timedelta(days=1)
        cfg = {
            "first_refit": "2023-06-01", "train_start": "2023-01-02",
            "rolling_months": 36, "val_months": 3, "embargo_days": 5,
            "purge_days": 11,  # stale value: horizon 20 must still force >= 21
            "label": {"horizon": 20, "kind": "rank"},
        }
        splits = dataset.walk_forward_splits(dates, cfg=cfg)
        assert splits, "expected at least one refit"
        for s in splits:
            gap = [x for x in dates if s.train_end < x < s.refit_date]
            assert len(gap) >= 21, (
                f"refit {s.refit_date}: only {len(gap)} trading days purged "
                f"after train_end {s.train_end} — label horizon 20 would leak"
            )

    def test_default_purge_unchanged(self):
        dates, d = [], dt.date(2023, 1, 2)
        while len(dates) < 320:
            if d.weekday() < 5:
                dates.append(d)
            d += dt.timedelta(days=1)
        cfg = {
            "first_refit": "2023-06-01", "train_start": "2023-01-02",
            "rolling_months": 36, "val_months": 3, "purge_days": 11,
        }
        for s in dataset.walk_forward_splits(dates, cfg=cfg):
            gap = [x for x in dates if s.train_end < x < s.refit_date]
            assert len(gap) == 11, "default config must keep the v1 purge exactly"


class TestStateFeatures:
    """cfg_state_spec normalization + apply_state_features join/interaction math
    (pure functions — no lake access)."""

    def test_spec_auto_includes_interaction_states(self):
        spec = dataset.cfg_state_spec(
            {"state_interactions": [["f1", "st_liq"]], "state_features": ["st_regime"]}
        )
        assert spec["features"] == ["st_regime", "st_liq"]
        assert spec["interactions"] == [("f1", "st_liq")]

    def test_spec_rejects_unknown_state(self):
        with pytest.raises(ValueError, match="unknown state features"):
            dataset.cfg_state_spec({"state_features": ["st_bogus"]})

    def test_empty_spec_is_noop(self):
        df = pl.DataFrame({"trade_date": [D1], "ts_code": ["x"], "f1": [1.0]})
        out, added = dataset.apply_state_features(df, pl.DataFrame(), {"features": []})
        assert added == [] and out.equals(df)

    def test_join_and_centered_interaction(self):
        df = pl.DataFrame(
            {"trade_date": [D1, D1, D2, D2], "ts_code": ["a", "b", "a", "b"],
             "f1": [2.0, -2.0, 2.0, -2.0]}
        )
        states = pl.DataFrame({"trade_date": [D1, D2], "st_liq": [1.0, 0.0]})
        spec = {"features": ["st_liq"], "interactions": [("f1", "st_liq")]}
        out, added = dataset.apply_state_features(df, states, spec)
        assert added == ["st_liq", "f1_x_st_liq"]
        got = {(r["trade_date"], r["ts_code"]): r["f1_x_st_liq"] for r in out.to_dicts()}
        # centered: high state (1.0) -> +0.5 * factor; low state (0.0) -> -0.5 * factor
        assert got[(D1, "a")] == pytest.approx(1.0)
        assert got[(D1, "b")] == pytest.approx(-1.0)
        assert got[(D2, "a")] == pytest.approx(-1.0)
        assert got[(D2, "b")] == pytest.approx(1.0)

    def test_interaction_requires_base_factor(self):
        df = pl.DataFrame({"trade_date": [D1], "ts_code": ["a"], "f1": [1.0]})
        states = pl.DataFrame({"trade_date": [D1], "st_liq": [0.5]})
        with pytest.raises(ValueError, match="not in the feature frame"):
            dataset.apply_state_features(
                df, states, {"features": ["st_liq"], "interactions": [("f9", "st_liq")]}
            )


class TestFillprobLabel:
    def test_oneword_entries_rank_at_zero_excess(self, patched, monkeypatch):
        # mixed-sign cross-section: exc = (i - 4.5)/100. Code 9 (top exc) is a
        # one-word board on the NEXT day -> its excess is zeroed, so it must
        # rank between the negative and positive names and code 8 takes the top
        rows = []
        for i, c in enumerate(CODES):
            rows.append({"trade_date": D1, "ts_code": c, "exc_10": (i - 4.5) / 100})
            rows.append({"trade_date": D2, "ts_code": c, "exc_10": float("nan")})
        monkeypatch.setattr(dataset, "load_labels", lambda: pl.DataFrame(rows))
        flags = pl.DataFrame(
            {"trade_date": [D1], "ts_code": [CODES[9]], "_oneword": [True]}
        )
        monkeypatch.setattr(dataset, "_oneword_entry_flags", lambda dates, seal_cut: flags)
        df = dataset.build_dataset(["f1"], label_spec={"kind": "rank_fillprob"})
        d1 = df.filter(pl.col("trade_date") == D1)
        y = {r["ts_code"]: r["y"] for r in d1.to_dicts()}
        assert y[CODES[8]] == max(y.values()), "top rank must move to the buyable name"
        assert y[CODES[4]] < y[CODES[9]] < y[CODES[5]], (
            "zeroed one-word sample must rank between negative and positive excess"
        )

    def test_no_flags_matches_rank_label(self, patched, monkeypatch):
        monkeypatch.setattr(
            dataset, "_oneword_entry_flags",
            lambda dates, seal_cut: pl.DataFrame(
                schema={"trade_date": pl.Date, "ts_code": pl.String, "_oneword": pl.Boolean}
            ),
        )
        a = dataset.build_dataset(["f1"], label_spec={"kind": "rank_fillprob"})
        b = dataset.build_dataset(["f1"], label_spec={"kind": "rank"})
        assert a["y"].equals(b["y"])
