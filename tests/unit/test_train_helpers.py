"""Training helpers: sample weights, lambdarank relevance/groups, RankIC feval,
config merging, and shared score composition (models/scoring.py)."""

import datetime as dt

import numpy as np
import polars as pl
import pytest
from scipy import stats

from stock5.models import dataset, scoring, train
from stock5.models.score_eval import nw_tstat


class TestWeights:
    def test_none(self):
        assert train._make_weights(np.array([0.5]), {"kind": "none"}) is None
        assert train._make_weights(np.array([0.5]), {}) is None

    def test_top_linear(self):
        y = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
        w = train._make_weights(y, {"kind": "top_linear", "alpha": 2.0})
        # losers get weight 1 (already separated well); winners ramp up
        assert w.tolist() == [1.0, 1.0, 1.0, 2.0, 3.0]

    def test_exp(self):
        y = np.array([-1.0, 0.0, 1.0])
        w = train._make_weights(y, {"kind": "exp", "alpha": 1.5})
        assert w == pytest.approx([1.0, 1.0, np.exp(1.5)])

    def test_unknown_kind_raises(self):
        with pytest.raises(ValueError):
            train._make_weights(np.array([0.0]), {"kind": "quadratic"})


class TestRelevance:
    def test_range_and_monotone(self):
        y = np.linspace(-1, 1, 101)
        rel = train._relevance(y, 5)
        assert rel.min() == 0 and rel.max() == 4
        assert (np.diff(rel) >= 0).all(), "relevance must be monotone in y"

    def test_extremes(self):
        rel = train._relevance(np.array([-1.0, 1.0]), 5)
        assert rel.tolist() == [0, 4]


class TestGroups:
    def test_sizes_contiguous_and_complete(self):
        d1, d2 = dt.date(2024, 1, 2), dt.date(2024, 1, 3)
        frame = pl.DataFrame(
            {"trade_date": [d1] * 3 + [d2] * 5, "x": list(range(8))}
        ).sort("trade_date")
        g = train._group_sizes(frame)
        assert g.tolist() == [3, 5]
        assert g.sum() == len(frame)


class TestRankIC:
    def test_matches_spearman_single_date(self):
        rng = np.random.default_rng(7)
        pred, y = rng.normal(size=300), rng.normal(size=300)
        dates = np.array([dt.date(2024, 1, 2)] * 300)
        rho = stats.spearmanr(pred, y).statistic
        assert train._rank_ic(pred, y, dates) == pytest.approx(rho, abs=1e-10)

    def test_feval_shape(self):
        rng = np.random.default_rng(7)
        y = rng.normal(size=100)
        dates = np.array([dt.date(2024, 1, 2)] * 50 + [dt.date(2024, 1, 3)] * 50)
        feval = train._make_rank_ic_feval(dates)

        class StubData:
            def get_label(self):
                return y

        name, value, higher_better = feval(y.copy(), StubData())
        assert name == "rank_ic" and higher_better is True
        assert value == pytest.approx(1.0), "perfect prediction -> IC 1"


class TestMergeCfg:
    def test_nested_merge_and_toplevel_replace(self):
        cfg = train._merge_cfg({"lgbm": {"objective": "lambdarank"}, "seeds": [1, 2]})
        assert cfg["lgbm"]["objective"] == "lambdarank"
        assert cfg["lgbm"]["num_leaves"] == 31, "unmentioned lgbm keys must survive"
        assert cfg["seeds"] == [1, 2]

    def test_no_overrides_is_identity(self):
        from stock5.config import load_yaml

        assert train._merge_cfg(None) == load_yaml("model")


class _StubPaths:
    def __init__(self, root):
        self.factors = root


class _StubBase:
    def __init__(self, root):
        self.paths = _StubPaths(root)


@pytest.fixture
def std_dir(tmp_path, monkeypatch):
    d = tmp_path / "std"
    d.mkdir()
    monkeypatch.setattr(dataset, "get_base_config", lambda: _StubBase(tmp_path))
    return d


def _touch(std_dir, *names):
    for n in names:
        (std_dir / f"{n}.parquet").touch()


class TestResolveFeatures:
    def test_pinned_list_passthrough(self, std_dir):
        _touch(std_dir, "a", "b")
        assert dataset.resolve_features({"features": ["a", "b"]}, production=True) == ["a", "b"]

    def test_features_add_dedup_preserves_order(self, std_dir):
        _touch(std_dir, "a", "b", "c")
        cfg = {"features": ["a", "b"], "features_add": ["b", "c"]}
        assert dataset.resolve_features(cfg, production=False) == ["a", "b", "c"]

    def test_accepted_sentinel_experiments_only(self, std_dir, monkeypatch):
        _touch(std_dir, "x")
        monkeypatch.setattr(dataset, "accepted_factors", lambda: ["x"])
        assert dataset.resolve_features({"features": "accepted"}, production=False) == ["x"]
        with pytest.raises(RuntimeError, match="pinned features"):
            dataset.resolve_features({"features": "accepted"}, production=True)

    def test_production_without_pin_raises(self, std_dir):
        with pytest.raises(RuntimeError, match="pinned features"):
            dataset.resolve_features({}, production=True)

    def test_absent_features_falls_back_for_experiments(self, std_dir, monkeypatch):
        _touch(std_dir, "x")
        monkeypatch.setattr(dataset, "accepted_factors", lambda: ["x"])
        assert dataset.resolve_features({}, production=False) == ["x"]

    def test_missing_parquet_raises_with_names(self, std_dir):
        _touch(std_dir, "a")
        with pytest.raises(RuntimeError, match="zz"):
            dataset.resolve_features({"features": ["a", "zz"]}, production=False)

    def test_unknown_sentinel_raises(self, std_dir):
        with pytest.raises(ValueError):
            dataset.resolve_features({"features": "all"}, production=False)


class StubBooster:
    def __init__(self, preds):
        self._p = np.asarray(preds, dtype=float)
        self.best_iteration = 7

    def predict(self, X, num_iteration=None, **kw):
        return self._p.copy()


class TestScoring:
    def test_single_booster_raw(self):
        p = np.array([3.0, 1.0, 2.0])
        out = scoring.ensemble_predict([StubBooster(p)], np.zeros((3, 1)))
        assert out == pytest.approx(p), "single seed must return the raw prediction (v1)"

    def test_seed_mean_is_per_date_z(self):
        d1, d2 = dt.date(2024, 1, 2), dt.date(2024, 1, 3)
        dates = np.array([d1, d1, d2, d2])
        # two seeds on wildly different scales; z-scoring must equalize them
        a = StubBooster([1.0, 2.0, 10.0, 30.0])
        b = StubBooster([200.0, 100.0, 5.0, 6.0])
        out = scoring.ensemble_predict([a, b], np.zeros((4, 1)), dates)
        # per-date z of a: [-1, 1, -1, 1]; of b: [1, -1, -1, 1] -> mean [0, 0, -1, 1]
        assert out == pytest.approx([0.0, 0.0, -1.0, 1.0])

    def test_epsilon_tiebreak(self):
        p = np.array([1.0, 1.0, 1.0])
        prev = np.array([1.0, 2.0, 3.0])
        out = scoring.compose_scores(
            [StubBooster(p)], np.zeros((3, 1)), prev_boosters=[StubBooster(prev)]
        )
        assert (np.diff(out) > 0).all(), "prev model must break ties"
        assert np.abs(out - p).max() < 1e-5, "tie-break must stay epsilon-sized"


class TestNeweyWest:
    def test_lag0_equals_plain_t(self):
        rng = np.random.default_rng(0)
        x = rng.normal(0.3, 1.0, 1500)
        plain = x.mean() / (x.std(ddof=0) / np.sqrt(len(x)))
        assert nw_tstat(x, 0) == pytest.approx(plain, rel=1e-9)

    def test_autocorrelation_shrinks_t(self):
        rng = np.random.default_rng(1)
        base = rng.normal(0.3, 1.0, 300)
        overlapped = np.repeat(base, 10)  # 10-day overlap -> strong serial corr
        assert abs(nw_tstat(overlapped, 10)) < abs(nw_tstat(overlapped, 0)) * 0.6
