"""Factor operator correctness vs hand-computed values."""

import numpy as np
import pytest

from stock5.factors import ops

X = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, np.nan], [4.0, 40.0], [5.0, 50.0]])


class TestTimeSeries:
    def test_ts_delay(self):
        d = ops.ts_delay(X, 1)
        assert np.isnan(d[0, 0]) and d[1, 0] == 1.0 and d[4, 1] == 40.0

    def test_ts_delta(self):
        d = ops.ts_delta(X, 2)
        assert d[2, 0] == 2.0
        assert np.isnan(d[1, 0])

    def test_ts_pct(self):
        d = ops.ts_pct(X, 1)
        assert d[1, 0] == pytest.approx(1.0)     # 2/1 - 1
        assert d[1, 1] == pytest.approx(1.0)     # 20/10 - 1

    def test_ts_mean_with_nan(self):
        m = ops.ts_mean(X, 3)
        assert m[2, 0] == pytest.approx(2.0)          # (1+2+3)/3
        assert m[3, 1] == pytest.approx(30.0)         # (20+nan+40) -> (20+40)/2
        assert np.isnan(m[1, 0])                      # window not yet full

    def test_ts_std(self):
        s = ops.ts_std(X, 3)
        assert s[2, 0] == pytest.approx(np.std([1, 2, 3], ddof=1))

    def test_ts_min_max(self):
        assert ops.ts_max(X, 3)[2, 0] == 3.0
        assert ops.ts_min(X, 3)[2, 0] == 1.0
        assert ops.ts_max(X, 3)[4, 1] == 50.0  # NaN skipped

    def test_ts_rank(self):
        r = ops.ts_rank(X, 3)
        assert r[2, 0] == pytest.approx(1.0)  # 3 is highest of (1,2,3)
        assert r[4, 0] == pytest.approx(1.0)

    def test_ts_corr_perfect(self):
        y = X * 2.0
        c = ops.ts_corr(X, y, 3)
        assert c[2, 0] == pytest.approx(1.0, abs=1e-6)

    def test_decay_linear(self):
        d = ops.decay_linear(X, 3)
        # weights 1,2,3 on values 1,2,3 -> (1+4+9)/6
        assert d[2, 0] == pytest.approx(14 / 6)

    def test_ts_argmax_age(self):
        a = ops.ts_argmax_age(X, 3)
        assert a[2, 0] == 0.0  # max (3) is today


class TestSkew:
    def test_symmetric_is_zero(self):
        x = np.array([[1.0], [2.0], [3.0]])
        assert ops.ts_skew(x, 3)[2, 0] == pytest.approx(0.0, abs=1e-9)

    def test_right_tail_positive(self):
        x = np.array([[1.0], [1.0], [1.0], [10.0]])
        assert ops.ts_skew(x, 4)[3, 0] > 0

    def test_nan_skipped(self):
        x = np.array([[1.0], [np.nan], [2.0], [3.0], [4.0]])
        # window (nan,2,3,4): 3 of 4 valid >= min_count(4)=2 -> symmetric -> 0
        assert ops.ts_skew(x, 4)[4, 0] == pytest.approx(0.0, abs=1e-9)

    def test_window_not_full_is_nan(self):
        x = np.array([[1.0], [2.0], [3.0]])
        assert np.isnan(ops.ts_skew(x, 3)[1, 0])


class TestSplitDiff:
    # x = day returns, by = day turnover; window = all 4 days
    X4 = np.array([[1.0], [2.0], [3.0], [4.0]])
    BY = np.array([[10.0], [40.0], [20.0], [30.0]])

    def test_sum_hand_computed(self):
        # by-order asc: d0(10), d2(20), d3(30), d1(40); halves k=2
        # low = x[d0]+x[d2] = 1+3 = 4; high = x[d3]+x[d1] = 4+2 = 6
        d = ops.ts_split_diff(self.X4, self.BY, 4, agg="sum")
        assert d[3, 0] == pytest.approx(2.0)

    def test_mean_hand_computed(self):
        d = ops.ts_split_diff(self.X4, self.BY, 4, agg="mean")
        assert d[3, 0] == pytest.approx(1.0)  # 6/2 - 4/2

    def test_nan_day_dropped_and_middle_unused(self):
        # d2 invalid -> valid d0(10), d3(30), d1(40); k=1: low={d0}, high={d1}
        x = np.array([[1.0], [2.0], [np.nan], [4.0]])
        d = ops.ts_split_diff(x, self.BY, 4, agg="sum")
        assert d[3, 0] == pytest.approx(1.0)  # 2 - 1

    def test_too_few_valid_days_is_nan(self):
        x = np.array([[1.0], [np.nan], [np.nan], [np.nan]])
        assert np.isnan(ops.ts_split_diff(x, self.BY, 4)[3, 0])

    def test_chunking_matches_unchunked(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(60, 7))
        by = rng.normal(size=(60, 7))
        a = ops.ts_split_diff(x, by, 10, chunk=2)
        b = ops.ts_split_diff(x, by, 10, chunk=100)
        assert np.allclose(a, b, equal_nan=True)

    def test_unknown_agg_raises(self):
        with pytest.raises(ValueError):
            ops.ts_split_diff(self.X4, self.BY, 4, agg="median")


class TestCrossSection:
    def test_rank_cs(self):
        x = np.array([[3.0, 1.0, 2.0, np.nan]])
        r = ops.rank_cs(x)
        assert r[0, 0] == pytest.approx(1.0)
        assert r[0, 1] == pytest.approx(0.0)
        assert r[0, 2] == pytest.approx(0.5)
        assert np.isnan(r[0, 3])

    def test_zscore_cs(self):
        x = np.array([[1.0, 2.0, 3.0]])
        z = ops.zscore_cs(x)
        assert z[0, 1] == pytest.approx(0.0, abs=1e-9)
        assert z[0, 2] > 0

    def test_div_protected(self):
        out = ops.div_protected(np.array([[1.0, 1.0]]), np.array([[0.0, 2.0]]))
        assert np.isnan(out[0, 0]) and out[0, 1] == 0.5


class TestMarketModel:
    def test_rolling_beta_of_benchmark_itself(self):
        rng = np.random.default_rng(7)
        bench = rng.normal(0, 0.01, 100)
        ret = np.column_stack([bench, 2 * bench])
        beta = ops.rolling_beta(ret, bench, 60)
        assert beta[-1, 0] == pytest.approx(1.0, abs=1e-6)
        assert beta[-1, 1] == pytest.approx(2.0, abs=1e-6)

    def test_resid_vol_zero_for_perfect_fit(self):
        rng = np.random.default_rng(7)
        bench = rng.normal(0, 0.01, 100)
        ret = np.column_stack([1.5 * bench])
        rv = ops.rolling_resid_vol(ret, bench, 60)
        assert rv[-1, 0] == pytest.approx(0.0, abs=1e-9)


class TestPeerMean:
    def test_excludes_self_and_averages_group(self):
        from stock5.factors.ops import peer_mean
        # 3 stocks, one group containing all: peer mean of stock0 = mean(x1, x2)
        x = np.array([[1.0, 2.0, 3.0]])
        B = np.ones((3, 1))
        out = peer_mean(x, B)
        assert out[0, 0] == pytest.approx(2.5)
        assert out[0, 1] == pytest.approx(2.0)
        assert out[0, 2] == pytest.approx(1.5)

    def test_nan_member_ignored_and_isolated_stock_nan(self):
        from stock5.factors.ops import peer_mean
        # stock2's value is NaN; stock3 belongs to no group
        x = np.array([[1.0, 2.0, np.nan, 9.0]])
        B = np.array([[1.0], [1.0], [1.0], [0.0]])
        out = peer_mean(x, B)
        assert out[0, 0] == pytest.approx(2.0)   # only stock1 is a valid peer
        assert np.isnan(out[0, 2]) or out[0, 2] == pytest.approx(1.5)  # nan self: peers 0,1
        assert np.isnan(out[0, 3])

    def test_multi_group_multiset_union(self):
        from stock5.factors.ops import peer_mean
        # stock0 in groups A{0,1} and B{0,2}: peers multiset {1, 2}
        x = np.array([[10.0, 2.0, 4.0]])
        B = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
        out = peer_mean(x, B)
        assert out[0, 0] == pytest.approx(3.0)

    def test_include_self(self):
        from stock5.factors.ops import peer_mean
        x = np.array([[1.0, 3.0]])
        B = np.ones((2, 1))
        out = peer_mean(x, B, exclude_self=False)
        assert out[0, 0] == pytest.approx(2.0)
