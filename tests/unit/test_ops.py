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
