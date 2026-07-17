"""NaN-aware time-series / cross-sectional operators on (n_dates x n_codes) matrices.

Shared by the hand-written factor library and the GP mining module, so mined
expressions and seed factors speak the same language."""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

EPS = 1e-12


def _win(x: np.ndarray, w: int) -> np.ndarray:
    """Trailing windows: out[t] = x[t-w+1 : t+1]; result shape (n-w+1, cols, w)."""
    return sliding_window_view(x, w, axis=0)


def _pad(res: np.ndarray, w: int) -> np.ndarray:
    """Pad leading w-1 rows with NaN to restore original length."""
    pad = np.full((w - 1, res.shape[1]), np.nan)
    return np.vstack([pad, res])


def _min_count(w: int) -> int:
    return max(2, int(w * 0.6))


def _nan_guard(values: np.ndarray, counts: np.ndarray, w: int) -> np.ndarray:
    return np.where(counts >= _min_count(w), values, np.nan)


def ts_delay(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full_like(x, np.nan)
    out[n:] = x[:-n]
    return out


def ts_delta(x: np.ndarray, n: int) -> np.ndarray:
    return x - ts_delay(x, n)


def ts_pct(x: np.ndarray, n: int) -> np.ndarray:
    prev = ts_delay(x, n)
    with np.errstate(all="ignore"):
        return x / prev - 1.0


def ts_mean(x: np.ndarray, w: int) -> np.ndarray:
    win = _win(x, w)
    with np.errstate(all="ignore"):
        counts = np.sum(~np.isnan(win), axis=2)
        vals = np.nanmean(win, axis=2)
    return _pad(_nan_guard(vals, counts, w), w)


def ts_sum(x: np.ndarray, w: int) -> np.ndarray:
    win = _win(x, w)
    with np.errstate(all="ignore"):
        counts = np.sum(~np.isnan(win), axis=2)
        vals = np.nansum(win, axis=2)
    return _pad(_nan_guard(vals, counts, w), w)


def ts_std(x: np.ndarray, w: int) -> np.ndarray:
    win = _win(x, w)
    with np.errstate(all="ignore"):
        counts = np.sum(~np.isnan(win), axis=2)
        vals = np.nanstd(win, axis=2, ddof=1)
    return _pad(_nan_guard(vals, counts, w), w)


def ts_min(x: np.ndarray, w: int) -> np.ndarray:
    win = _win(x, w)
    with np.errstate(all="ignore"):
        counts = np.sum(~np.isnan(win), axis=2)
        vals = np.nanmin(np.where(np.isnan(win), np.inf, win), axis=2)
        vals = np.where(np.isinf(vals), np.nan, vals)
    return _pad(_nan_guard(vals, counts, w), w)


def ts_max(x: np.ndarray, w: int) -> np.ndarray:
    win = _win(x, w)
    with np.errstate(all="ignore"):
        counts = np.sum(~np.isnan(win), axis=2)
        vals = np.nanmax(np.where(np.isnan(win), -np.inf, win), axis=2)
        vals = np.where(np.isinf(vals), np.nan, vals)
    return _pad(_nan_guard(vals, counts, w), w)


def ts_median(x: np.ndarray, w: int) -> np.ndarray:
    win = _win(x, w)
    with np.errstate(all="ignore"):
        counts = np.sum(~np.isnan(win), axis=2)
        vals = np.nanmedian(win, axis=2)
    return _pad(_nan_guard(vals, counts, w), w)


def ts_rank(x: np.ndarray, w: int) -> np.ndarray:
    """Percentile rank of the current value within its trailing window (0..1)."""
    win = _win(x, w)
    cur = win[:, :, -1:]
    with np.errstate(all="ignore"):
        counts = np.sum(~np.isnan(win), axis=2)
        less = np.nansum((win < cur).astype(np.float32), axis=2)
        vals = np.where(counts > 1, less / np.maximum(counts - 1, 1), np.nan)
        vals = np.where(np.isnan(cur[:, :, 0]), np.nan, vals)
    return _pad(_nan_guard(vals, counts, w), w)


def ts_argmax_age(x: np.ndarray, w: int) -> np.ndarray:
    """Trading days since the window maximum (0 = today is the max)."""
    win = _win(x, w)
    filled = np.where(np.isnan(win), -np.inf, win)
    idx = np.argmax(filled, axis=2)
    vals = (w - 1 - idx).astype(np.float64)
    vals[np.all(np.isnan(win), axis=2)] = np.nan
    return _pad(vals, w)


def ts_skew(x: np.ndarray, w: int) -> np.ndarray:
    """Rolling skewness (third standardized central moment), NaN-aware."""
    win = _win(x, w)
    with np.errstate(all="ignore"):
        counts = np.sum(~np.isnan(win), axis=2)
        mu = np.nanmean(win, axis=2, keepdims=True)
        dev = win - mu
        m2 = np.nanmean(dev**2, axis=2)
        m3 = np.nanmean(dev**3, axis=2)
        vals = m3 / (m2**1.5 + EPS)
    return _pad(_nan_guard(vals, counts, w), w)


def ts_split_diff(
    x: np.ndarray, by: np.ndarray, w: int, agg: str = "sum", chunk: int = 256
) -> np.ndarray:
    """Within each trailing window, rank days by `by` and return
    agg(x | top-half days) - agg(x | bottom-half days). Days where x or by is
    NaN are dropped; with an odd number of valid days the middle day is unused.
    Column-chunked: a full-panel argsort would allocate multi-GB temporaries."""
    if agg not in ("sum", "mean"):
        raise ValueError(f"unknown agg: {agg!r}")
    n, m = x.shape
    out = np.full((n, m), np.nan)
    both = ~np.isnan(x) & ~np.isnan(by)
    xm = np.where(both, x, np.nan)
    bm = np.where(both, by, np.nan)
    pos = np.arange(w)[None, None, :]
    for c0 in range(0, m, chunk):
        c1 = min(c0 + chunk, m)
        wx = _win(xm[:, c0:c1], w)
        wb = _win(bm[:, c0:c1], w)
        counts = np.sum(~np.isnan(wb), axis=2)
        k = counts // 2
        order = np.argsort(np.where(np.isnan(wb), np.inf, wb), axis=2)
        xs = np.take_along_axis(wx, order, axis=2)  # x sorted by `by` asc, NaN days last
        low = pos < k[..., None]
        high = (pos >= (counts - k)[..., None]) & (pos < counts[..., None])
        with np.errstate(all="ignore"):
            lo = np.nansum(np.where(low, xs, 0.0), axis=2)
            hi = np.nansum(np.where(high, xs, 0.0), axis=2)
            vals = hi - lo
            if agg == "mean":
                vals = vals / np.maximum(k, 1)
        vals = np.where(k >= 1, vals, np.nan)
        out[w - 1:, c0:c1] = _nan_guard(vals, counts, w)
    return out


def ts_corr(x: np.ndarray, y: np.ndarray, w: int) -> np.ndarray:
    """Rolling Pearson correlation between two matrices."""
    both = ~np.isnan(x) & ~np.isnan(y)
    xm = np.where(both, x, np.nan)
    ym = np.where(both, y, np.nan)
    wx, wy = _win(xm, w), _win(ym, w)
    with np.errstate(all="ignore"):
        counts = np.sum(~np.isnan(wx), axis=2)
        mx = np.nanmean(wx, axis=2, keepdims=True)
        my = np.nanmean(wy, axis=2, keepdims=True)
        cov = np.nanmean((wx - mx) * (wy - my), axis=2)
        sx = np.nanstd(wx, axis=2)
        sy = np.nanstd(wy, axis=2)
        vals = cov / (sx * sy + EPS)
    return _pad(_nan_guard(np.clip(vals, -1, 1), counts, w), w)


def decay_linear(x: np.ndarray, w: int) -> np.ndarray:
    """Linearly-decayed weighted mean (recent = heaviest)."""
    win = _win(x, w)
    weights = np.arange(1, w + 1, dtype=np.float64)
    with np.errstate(all="ignore"):
        mask = ~np.isnan(win)
        counts = mask.sum(axis=2)
        wsum = np.where(mask, weights, 0.0).sum(axis=2)
        vals = np.nansum(win * weights, axis=2) / (wsum + EPS)
    return _pad(_nan_guard(vals, counts, w), w)


def rank_cs(x: np.ndarray) -> np.ndarray:
    """Cross-sectional percentile rank per date (0..1), NaN preserved."""
    order = np.argsort(np.where(np.isnan(x), np.inf, x), axis=1)
    ranks = np.empty_like(x)
    n_valid = (~np.isnan(x)).sum(axis=1, keepdims=True).astype(np.float64)
    idx = np.arange(x.shape[1])[None, :].repeat(x.shape[0], axis=0)
    np.put_along_axis(ranks, order, idx.astype(np.float64), axis=1)
    with np.errstate(all="ignore"):
        pct = ranks / np.maximum(n_valid - 1, 1)
    return np.where(np.isnan(x), np.nan, pct)


def zscore_cs(x: np.ndarray) -> np.ndarray:
    with np.errstate(all="ignore"):
        mu = np.nanmean(x, axis=1, keepdims=True)
        sd = np.nanstd(x, axis=1, keepdims=True)
        return (x - mu) / (sd + EPS)


def div_protected(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(all="ignore"):
        out = a / b
    out[np.abs(b) < EPS] = np.nan
    out[np.isinf(out)] = np.nan
    return out


def log1p_signed(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def rolling_beta(ret: np.ndarray, bench_ret: np.ndarray, w: int) -> np.ndarray:
    """Beta of each stock vs a benchmark return vector (len n_dates)."""
    b = np.broadcast_to(bench_ret[:, None], ret.shape)
    both = ~np.isnan(ret) & ~np.isnan(b)
    rm = np.where(both, ret, np.nan)
    bm = np.where(both, b, np.nan)
    wr, wb = _win(rm, w), _win(bm, w)
    with np.errstate(all="ignore"):
        counts = np.sum(~np.isnan(wr), axis=2)
        mr = np.nanmean(wr, axis=2, keepdims=True)
        mb = np.nanmean(wb, axis=2, keepdims=True)
        cov = np.nanmean((wr - mr) * (wb - mb), axis=2)
        var = np.nanvar(wb, axis=2)
        vals = cov / (var + EPS)
    return _pad(_nan_guard(vals, counts, w), w)


def rolling_resid(ret: np.ndarray, bench_ret: np.ndarray, w: int) -> np.ndarray:
    """Residual return vs the single-factor market model (rolling beta)."""
    beta = rolling_beta(ret, bench_ret, w)
    return ret - beta * bench_ret[:, None]


def rolling_resid_vol(ret: np.ndarray, bench_ret: np.ndarray, w: int) -> np.ndarray:
    """Idiosyncratic volatility: std of residual from single-factor market model."""
    return ts_std(rolling_resid(ret, bench_ret, w), w)


def peer_mean(x: np.ndarray, membership: np.ndarray, exclude_self: bool = True) -> np.ndarray:
    """Graph aggregation: mean of x over each stock's group peers (roadmap 3a).

    membership: (n_codes x n_groups) binary matrix; a stock in several groups
    averages over the multiset union of those groups' members. NaN entries of x
    contribute nothing; stocks with no group or no valid peer get NaN.
    Sparse matmuls keep this O(nnz) — dense would be minutes per factor.
    """
    from scipy import sparse

    B = sparse.csr_matrix(np.nan_to_num(membership, nan=0.0).astype(np.float64))
    BT = B.T.tocsr()
    m = ~np.isnan(x)
    V = np.where(m, x, 0.0)
    S = (BT @ V.T).T                       # (T x G) group sums of valid values
    C = (BT @ m.astype(np.float64).T).T    # (T x G) valid-member counts
    psum = (B @ S.T).T                     # (T x N) summed over own groups
    pcnt = (B @ C.T).T
    if exclude_self:
        k = np.asarray(B.sum(axis=1)).ravel()  # own-membership count per stock
        psum = psum - V * k
        pcnt = pcnt - m * k
    with np.errstate(all="ignore"):
        return np.where(pcnt >= 1, psum / np.maximum(pcnt, 1.0), np.nan)
