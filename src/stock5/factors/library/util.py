"""Shared helpers for factor library modules."""

from __future__ import annotations

import numpy as np

from stock5.factors.base_panel import FeaturePanel


def industry_demean(panel: FeaturePanel, x: np.ndarray) -> np.ndarray:
    """Subtract per-date industry mean (vectorized via bincount per row)."""
    inds = panel.industry
    labels, inv = np.unique(inds, return_inverse=True)
    out = np.empty_like(x)
    for t in range(x.shape[0]):
        row = x[t]
        valid = ~np.isnan(row)
        sums = np.bincount(inv[valid], weights=row[valid], minlength=len(labels))
        cnts = np.bincount(inv[valid], minlength=len(labels))
        with np.errstate(all="ignore"):
            means = sums / cnts
        out[t] = row - means[inv]
    return out


def ffill_limited(x: np.ndarray, horizon: int) -> np.ndarray:
    """Forward-fill event values down the date axis, expiring after `horizon` rows."""
    n = x.shape[0]
    filled = x.copy()
    age = np.full(x.shape[1], horizon + 1, dtype=np.int64)
    last = np.full(x.shape[1], np.nan)
    for t in range(n):
        fresh = ~np.isnan(x[t])
        last[fresh] = x[t][fresh]
        age[fresh] = 0
        expired = age > horizon
        filled[t] = np.where(expired, np.nan, last)
        age += 1
    return filled


def streak(flag: np.ndarray) -> np.ndarray:
    """Consecutive run length of a (0/1) flag matrix, per column."""
    out = np.zeros_like(flag)
    f = np.nan_to_num(flag, nan=0.0)
    for t in range(flag.shape[0]):
        prev = out[t - 1] if t > 0 else 0.0
        out[t] = (prev + 1.0) * f[t]
    return out


def fill_zero_where_traded(panel: FeaturePanel, x: np.ndarray) -> np.ndarray:
    traded = ~np.isnan(panel.matrix("close"))
    return np.where(traded & np.isnan(x), 0.0, x)
