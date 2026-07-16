"""Score composition shared by walk-forward OOS scoring and the live daily job.

A refit's score is the seed-ensemble prediction (mean of per-date z-scored
predictions; a single booster returns its raw prediction) plus a 1e-6
tie-break from the previous refit's z-scored prediction. train.py and
live/daily_job.py must both import from here — the two paths must never drift.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import polars as pl


def _z(a: np.ndarray) -> np.ndarray:
    return (a - a.mean()) / (a.std() + 1e-12)


def ensemble_predict(
    boosters: list[lgb.Booster], X: np.ndarray, dates: np.ndarray | None = None
) -> np.ndarray:
    """Mean of per-date z-scored seed predictions; raw prediction if single seed.

    Per-date z is rank-equivalent per date (downstream only consumes
    cross-sectional ranks) and reproduces exactly on a single live date.
    Without `dates` the z is global — only valid for a single-date X."""
    preds = [b.predict(X, num_iteration=b.best_iteration) for b in boosters]
    if len(preds) == 1:
        return preds[0]
    if dates is None:
        return np.mean([_z(p) for p in preds], axis=0)
    zs = [
        pl.DataFrame({"p": p, "d": dates})
        .select(
            z=(pl.col("p") - pl.col("p").mean().over("d"))
            / (pl.col("p").std(ddof=0).over("d") + 1e-12)
        )["z"]
        .to_numpy()
        for p in preds
    ]
    return np.mean(zs, axis=0)


def compose_scores(
    boosters: list[lgb.Booster],
    X: np.ndarray,
    dates: np.ndarray | None = None,
    prev_boosters: list[lgb.Booster] | None = None,
) -> np.ndarray:
    """Score = seed-ensemble prediction + epsilon tie-break from the previous
    refit. Shallow refits emit few distinct values; without the tie-break, ties
    resolve by code order. Stale-model *averaging* hurt in ablations — the
    previous refit contributes 1e-6 of a z-score, nothing more."""
    pred = ensemble_predict(boosters, X, dates)
    if prev_boosters:
        prev = ensemble_predict(prev_boosters, X, dates)
        pred = pred + 1e-6 * _z(prev)
    return pred
