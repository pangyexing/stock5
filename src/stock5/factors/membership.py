"""Concept-board membership matrices for graph factors (roadmap 3a/3b).

Source: ths_member (同花顺概念板块, ~400 boards / 72k memberships). The table is
a STATIC snapshot — in_date/out_date are entirely null at the source — so
membership carries mild composition lookahead (a stock added to a hot concept
appears as a member for the whole history). Documented limitation; concept
factors must clear the gate with this handicap, and any adopted factor should
be re-checked once a dated membership source exists.

Boards with fewer than MIN_MEMBERS resolvable members are dropped (no peer
signal), as are mega-boards above MAX_MEMBERS (融资融券-style catch-alls whose
"peers" are half the market).
"""

from __future__ import annotations

import numpy as np
import polars as pl

from stock5.data.sync import scan_table

MIN_MEMBERS = 5
MAX_MEMBERS = 300

_CACHE: dict[tuple, np.ndarray] = {}


def ths_concept_membership(codes: tuple[str, ...]) -> np.ndarray:
    """-> (n_codes x n_groups) binary membership matrix aligned to `codes`."""
    key = (hash(codes), len(codes))
    if key in _CACHE:
        return _CACHE[key]
    tm = (
        scan_table("ths_member")
        .select("ts_code", "con_code")  # ts_code = board index, con_code = member stock
        .collect()
    )
    code_pos = {c: i for i, c in enumerate(codes)}
    tm = tm.filter(pl.col("con_code").is_in(list(codes)))
    sizes = tm.group_by("ts_code").len()
    keep = sizes.filter(
        pl.col("len").is_between(MIN_MEMBERS, MAX_MEMBERS)
    )["ts_code"].to_list()
    tm = tm.filter(pl.col("ts_code").is_in(keep))
    groups = {g: gi for gi, g in enumerate(sorted(set(keep)))}
    B = np.zeros((len(codes), len(groups)), dtype=np.float64)
    for board, member in tm.select("ts_code", "con_code").iter_rows():
        B[code_pos[member], groups[board]] = 1.0
    _CACHE[key] = B
    return B
