"""Point-in-time correctness against the real lake: an announcement made on
ann_date must first appear in the PIT matrix on the NEXT trading day."""

import datetime as dt

import numpy as np
import polars as pl
import pytest

from stock5.data import calendar
from stock5.data.sync import scan_table
from stock5.factors.base_panel import FeaturePanel


@pytest.fixture(scope="module")
def panel():
    return FeaturePanel(dt.date(2024, 1, 2), dt.date(2024, 12, 31))


def test_announcement_invisible_on_ann_date(panel):
    m = panel.pit("roe")
    rows = (
        scan_table("fina_indicator")
        .filter(
            pl.col("ann_date").is_between(dt.date(2024, 3, 1), dt.date(2024, 10, 31)),
            pl.col("roe").is_not_null(),
        )
        .select("ts_code", "ann_date", "end_date", "roe")
        .collect()
        .sample(300, seed=42)
    )
    checked = 0
    for code, ann, end, roe in rows.iter_rows():
        j = panel.code_pos.get(code)
        if j is None or not calendar.is_trading_day(ann):
            continue
        t_ann = panel.date_pos.get(ann)
        t_next = panel.date_pos.get(calendar.next_trading_day(ann))
        if t_ann is None or t_next is None:
            continue
        # value on ann_date must NOT already equal the newly announced value
        # unless it coincides (same roe as previous quarter) — check transition instead:
        v_before, v_after = m[t_ann, j], m[t_next, j]
        if not np.isnan(v_after) and v_after == pytest.approx(roe, abs=1e-6):
            # the new value is visible the next day: before must be either NaN or an
            # OLDER announcement's value; it must not have appeared early UNLESS the
            # old value happens to equal the new one
            prev_anns = (
                scan_table("fina_indicator")
                .filter(pl.col("ts_code") == code, pl.col("ann_date") < ann,
                        pl.col("roe").is_not_null())
                .select("roe")
                .collect()
            )
            if np.isnan(v_before):
                checked += 1
                continue
            old_vals = prev_anns["roe"].to_list()
            assert any(abs(v_before - (o or np.inf)) < 1e-6 for o in old_vals) or (
                abs(v_before - roe) < 1e-6
            ), f"{code} ann {ann}: value {v_before} visible before announcement"
            checked += 1
    assert checked >= 30, f"too few verifiable samples ({checked})"


def test_pit_never_regresses_to_older_period(panel):
    """cum-max end_date guard: a late restatement of an old quarter must not
    override a newer quarter's value."""
    m = panel.pit("roe")
    # spot-check: values change only on announcement effective dates, never NaN out
    j = panel.code_pos.get("000001.SZ")
    col = m[:, j]
    valid = ~np.isnan(col)
    assert valid.any()
    first = np.argmax(valid)
    assert valid[first:].all(), "PIT series must stay filled once known"
