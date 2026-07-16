"""Shuffle-future guard: values at date T computed from a panel ending at T must be
identical to values at T from a panel extending months beyond T. If a factor or
PIT join ever peeks forward, the truncated and extended panels diverge."""

import datetime as dt

import numpy as np
import pytest

from stock5.factors.base_panel import FeaturePanel
from stock5.factors.spec import load_library

CUT = dt.date(2024, 6, 28)
START = dt.date(2023, 6, 1)
CHECK_FACTORS = ["mom_60", "rev_5", "turn_20", "ivol_60", "roe_dt_q", "mf_net_ratio_20",
                 "hk_d20", "winner_d5", "limitup_cnt_20", "holder_num_dchg"]


@pytest.fixture(scope="module")
def panels():
    short = FeaturePanel(START, CUT)
    long = FeaturePanel(START, dt.date(2024, 12, 31))
    return short, long


def test_factor_values_immune_to_future_data(panels):
    short, long = panels
    registry = load_library()
    t_short = short.date_pos[CUT]
    t_long = long.date_pos[CUT]
    common = sorted(set(short.codes) & set(long.codes))
    js = [short.code_pos[c] for c in common]
    jl = [long.code_pos[c] for c in common]

    for name in CHECK_FACTORS:
        spec = registry[name]
        m_short = spec.fn(short)[t_short][js]
        m_long = spec.fn(long)[t_long][jl]
        both = ~np.isnan(m_short) & ~np.isnan(m_long)
        assert both.sum() > 500, f"{name}: too few comparable values"
        np.testing.assert_allclose(
            m_short[both], m_long[both], rtol=1e-9, atol=1e-12,
            err_msg=f"{name}: values at {CUT} depend on future data (LEAK)",
        )
        # NaN patterns must agree too (a value appearing only with future data is a leak)
        only_long = np.isnan(m_short) & ~np.isnan(m_long)
        assert only_long.mean() < 0.001, f"{name}: {only_long.sum()} values appear only with future data"
