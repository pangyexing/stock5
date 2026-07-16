"""End-to-end smoke: a 6-month naive backtest over the real lake must run and
produce sane outputs. Catches wiring regressions across hub/engine/metrics."""

import datetime as dt

import pytest

from stock5.backtest.engine import BacktestConfig, run_backtest
from stock5.backtest.metrics import compute_metrics
from stock5.strategies.base import get_strategy


@pytest.mark.slow
def test_smoke_naive_backtest():
    cfg = BacktestConfig(start=dt.date(2024, 1, 2), end=dt.date(2024, 6, 28),
                         initial_cash=250_000)
    out = run_backtest(cfg, get_strategy("naive_top10"))
    metrics = compute_metrics(out.nav, out.trades, "000300.SH")

    assert len(out.nav) > 100
    nav = out.nav["nav"]
    assert nav[0] == pytest.approx(250_000, rel=0.01)
    assert 0.3 < nav[-1] / nav[0] < 3.0            # no NAV explosion/implosion
    assert metrics["n_trades"] > 20
    assert -1.0 < metrics["max_drawdown"] <= 0.0
    assert (out.nav["cash"] >= -1e-6).all()         # cash never negative
    # every sell must be of previously-held shares (T+1 respected end-to-end)
    trades = out.trades.sort("date")
    held: dict[str, int] = {}
    for r in trades.iter_rows(named=True):
        if r["side"] == "buy":
            held[r["code"]] = held.get(r["code"], 0) + r["qty"]
        else:
            assert held.get(r["code"], 0) >= r["qty"], f"oversell {r['code']} on {r['date']}"
            held[r["code"]] -= r["qty"]
