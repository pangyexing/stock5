"""Broker simulator correctness: T+1, price limits, fees, lots, dividends."""

import datetime as dt

import numpy as np
import polars as pl
import pytest

from stock5.backtest.broker_sim import Broker, Order
from stock5.backtest.costs import buy_fees, sell_fees
from stock5.config import CostConfig
from stock5.data.hub import MarketData

D = [dt.date(2024, 1, 2), dt.date(2024, 1, 3), dt.date(2024, 1, 4), dt.date(2024, 1, 5)]


def make_md(
    open_, close, pre_close=None, up=None, dn=None, dividends=None, high=None, low=None
) -> MarketData:
    open_ = np.asarray(open_, dtype=float)
    close = np.asarray(close, dtype=float)
    n_d, n_c = open_.shape
    codes = [f"00000{j}.SZ" for j in range(n_c)]
    if pre_close is None:
        pre_close = np.vstack([close[:1], close[:-1]])
    pre_close = np.asarray(pre_close, dtype=float)
    up = np.asarray(up, dtype=float) if up is not None else np.round(pre_close * 1.10, 2)
    dn = np.asarray(dn, dtype=float) if dn is not None else np.round(pre_close * 0.90, 2)
    return MarketData(
        dates=D[:n_d], codes=codes, names={},
        open=open_, high=high if high is not None else close, low=low if low is not None else open_,
        close=close, pre_close=np.asarray(pre_close, dtype=float),
        amount=np.full_like(close, 1e5), up_limit=up, down_limit=dn,
        close_hfq=close.copy(), tradable=np.ones_like(close, dtype=bool),
        dividends=dividends or {},
        benchmarks=pl.DataFrame({"trade_date": D[:n_d]}),
    )


def make_broker(cash=100_000.0, slippage=0.0) -> Broker:
    return Broker(cash=cash, cost_cfg=CostConfig(), slippage=slippage)


class TestT1:
    def test_buy_today_cannot_sell_today(self):
        md = make_md([[10.0], [10.0], [10.0]], [[10.0], [10.0], [10.0]])
        b = make_broker()
        b.begin_day(md, 0)
        b.submit([Order("000000.SZ", "buy", D[0], value=50_000)])
        b.begin_day(md, 1)
        b.execute_pending(md, 1)  # buy fills on day 1
        pos = b.positions["000000.SZ"]
        assert pos.qty == 5000 and pos.sellable == 0

        # sell order decided day 1, attempted day 2 -> allowed (shares unlocked)
        b.submit([Order("000000.SZ", "sell", D[1], qty=5000)])
        b.begin_day(md, 2)
        assert b.positions["000000.SZ"].sellable == 5000
        b.execute_pending(md, 2)
        assert "000000.SZ" not in b.positions

    def test_same_day_sell_attempt_retries(self):
        """A sell landing on the same day the buy filled must not execute."""
        md = make_md([[10.0], [10.0], [10.0]], [[10.0], [10.0], [10.0]])
        b = make_broker()
        b.begin_day(md, 0)
        b.submit([Order("000000.SZ", "buy", D[0], value=50_000)])
        b.begin_day(md, 1)
        b.execute_pending(md, 1)
        # force a same-day sell into pending (decision date D[0] so assert passes)
        b.submit([Order("000000.SZ", "sell", D[0], qty=5000)])
        b.execute_pending(md, 1)
        assert b.positions["000000.SZ"].qty == 5000  # not sold: sellable == 0
        assert len(b.pending) == 1  # retried tomorrow


class TestPriceLimits:
    def test_buy_no_fill_at_limit_up_open(self):
        # day1 opens exactly at up_limit (one-word board): buy must not fill
        md = make_md([[10.0], [11.0], [11.5]], [[10.0], [11.0], [11.6]])
        b = make_broker()
        b.submit([Order("000000.SZ", "buy", D[0], value=50_000)])
        b.begin_day(md, 1)
        b.execute_pending(md, 1)  # open 11.0 == up_limit 11.0
        assert "000000.SZ" not in b.positions
        assert len(b.pending) == 1
        b.begin_day(md, 2)
        b.execute_pending(md, 2)  # day2 opens 11.5 < limit 12.1 -> fills
        assert b.positions["000000.SZ"].qty > 0

    def test_sell_no_fill_at_limit_down_open(self):
        md = make_md([[10.0], [9.0], [9.2]], [[10.0], [9.0], [9.2]])
        b = make_broker()
        b.positions["000000.SZ"] = __import__("stock5.backtest.broker_sim", fromlist=["Position"]).Position(
            "000000.SZ", 1000, 1000, 10.0, D[0]
        )
        b.submit([Order("000000.SZ", "sell", D[0], qty=1000)])
        b.begin_day(md, 1)
        b.execute_pending(md, 1)  # open 9.0 == down_limit -> no fill
        assert b.positions["000000.SZ"].qty == 1000
        b.begin_day(md, 2)
        b.execute_pending(md, 2)
        assert "000000.SZ" not in b.positions


class TestSuspension:
    def test_order_on_suspended_stock_retries(self):
        md = make_md([[10.0], [np.nan], [10.5]], [[10.0], [np.nan], [10.5]])
        b = make_broker()
        b.submit([Order("000000.SZ", "buy", D[0], value=20_000)])
        b.begin_day(md, 1)
        b.execute_pending(md, 1)  # suspended: no fill
        assert not b.positions and len(b.pending) == 1
        b.begin_day(md, 2)
        b.execute_pending(md, 2)
        assert b.positions["000000.SZ"].qty == 1900  # floor(20000 / (100*10.5)) = 19 lots

    def test_suspended_position_valued_at_last_close(self):
        md = make_md([[10.0], [np.nan]], [[10.0], [np.nan]])
        b = make_broker(cash=0.0)
        from stock5.backtest.broker_sim import Position

        b.positions["000000.SZ"] = Position("000000.SZ", 1000, 1000, 10.0, D[0])
        assert b.nav(md, 1) == pytest.approx(10_000.0)


class TestFees:
    def test_fee_math_exact(self):
        cfg = CostConfig()
        # commission below minimum -> 5 CNY
        assert buy_fees(10_000, dt.date(2024, 1, 2), cfg) == pytest.approx(5 + 10_000 * 0.00001)
        # commission above minimum
        assert buy_fees(100_000, dt.date(2024, 1, 2), cfg) == pytest.approx(25 + 1.0)
        # stamp duty switch: 0.1% before 2023-08-28, 0.05% after
        before = sell_fees(100_000, dt.date(2023, 8, 25), cfg)
        after = sell_fees(100_000, dt.date(2023, 8, 28), cfg)
        assert before == pytest.approx(25 + 1.0 + 100.0)
        assert after == pytest.approx(25 + 1.0 + 50.0)

    def test_buy_respects_cash_including_fees(self):
        md = make_md([[10.0], [10.0]], [[10.0], [10.0]])
        b = make_broker(cash=1_010.0)
        b.submit([Order("000000.SZ", "buy", D[0], value=10_000)])
        b.begin_day(md, 1)
        b.execute_pending(md, 1)
        # 1 lot = 1000 CNY + ~5.01 fees <= 1010 -> fills exactly 1 lot
        assert b.positions["000000.SZ"].qty == 100
        assert b.cash == pytest.approx(1_010.0 - 1_000.0 - 5.0 - 0.01)


class TestLots:
    def test_integer_lots(self):
        md = make_md([[7.77], [7.77]], [[7.77], [7.77]])
        b = make_broker()
        b.submit([Order("000000.SZ", "buy", D[0], value=25_000)])
        b.begin_day(md, 1)
        b.execute_pending(md, 1)
        assert b.positions["000000.SZ"].qty % 100 == 0
        assert b.positions["000000.SZ"].qty == 3200  # floor(25000/777)=32 lots

    def test_high_priced_stock_skipped(self):
        md = make_md([[300.0], [300.0]], [[300.0], [300.0]])
        b = make_broker()
        b.submit([Order("000000.SZ", "buy", D[0], value=25_000)])
        b.begin_day(md, 1)
        b.execute_pending(md, 1)
        assert not b.positions and not b.pending  # dropped, logged in skipped
        assert len(b.skipped) == 1


class TestDividends:
    def test_cash_dividend_credited(self):
        md = make_md(
            [[10.0], [9.5]], [[10.0], [9.5]], pre_close=[[10.0], [9.5]],
            dividends={D[1]: [("000000.SZ", 0.0, 0.5)]},
        )
        from stock5.backtest.broker_sim import Position

        b = make_broker(cash=0.0)
        b.positions["000000.SZ"] = Position("000000.SZ", 1000, 1000, 10.0, D[0])
        b.begin_day(md, 1)
        assert b.cash == pytest.approx(500.0)          # 1000 shares x 0.5
        assert b.nav(md, 1) == pytest.approx(10_000.0)  # NAV continuous

    def test_bonus_shares(self):
        md = make_md(
            [[10.0], [5.0]], [[10.0], [5.0]], pre_close=[[10.0], [5.0]],
            dividends={D[1]: [("000000.SZ", 1.0, 0.0)]},  # 10送10
        )
        from stock5.backtest.broker_sim import Position

        b = make_broker(cash=0.0)
        b.positions["000000.SZ"] = Position("000000.SZ", 1000, 1000, 10.0, D[0])
        b.begin_day(md, 1)
        pos = b.positions["000000.SZ"]
        assert pos.qty == 2000 and pos.sellable == 2000
        assert b.nav(md, 1) == pytest.approx(10_000.0)
        assert pos.avg_cost == pytest.approx(5.0)

    def test_rights_issue_residual_adjustment(self):
        # price adjusted down with NO dividend record -> NAV-continuity cash credit
        md = make_md([[10.0], [9.0]], [[10.0], [9.0]], pre_close=[[10.0], [9.0]])
        from stock5.backtest.broker_sim import Position

        b = make_broker(cash=0.0)
        b.positions["000000.SZ"] = Position("000000.SZ", 1000, 1000, 10.0, D[0])
        b.begin_day(md, 1)
        assert b.nav(md, 1) == pytest.approx(10_000.0)


class TestLookahead:
    def test_order_cannot_fill_on_decision_date(self):
        md = make_md([[10.0], [10.0]], [[10.0], [10.0]])
        b = make_broker()
        b.submit([Order("000000.SZ", "buy", D[1], value=10_000)])
        b.begin_day(md, 1)
        with pytest.raises(AssertionError):
            b.execute_pending(md, 1)


class TestBoardOpeningFills:
    def test_broken_board_fills_at_limit_price(self):
        # day1 opens at the 11.0 limit but the board broke intraday
        # (open_times > 0): a queued buy fills AT the limit price
        md = make_md([[10.0], [11.0], [11.5]], [[10.0], [11.0], [11.6]],
                     up=[[11.0], [11.0], [12.1]])
        b = make_broker()
        b.board_open = np.array([[np.nan], [2.0], [np.nan]])
        b.begin_day(md, 0)
        b.submit([Order("000000.SZ", "buy", D[0], value=50_000)])
        b.begin_day(md, 1)
        b.execute_pending(md, 1)
        pos = b.positions["000000.SZ"]
        assert pos.qty > 0
        assert b.trades[-1].price == pytest.approx(11.0)  # limit price, no slippage on top

    def test_sealed_board_still_blocks(self):
        # open_times == 0 (sealed all day): the old binary no-fill holds
        md = make_md([[10.0], [11.0], [11.5]], [[10.0], [11.0], [11.6]],
                     up=[[11.0], [11.0], [12.1]])
        b = make_broker()
        b.board_open = np.array([[np.nan], [0.0], [np.nan]])
        b.begin_day(md, 0)
        b.submit([Order("000000.SZ", "buy", D[0], value=50_000)])
        b.begin_day(md, 1)
        b.execute_pending(md, 1)
        assert "000000.SZ" not in b.positions
        assert len(b.pending) == 1
        assert b.pending[0].block_reason == "sealed_board"

    def test_no_matrix_falls_back_to_binary(self):
        md = make_md([[10.0], [11.0], [11.5]], [[10.0], [11.0], [11.6]],
                     up=[[11.0], [11.0], [12.1]])
        b = make_broker()  # board_open is None
        b.begin_day(md, 0)
        b.submit([Order("000000.SZ", "buy", D[0], value=50_000)])
        b.begin_day(md, 1)
        b.execute_pending(md, 1)
        assert "000000.SZ" not in b.positions

    def test_expired_order_records_foregone_return(self):
        # sealed on days 1-2, order ttl runs out on day 2; close_ffill day2 =
        # 12.0 vs block price 11.0 -> foregone +9.09%
        md = make_md([[10.0], [11.0], [11.9]], [[10.0], [11.0], [12.0]],
                     up=[[11.0], [11.0], [11.9]])
        b = make_broker()
        b.board_open = np.array([[np.nan], [0.0], [0.0]])
        b.begin_day(md, 0)
        b.submit([Order("000000.SZ", "buy", D[0], value=50_000, ttl=2)])
        b.begin_day(md, 1)
        b.execute_pending(md, 1)
        b.begin_day(md, 2)
        b.execute_pending(md, 2)
        assert not b.pending
        assert len(b.nonexec) == 1
        rec = b.nonexec[0]
        assert rec["reason"] == "sealed_board"
        assert rec["foregone_ret"] == pytest.approx(12.0 / 11.0 - 1.0)

    def test_sell_fills_at_down_limit_when_board_breaks(self):
        md = make_md([[10.0], [9.0], [9.5]], [[10.0], [9.0], [9.5]],
                     dn=[[9.0], [9.0], [8.1]])
        b = make_broker()
        b.board_open = np.array([[np.nan], [1.0], [np.nan]])
        b.begin_day(md, 0)
        b.submit([Order("000000.SZ", "buy", D[0], value=50_000)])
        # hand-fill via day 0? buy would fill day1 at down-limit open... simpler:
        # seed the position directly
        b.pending.clear()
        from stock5.backtest.broker_sim import Position
        b.positions["000000.SZ"] = Position("000000.SZ", 1000, 1000, 10.0, D[0])
        b.submit([Order("000000.SZ", "sell", D[0], qty=1000)])
        b.begin_day(md, 1)
        b.execute_pending(md, 1)
        assert "000000.SZ" not in b.positions
        assert b.trades[-1].price == pytest.approx(9.0)


class TestAdvCap:
    def test_buy_capped_at_adv_share(self):
        # ADV = 100 (thousand CNY) = 100_000 CNY; cap 5% -> 5_000 CNY -> 4 lots @10
        md = make_md([[10.0], [10.0], [10.0]], [[10.0], [10.0], [10.0]])
        md.amount[:] = 100.0
        b = make_broker(cash=500_000)
        b.adv_cap_pct = 0.05
        b.begin_day(md, 0)
        b.submit([Order("000000.SZ", "buy", D[0], value=50_000)])
        b.begin_day(md, 1)
        b.execute_pending(md, 1)
        assert b.positions["000000.SZ"].qty == 500  # 5_000 CNY // (100 shares * 10) = 5 lots
