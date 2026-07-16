"""FeaturePanel: aligned base-feature matrices (n_dates x n_codes), built once
and shared by all factors and the mining module.

Units are normalized here so factor formulas never worry about them:
  - amounts in 万元 (10k CNY): `amount` (from daily, /10), moneyflow fields (native)
  - market caps in 万元 (native daily_basic)
  - vwap in CNY/share
Point-in-time fundamentals: `pit(field)` maps ann_date -> next trading day,
ignores stale restatements (end_date must not regress), forward-fills."""

from __future__ import annotations

import bisect
import datetime as dt
from functools import cached_property

import numpy as np
import polars as pl
from loguru import logger

from stock5.data import calendar
from stock5.data.sync import scan_table
from stock5.data.universe import build_tradable_mask
from stock5.config import get_base_config


class FeaturePanel:
    def __init__(self, start: dt.date, end: dt.date):
        self.dates: list[dt.date] = calendar.trading_days(start, end)
        d0, d1 = self.dates[0], self.dates[-1]
        daily = scan_table("daily").filter(pl.col("trade_date").is_between(d0, d1)).collect()
        self.codes: list[str] = sorted(daily["ts_code"].unique().to_list())
        self.date_pos = {d: i for i, d in enumerate(self.dates)}
        self.code_pos = {c: i for i, c in enumerate(self.codes)}
        self._daily = daily
        self._cache: dict[str, np.ndarray] = {}
        logger.info(f"FeaturePanel {d0} → {d1}: {len(self.dates)} days x {len(self.codes)} codes")

    # ---------- generic pivot helpers ----------

    def _pivot(self, df: pl.DataFrame, value: str, date_col: str = "trade_date") -> np.ndarray:
        wide = (
            df.select(date_col, "ts_code", value)
            .pivot(on="ts_code", index=date_col, values=value)
            .sort(date_col)
        )
        grid = pl.DataFrame({date_col: self.dates}).join(wide, on=date_col, how="left")
        missing = [c for c in self.codes if c not in grid.columns]
        if missing:
            grid = grid.with_columns([pl.lit(None, dtype=pl.Float64).alias(c) for c in missing])
        return grid.select(self.codes).to_numpy().astype(np.float64)

    def _table_field(self, table: str, field: str, expr: pl.Expr | None = None) -> np.ndarray:
        lf = scan_table(table).filter(
            pl.col("trade_date").is_between(self.dates[0], self.dates[-1])
        )
        if expr is not None:
            lf = lf.with_columns(expr.alias(field))
        return self._pivot(lf.select("trade_date", "ts_code", field).collect(), field)

    # ---------- main accessor ----------

    def matrix(self, name: str) -> np.ndarray:
        if name not in self._cache:
            builder = getattr(self, f"_build_{name}", None)
            if builder is not None:
                self._cache[name] = builder()
            elif name in _DAILY_FIELDS:
                self._cache[name] = self._pivot(self._daily, name)
            elif name in _DAILY_BASIC_FIELDS:
                self._cache[name] = self._table_field("daily_basic", name)
            elif name in _MONEYFLOW_FIELDS:
                self._cache[name] = self._table_field("moneyflow", name)
            elif name in _CYQ_FIELDS:
                self._cache[name] = self._table_field("cyq_perf", name)
            else:
                raise KeyError(f"unknown panel field: {name}")
        return self._cache[name]

    # ---------- derived fields ----------

    def _build_amount(self) -> np.ndarray:  # 万元
        return self._pivot(self._daily, "amount") / 10.0

    def _build_adj(self) -> np.ndarray:
        lf = scan_table("adj_factor").filter(
            pl.col("trade_date").is_between(self.dates[0], self.dates[-1])
        )
        return self._pivot(lf.collect(), "adj_factor")

    def _build_close_hfq(self) -> np.ndarray:
        return self.matrix("close") * self.matrix("adj")

    def _build_open_hfq(self) -> np.ndarray:
        return self.matrix("open") * self.matrix("adj")

    def _build_high_hfq(self) -> np.ndarray:
        return self.matrix("high") * self.matrix("adj")

    def _build_low_hfq(self) -> np.ndarray:
        return self.matrix("low") * self.matrix("adj")

    def _build_ret_1(self) -> np.ndarray:
        hfq = self.matrix("close_hfq")
        out = np.full_like(hfq, np.nan)
        with np.errstate(all="ignore"):
            out[1:] = hfq[1:] / hfq[:-1] - 1.0
        return out

    def _build_ret_overnight(self) -> np.ndarray:
        o, c = self.matrix("open_hfq"), self.matrix("close_hfq")
        out = np.full_like(o, np.nan)
        with np.errstate(all="ignore"):
            out[1:] = o[1:] / c[:-1] - 1.0
        return out

    def _build_ret_intraday(self) -> np.ndarray:
        with np.errstate(all="ignore"):
            return self.matrix("close") / self.matrix("open") - 1.0

    def _build_vwap(self) -> np.ndarray:  # CNY per share: amount(千元)*1000 / (vol(手)*100)
        with np.errstate(all="ignore"):
            return self._pivot(self._daily, "amount") * 10.0 / self._pivot(self._daily, "vol")

    def _build_mf_lg_net(self) -> np.ndarray:  # large + extra-large net inflow, 万元
        mf = scan_table("moneyflow").filter(
            pl.col("trade_date").is_between(self.dates[0], self.dates[-1])
        ).with_columns(
            mf_lg_net=(
                pl.col("buy_lg_amount") + pl.col("buy_elg_amount")
                - pl.col("sell_lg_amount") - pl.col("sell_elg_amount")
            )
        ).select("trade_date", "ts_code", "mf_lg_net").collect()
        return self._pivot(mf, "mf_lg_net")

    def _build_mf_sm_net(self) -> np.ndarray:
        mf = scan_table("moneyflow").filter(
            pl.col("trade_date").is_between(self.dates[0], self.dates[-1])
        ).with_columns(
            mf_sm_net=(pl.col("buy_sm_amount") - pl.col("sell_sm_amount"))
        ).select("trade_date", "ts_code", "mf_sm_net").collect()
        return self._pivot(mf, "mf_sm_net")

    def _build_hk_ratio(self) -> np.ndarray:
        lf = scan_table("hk_hold").filter(
            pl.col("trade_date").is_between(self.dates[0], self.dates[-1])
        ).select("trade_date", "ts_code", "ratio").collect()
        m = self._pivot(lf, "ratio")
        # eligible-but-unheld and ineligible both -> 0 (no northbound presence)
        traded = ~np.isnan(self.matrix("close"))
        return np.where(traded & np.isnan(m), 0.0, m)

    def _build_up_limit(self) -> np.ndarray:
        m = self._table_field("stk_limit", "up_limit")
        fallback = np.round(self.matrix("pre_close") * 1.10, 2)
        return np.where(np.isnan(m), fallback, m)

    def _build_down_limit(self) -> np.ndarray:
        m = self._table_field("stk_limit", "down_limit")
        fallback = np.round(self.matrix("pre_close") * 0.90, 2)
        return np.where(np.isnan(m), fallback, m)

    def _build_limit_up_flag(self) -> np.ndarray:
        with np.errstate(all="ignore"):
            return (self.matrix("close") >= self.matrix("up_limit") - 0.001).astype(np.float64)

    def _build_tradable(self) -> np.ndarray:
        cfg = get_base_config()
        return build_tradable_mask(
            codes=self.codes, close=self.matrix("close"), amount=self._pivot(self._daily, "amount"),
            up_limit=self.matrix("up_limit"), pre_close=self.matrix("pre_close"),
            cfg=cfg.universe,
        ).astype(np.float64)

    # ---------- benchmark series ----------

    def bench_ret(self, index_code: str = "000300.SH") -> np.ndarray:
        key = f"_bench_{index_code}"
        if key not in self._cache:
            idx = (
                scan_table("index_daily")
                .filter(pl.col("ts_code") == index_code,
                        pl.col("trade_date").is_between(self.dates[0], self.dates[-1]))
                .select("trade_date", "close")
                .sort("trade_date")
                .collect()
            )
            grid = pl.DataFrame({"trade_date": self.dates}).join(idx, on="trade_date", how="left")
            close = grid["close"].to_numpy().astype(np.float64)
            ret = np.full(len(close), np.nan)
            with np.errstate(all="ignore"):
                ret[1:] = close[1:] / close[:-1] - 1.0
            self._cache[key] = ret
        return self._cache[key]

    # ---------- static vectors ----------

    @cached_property
    def industry(self) -> np.ndarray:
        basic = scan_table("stock_basic").select("ts_code", "industry").collect()
        m = dict(zip(basic["ts_code"].to_list(), basic["industry"].to_list()))
        return np.array([m.get(c) or "未知" for c in self.codes], dtype=object)

    # ---------- point-in-time fundamentals ----------

    def pit(
        self,
        field: str,
        table: str = "fina_indicator",
        lag_days: int = 1,
        ann_col: str = "ann_date",
        period_col: str = "end_date",
    ) -> np.ndarray:
        key = f"_pit_{table}_{field}"
        if key in self._cache:
            return self._cache[key]
        schema = scan_table(table).collect_schema()
        if period_col not in schema:
            period_col = ann_col
        rows = (
            scan_table(table)
            .filter(pl.col(ann_col).is_not_null())
            .select(
                "ts_code",
                pl.col(ann_col).alias("ann_date"),
                pl.col(period_col).alias("end_date"),
                pl.col(field).cast(pl.Float64),
            )
            .drop_nulls(field)
            .sort("ts_code", "ann_date", "end_date")
            .collect()
        )
        # ignore announcements that report an older period than already known
        rows = rows.with_columns(
            cum_end=pl.col("end_date").cum_max().over("ts_code")
        ).filter(pl.col("end_date") == pl.col("cum_end"))
        # effective from the lag_days-th trading day strictly after ann_date
        all_days = self.dates
        ann = rows["ann_date"].to_list()
        eff = []
        for a in ann:
            i = bisect.bisect_right(all_days, a) + (lag_days - 1)
            eff.append(all_days[i] if i < len(all_days) else None)
        rows = rows.with_columns(pl.Series("eff_date", eff, dtype=pl.Date)).drop_nulls("eff_date")
        rows = rows.unique(subset=["ts_code", "eff_date"], keep="last")

        m = self._pivot(rows.select("eff_date", "ts_code", field), field, date_col="eff_date")
        # forward-fill announcements down the date axis
        mask = np.isnan(m)
        idx = np.where(mask, 0, np.arange(m.shape[0])[:, None])
        np.maximum.accumulate(idx, axis=0, out=idx)
        filled = m[idx, np.arange(m.shape[1])[None, :]]
        filled[np.maximum.accumulate(~mask, axis=0) == 0] = np.nan
        self._cache[key] = filled
        return filled


_DAILY_FIELDS = {"open", "high", "low", "close", "pre_close", "vol"}
_DAILY_BASIC_FIELDS = {
    "turnover_rate", "turnover_rate_f", "volume_ratio", "pe", "pe_ttm", "pb",
    "ps", "ps_ttm", "dv_ratio", "dv_ttm", "total_share", "float_share",
    "free_share", "total_mv", "circ_mv",
}
_MONEYFLOW_FIELDS = {"net_mf_amount", "buy_elg_amount", "sell_elg_amount"}
_CYQ_FIELDS = {
    "his_low", "his_high", "cost_5pct", "cost_15pct", "cost_50pct", "cost_85pct",
    "cost_95pct", "weight_avg", "winner_rate",
}
