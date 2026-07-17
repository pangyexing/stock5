# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

stock5 is an A-share quantitative trading system for an individual investor (~250k CNY, no
short selling, T+1): factor zoo → LightGBM walk-forward ranking → multi-strategy ensemble
(core weekly rotation + satellites) gated by a market-regime model → A-share-accurate
backtests → daily Chinese signal emails (manual execution). Reports/emails are Chinese;
code/comments English.

## Environment & Commands

Conda env `stock5` (Python 3.14). Always invoke tools through the env's absolute path —
cron does the same (no `conda activate`):

```bash
PY=/home/hulu/miniconda3/envs/stock5/bin
$PY/pip install -e ".[dev,fast-io,explain]"   # setup
$PY/python -m pytest tests/ -q                # all tests
$PY/python -m pytest tests/unit/test_broker_sim.py -q   # single file
$PY/stock5 sync [--full] [--only daily]       # Postgres → data/lake parquet
$PY/stock5 db migrate                         # apply db/migrations/*.sql (q5_* tables)
$PY/stock5 compute-factors [--only mom_60]    # factor values → data/factors/{raw,std}
$PY/stock5 eval-factor --all                  # IC evaluation + acceptance gate + dashboard
$PY/stock5 regime                             # market regime series → data/labels/regime.parquet
$PY/stock5 train                              # walk-forward LightGBM + OOS scores (production: registry + scores.parquet)
$PY/stock5 train --experiment e1_rankic_es    # configs/experiments/<name>.yaml overrides → data/labels/experiments/<name>.parquet (registry untouched)
$PY/stock5 eval-scores --scores PATH          # cross-sectional eval + paired diff vs baseline (the experiment adoption gate)
$PY/stock5 blend-scores --inputs A,B --out P  # per-date z-score blend of score sets
$PY/stock5 backtest --strategy ensemble       # full backtest → artifacts/runs/<id>/report.html
$PY/stock5 backtest --scores PATH             # backtest on an alternative score set (single-path, ±3pp/yr noise — sanity only)
$PY/stock5 daily [--dry-run]                  # live pipeline (sync→score→orders→email)
$PY/stock5 confirm-fills                      # confirm yesterday's orders interactively
$PY/stock5 refit                              # monthly: re-gate factors + retrain
```

Data: PostgreSQL `localhost:5433/stock` (creds in `.env`, never commit), Tushare-style
tables, mirrored to `data/lake/` parquet by `sync`. Legacy tables (`agent_*`, `trading_*`,
`recommend_*`) belong to an older system — do not touch. All new tables are `q5_*`.

## Architecture (src/stock5/)

- `data/` — `sync.py` (incremental Postgres→parquet with watermarks; `scan_table()` is the
  only way code reads the lake), `calendar.py` (trading days derived from index_daily
  000001.SH — there is no trade_cal table), `universe.py` (dynamic tradable mask: main
  board + ChiNext only, ST excluded via stk_limit ratio, 60-day seasoning, liquidity
  floor), `hub.py` (`MarketData` aligned numpy matrices + `MarketView` as-of truncation —
  strategies can only see rows ≤ t), `quality.py` (freshness gate — live pipeline aborts
  if daily/daily_basic/adj_factor are stale).
- `factors/` — `spec.py` (`@register_factor` registry), `base_panel.py` (`FeaturePanel`
  shared base matrices; `pit()` maps ann_date→next trading day with restatement guard —
  ALL fundamental access goes through it), `ops.py` (NaN-aware matrix operators, shared
  with future GP mining), `library/` (~100 factors in 13 category modules), `preprocess.py`
  (winsorize→industry+size neutralize→zscore), `labels.py` (fwd returns, T+1-entry
  lagged), `evaluate.py` (RankIC/quintiles + multi-horizon acceptance gate: pass at 10d
  OR 20d, zoo members grandfathered but retired when trailing-12m IC dies for 2 spaced
  evals → q5_factor_meta.status ∈ candidate/accepted/redundant/retired).
- `models/` — walk-forward monthly refits, purged (max(purge_days, horizon+1)) + embargoed
  (5d) validation, fixed LightGBM hyperparameters (do not tune per refit — overfitting
  guard), artifacts in `artifacts/models/<model_id>/`, OOS scores in
  `data/labels/scores.parquet`. `scoring.py` is the single score-composition path
  (seed-ensemble z-mean + epsilon tie-break) shared by train and live — never fork it.
  Production features are PINNED in `model.yaml features:` — gate-accepted factors do
  NOT enter the live model until they pass the experiment gate and are added to the pin
  (`dataset.resolve_features`; experiments may use `features: accepted` or `features_add`).
  Experiments: `train --experiment <name>` merges `configs/experiments/<name>.yaml`
  over `model.yaml`, writes scores + meta sidecar to `data/labels/experiments/`, and
  must never touch q5_model_registry or scores.parquet (live reads both). Judge
  experiments with `eval-scores` (paired per-date diffs, NW t-stats), not single
  backtests — top-10 backtest returns swing ±3pp/yr on benign scoring changes.
- `strategies/` — `base.py` (Strategy protocol + registry), `core_rotation.py` (weekly
  top-10 with buffer ranks: hold while rank ≤ 25), `satellites.py` (northbound / limit-up
  / earnings-drift, daily cadence, own entry-exit books), `ensemble.py` (production
  strategy: core + satellites under regime gate and RiskEngine).
- `backtest/` — `broker_sim.py` enforces A-share mechanics: T+1 sellable tracking,
  limit-up/down no-fills (one-word boards), suspensions, 100-share lots, date-aware fees
  (stamp duty switch 2023-08-28), dividends/bonus shares + NAV-continuity residual.
  Any change here must keep `tests/unit/test_broker_sim.py` green.
- `risk.py` — RiskEngine shared by backtest and live: single ≤15%, industry ≤30%,
  satellites ≤25%, stops per strategy, drawdown ladder (8/12/18% → cap 0.7/0.5/0.3),
  kill-switch at 25%.
- `regime.py` — exposure tier {0, 0.3, 0.7, 1.0} from trend/breadth/northbound/limit-up/vol
  with 2-day hysteresis. Northbound feed died mid-2024; weights auto-renormalize.
- `live/` — `daily_job.py` (cron 17:30 CST weekdays), `refit_job.py` (monthly),
  `alerts.py` (failure emails). `portfolio/tracker.py` holds the live book (q5_position
  snapshots + q5_nav_daily cash).

## Critical invariants

- **No lookahead**: strategies receive `MarketView` (rows ≤ t only); orders assert
  decision_date < fill date; fundamentals only via `FeaturePanel.pit()`; labels lag entry
  by one day. Factor/date shifts must preserve these.
- **Units**: `daily.amount` is 1000-CNY; moneyflow amounts and daily_basic market caps are
  万元 (10k CNY); `FeaturePanel` normalizes amount to 万元 — check units when adding factors.
- **Survivorship bias**: the DB lacks most delisted stocks; primary backtest window is
  2020+ and results are still optimistic — never present backtest numbers as expected returns.
- Universe excludes STAR/BSE (500k permission) — do not add 688*/.BJ codes to tradables.
