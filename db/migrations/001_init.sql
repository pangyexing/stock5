-- stock5 system tables (namespace q5_; legacy tables untouched)

CREATE TABLE IF NOT EXISTS q5_schema_version (
  version INT PRIMARY KEY,
  applied_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS q5_factor_meta (
  name TEXT PRIMARY KEY,
  category TEXT NOT NULL,
  source TEXT NOT NULL DEFAULT 'seed',           -- seed | mined
  expression TEXT,
  lookback INT,
  min_start DATE,
  description_zh TEXT,
  status TEXT NOT NULL DEFAULT 'candidate',      -- candidate | accepted | retired
  eval_metrics JSONB,
  created_at TIMESTAMPTZ DEFAULT now(),
  updated_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS q5_model_registry (
  model_id TEXT PRIMARY KEY,
  algo TEXT NOT NULL,
  train_start DATE,
  train_end DATE,
  feature_list JSONB,
  params JSONB,
  metrics JSONB,
  config_hash TEXT,
  artifact_path TEXT,
  is_active BOOL DEFAULT false,
  created_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS q5_run_log (
  run_id TEXT PRIMARY KEY,
  run_type TEXT NOT NULL,                        -- daily | weekly | refit | backtest | mine
  run_date DATE,
  git_sha TEXT,
  config_hash TEXT,
  seed INT,
  status TEXT NOT NULL DEFAULT 'running',        -- running | success | failed
  error TEXT,
  started_at TIMESTAMPTZ DEFAULT now(),
  finished_at TIMESTAMPTZ,
  detail JSONB
);

CREATE TABLE IF NOT EXISTS q5_signal (
  trade_date DATE NOT NULL,
  ts_code TEXT NOT NULL,
  model_id TEXT NOT NULL,
  score DOUBLE PRECISION,
  rank INT,
  regime_tier DOUBLE PRECISION,
  top_reasons_zh JSONB,
  run_id TEXT,
  PRIMARY KEY (trade_date, ts_code, model_id)
);

CREATE TABLE IF NOT EXISTS q5_target_portfolio (
  trade_date DATE NOT NULL,
  strategy TEXT NOT NULL,
  ts_code TEXT NOT NULL,
  weight DOUBLE PRECISION,
  reason_zh TEXT,
  run_id TEXT,
  PRIMARY KEY (trade_date, strategy, ts_code)
);

CREATE TABLE IF NOT EXISTS q5_order_suggestion (
  id BIGSERIAL PRIMARY KEY,
  trade_date DATE NOT NULL,                      -- intended execution date
  ts_code TEXT NOT NULL,
  name TEXT,
  side TEXT NOT NULL,                            -- buy | sell
  lots INT NOT NULL,
  ref_price DOUBLE PRECISION,
  limit_price_lo DOUBLE PRECISION,
  limit_price_hi DOUBLE PRECISION,
  strategy TEXT,
  reason_zh TEXT,
  status TEXT NOT NULL DEFAULT 'suggested',      -- suggested | confirmed | rejected | expired
  fill_price DOUBLE PRECISION,
  fill_qty INT,
  run_id TEXT,
  UNIQUE (trade_date, ts_code, side, strategy)
);

CREATE TABLE IF NOT EXISTS q5_position (
  as_of DATE NOT NULL,
  ts_code TEXT NOT NULL,
  strategy TEXT NOT NULL,
  qty INT NOT NULL,
  sellable_qty INT NOT NULL,
  avg_cost DOUBLE PRECISION,
  opened_on DATE,
  PRIMARY KEY (as_of, ts_code, strategy)
);

CREATE TABLE IF NOT EXISTS q5_nav_daily (
  trade_date DATE PRIMARY KEY,
  nav DOUBLE PRECISION NOT NULL,
  cash DOUBLE PRECISION,
  market_value DOUBLE PRECISION,
  exposure DOUBLE PRECISION,
  regime_tier DOUBLE PRECISION,
  bench_300 DOUBLE PRECISION,
  bench_500 DOUBLE PRECISION,
  drawdown DOUBLE PRECISION,
  run_id TEXT
);

INSERT INTO q5_schema_version (version) VALUES (1) ON CONFLICT DO NOTHING;
