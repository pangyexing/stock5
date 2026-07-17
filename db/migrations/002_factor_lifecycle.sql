-- Factor lifecycle: multi-horizon acceptance + decay-based retirement

ALTER TABLE q5_factor_meta ADD COLUMN IF NOT EXISTS accepted_horizon TEXT;      -- '10' | '20' | '10,20'
ALTER TABLE q5_factor_meta ADD COLUMN IF NOT EXISTS consec_fail INT NOT NULL DEFAULT 0;
ALTER TABLE q5_factor_meta ADD COLUMN IF NOT EXISTS last_fail_date DATE;

COMMENT ON COLUMN q5_factor_meta.status IS 'candidate | accepted | redundant | retired';
