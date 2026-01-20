
CREATE SCHEMA IF NOT EXISTS experiments;

CREATE TABLE IF NOT EXISTS experiments.runs (
  run_id        UUID PRIMARY KEY,
  model_name    TEXT NOT NULL,
  started_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  finished_at   TIMESTAMPTZ,
  status        TEXT NOT NULL DEFAULT 'running',
  params        JSONB NOT NULL,
  data_source   TEXT NOT NULL,
  notes         TEXT
);

CREATE TABLE IF NOT EXISTS experiments.metrics (
  metric_id   BIGSERIAL PRIMARY KEY,
  run_id      UUID NOT NULL REFERENCES experiments.runs(run_id) ON DELETE CASCADE,
  epoch       INT,
  split       TEXT NOT NULL,
  loss        NUMERIC(12,6),
  accuracy    NUMERIC(12,6),
  f1_macro    NUMERIC(12,6),
  logged_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_metrics_run ON experiments.metrics(run_id);
