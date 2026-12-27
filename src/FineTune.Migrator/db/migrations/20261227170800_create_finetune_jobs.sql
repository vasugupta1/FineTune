-- migrate:up
CREATE TABLE IF NOT EXISTS finetune_jobs (
    id UUID PRIMARY KEY,
    status TEXT NOT NULL DEFAULT 'queued',
    base_model TEXT NOT NULL,
    dataset_path TEXT NOT NULL,
    output_dir TEXT NOT NULL,
    hyperparameters JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_finetune_jobs_status_created_at
    ON finetune_jobs (status, created_at);

-- migrate:down
DROP INDEX IF EXISTS idx_finetune_jobs_status_created_at;
DROP TABLE IF EXISTS finetune_jobs;
