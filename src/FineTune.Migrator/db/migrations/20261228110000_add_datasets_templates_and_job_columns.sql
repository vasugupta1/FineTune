-- migrate:up
CREATE TABLE datasets (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name TEXT NOT NULL,
    version TEXT NOT NULL DEFAULT 'v1',
    description TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_datasets_name_version UNIQUE (name, version)
);

CREATE TABLE dataset_examples (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    dataset_id UUID NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    split TEXT NOT NULL,
    ordinal INT NOT NULL,
    messages JSONB NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT chk_dataset_examples_split
        CHECK (split IN ('train', 'validation', 'test')),
    CONSTRAINT chk_dataset_examples_messages_array
        CHECK (jsonb_typeof(messages) = 'array'),
    CONSTRAINT chk_dataset_examples_metadata_object
        CHECK (jsonb_typeof(metadata) = 'object'),
    CONSTRAINT uq_dataset_examples_split_ordinal
        UNIQUE (dataset_id, split, ordinal)
);

CREATE TABLE model_templates (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    base_model TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'huggingface',
    source_revision TEXT,
    chat_template TEXT NOT NULL,
    tokenizer_config JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_model_templates_base_model UNIQUE (base_model),
    CONSTRAINT chk_model_templates_source
        CHECK (source IN ('huggingface', 'custom')),
    CONSTRAINT chk_model_templates_tokenizer_config_object
        CHECK (jsonb_typeof(tokenizer_config) = 'object')
);

-- Clear any pre-migration test rows lacking dataset_id/template_id FKs
DELETE FROM finetune_jobs;

ALTER TABLE finetune_jobs
    DROP COLUMN dataset_path,
    ADD COLUMN dataset_id UUID NOT NULL REFERENCES datasets(id) ON DELETE RESTRICT,
    ADD COLUMN template_id UUID NOT NULL REFERENCES model_templates(id) ON DELETE RESTRICT,
    ADD COLUMN adapter_path TEXT,
    ADD COLUMN metrics JSONB NOT NULL DEFAULT '{}'::jsonb,
    ADD COLUMN worker_id TEXT,
    ADD COLUMN heartbeat_at TIMESTAMPTZ,
    ADD COLUMN error_message TEXT,
    ADD COLUMN started_at TIMESTAMPTZ,
    ADD COLUMN completed_at TIMESTAMPTZ,
    ADD CONSTRAINT chk_finetune_jobs_status
        CHECK (status IN ('queued', 'running', 'ready_for_eval', 'evaluating', 'completed', 'failed', 'cancelled')),
    ADD CONSTRAINT chk_finetune_jobs_hyperparameters_object
        CHECK (jsonb_typeof(hyperparameters) = 'object'),
    ADD CONSTRAINT chk_finetune_jobs_metrics_object
        CHECK (jsonb_typeof(metrics) = 'object');

CREATE INDEX idx_finetune_jobs_queued_fifo
    ON finetune_jobs (created_at ASC)
    WHERE status = 'queued';

CREATE INDEX idx_finetune_jobs_dataset_id
    ON finetune_jobs (dataset_id);

CREATE INDEX idx_finetune_jobs_template_id
    ON finetune_jobs (template_id);

CREATE TABLE finetune_job_metrics (
    job_id UUID NOT NULL REFERENCES finetune_jobs(id) ON DELETE CASCADE,
    step INT NOT NULL,
    epoch DOUBLE PRECISION,
    train_loss DOUBLE PRECISION,
    eval_loss DOUBLE PRECISION,
    learning_rate DOUBLE PRECISION,
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (job_id, step)
);

-- migrate:down
DROP TABLE IF EXISTS finetune_job_metrics;

DROP INDEX IF EXISTS idx_finetune_jobs_template_id;
DROP INDEX IF EXISTS idx_finetune_jobs_dataset_id;
DROP INDEX IF EXISTS idx_finetune_jobs_queued_fifo;

DELETE FROM finetune_jobs;

ALTER TABLE finetune_jobs
    DROP CONSTRAINT IF EXISTS chk_finetune_jobs_metrics_object,
    DROP CONSTRAINT IF EXISTS chk_finetune_jobs_hyperparameters_object,
    DROP CONSTRAINT IF EXISTS chk_finetune_jobs_status,
    DROP COLUMN IF EXISTS completed_at,
    DROP COLUMN IF EXISTS started_at,
    DROP COLUMN IF EXISTS error_message,
    DROP COLUMN IF EXISTS heartbeat_at,
    DROP COLUMN IF EXISTS worker_id,
    DROP COLUMN IF EXISTS metrics,
    DROP COLUMN IF EXISTS adapter_path,
    DROP COLUMN IF EXISTS template_id,
    DROP COLUMN IF EXISTS dataset_id,
    ADD COLUMN dataset_path TEXT NOT NULL DEFAULT '';

DROP TABLE IF EXISTS model_templates;
DROP TABLE IF EXISTS dataset_examples;
DROP TABLE IF EXISTS datasets;
