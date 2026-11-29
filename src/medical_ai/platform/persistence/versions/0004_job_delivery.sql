ALTER TABLE inference_jobs ADD COLUMN idempotency_hash VARCHAR(64);
ALTER TABLE inference_jobs ADD COLUMN request_hash VARCHAR(64);
ALTER TABLE inference_jobs ADD COLUMN attempt_count INTEGER NOT NULL DEFAULT 0;
ALTER TABLE inference_jobs ADD COLUMN run_token VARCHAR(64);
ALTER TABLE inference_jobs ADD COLUMN lease_expires_at TIMESTAMP;
CREATE UNIQUE INDEX IF NOT EXISTS ux_inference_jobs_idempotency_hash ON inference_jobs (idempotency_hash);

CREATE TABLE IF NOT EXISTS inference_job_outbox (
    job_id VARCHAR(64) PRIMARY KEY REFERENCES inference_jobs(job_id),
    state VARCHAR(16) NOT NULL DEFAULT 'pending',
    publish_attempts INTEGER NOT NULL DEFAULT 0,
    next_attempt_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    lease_until TIMESTAMP,
    dispatch_token VARCHAR(64),
    dispatched_at TIMESTAMP
);
CREATE INDEX IF NOT EXISTS ix_inference_job_outbox_due ON inference_job_outbox (state, next_attempt_at);
