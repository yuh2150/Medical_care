ALTER TABLE inference_jobs ADD COLUMN tenant_id VARCHAR(64);
ALTER TABLE inference_jobs ADD COLUMN owner_id VARCHAR(255);
CREATE INDEX IF NOT EXISTS ix_inference_jobs_tenant_id ON inference_jobs (tenant_id);
CREATE INDEX IF NOT EXISTS ix_inference_jobs_owner_id ON inference_jobs (owner_id);
