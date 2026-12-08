CREATE TABLE IF NOT EXISTS kg_assertions (
  tenant_id VARCHAR(128) NOT NULL, assertion_id VARCHAR(64) NOT NULL,
  document_id VARCHAR(64) NOT NULL, payload JSON NOT NULL,
  revision INTEGER NOT NULL DEFAULT 0, retired BOOLEAN NOT NULL DEFAULT FALSE,
  PRIMARY KEY (tenant_id, assertion_id)
);
CREATE INDEX IF NOT EXISTS ix_kg_assertions_document_id ON kg_assertions(document_id);
CREATE TABLE IF NOT EXISTS kg_assertion_audit (
  id SERIAL PRIMARY KEY, tenant_id VARCHAR(128) NOT NULL,
  assertion_id VARCHAR(64) NOT NULL, actor_id VARCHAR(128) NOT NULL,
  action VARCHAR(32) NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS kg_projection_outbox (
  id SERIAL PRIMARY KEY, tenant_id VARCHAR(128) NOT NULL,
  document_id VARCHAR(64) NOT NULL, action VARCHAR(32) NOT NULL,
  delivered BOOLEAN NOT NULL DEFAULT FALSE, attempts INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS kg_snapshots (
  tenant_id VARCHAR(128) NOT NULL, snapshot_id VARCHAR(128) NOT NULL,
  lane VARCHAR(32) NOT NULL, payload JSON NOT NULL, members JSON NOT NULL,
  PRIMARY KEY (tenant_id, snapshot_id, lane)
);
