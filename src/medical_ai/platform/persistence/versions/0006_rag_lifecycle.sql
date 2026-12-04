ALTER TABLE rag_ingestions ADD COLUMN promotion_mode VARCHAR(16) NOT NULL DEFAULT 'auto';
ALTER TABLE rag_ingestions ADD COLUMN identity_kind VARCHAR(16) NOT NULL DEFAULT 'source';
ALTER TABLE rag_ingestions ADD COLUMN parent_document_id VARCHAR(36);
ALTER TABLE rag_ingestions ADD COLUMN expected_revision INTEGER;

CREATE TABLE IF NOT EXISTS rag_retirements (
    document_id VARCHAR(36) PRIMARY KEY REFERENCES rag_documents(document_id),
    tenant_id VARCHAR(64) NOT NULL,
    retired_at TIMESTAMP NOT NULL,
    actor_id VARCHAR(255) NOT NULL,
    reason_code VARCHAR(64) NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_rag_retirements_tenant ON rag_retirements (tenant_id);

CREATE TABLE IF NOT EXISTS rag_lifecycle_audit (
    audit_id VARCHAR(36) PRIMARY KEY,
    tenant_id VARCHAR(64) NOT NULL,
    document_id VARCHAR(36) NOT NULL,
    action VARCHAR(32) NOT NULL,
    actor_id VARCHAR(255) NOT NULL,
    occurred_at TIMESTAMP NOT NULL,
    detail_code VARCHAR(64) NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_rag_lifecycle_audit_document ON rag_lifecycle_audit (tenant_id, document_id, occurred_at);
