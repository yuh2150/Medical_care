-- Additive tombstones for Admin uploads that may not have an indexed document.
-- Existing rag_retirements retains its FK and its version retirement semantics.
CREATE TABLE IF NOT EXISTS rag_managed_deletions (
    document_id VARCHAR(36) PRIMARY KEY,
    tenant_id VARCHAR(64) NOT NULL,
    deleted_at TIMESTAMP NOT NULL,
    actor_id VARCHAR(255) NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_rag_managed_deletions_tenant_id
    ON rag_managed_deletions (tenant_id);
