-- AI-02: version-scoped, append-only governance decisions.
-- Existing governance_json rows are intentionally not backfilled: legacy
-- documents remain fail-closed until explicitly submitted and approved.
CREATE TABLE IF NOT EXISTS rag_governance_audit (
    audit_id VARCHAR(36) PRIMARY KEY,
    tenant_id VARCHAR(64) NOT NULL,
    document_id VARCHAR(36) NOT NULL,
    document_version VARCHAR(64) NOT NULL,
    action VARCHAR(32) NOT NULL,
    actor_id VARCHAR(255) NOT NULL,
    reason_code VARCHAR(128) NOT NULL,
    policy_version VARCHAR(64) NOT NULL,
    from_status VARCHAR(32) NOT NULL,
    to_status VARCHAR(32) NOT NULL,
    revision INTEGER NOT NULL,
    occurred_at TIMESTAMP NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_rag_governance_audit_tenant
    ON rag_governance_audit (tenant_id);
CREATE INDEX IF NOT EXISTS ix_rag_governance_audit_document
    ON rag_governance_audit (document_id);
