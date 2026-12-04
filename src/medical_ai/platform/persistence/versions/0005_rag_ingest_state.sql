CREATE TABLE IF NOT EXISTS rag_sources (
    tenant_id VARCHAR(64) NOT NULL,
    source_name VARCHAR(512) NOT NULL,
    current_document_id VARCHAR(36),
    revision INTEGER NOT NULL DEFAULT 0 CHECK (revision >= 0),
    PRIMARY KEY (tenant_id, source_name)
);

CREATE TABLE IF NOT EXISTS rag_ingestions (
    document_id VARCHAR(36) PRIMARY KEY,
    tenant_id VARCHAR(64) NOT NULL,
    source_name VARCHAR(512) NOT NULL,
    source_hash VARCHAR(64) NOT NULL,
    pipeline_version VARCHAR(64) NOT NULL,
    expected_current_id VARCHAR(36),
    status VARCHAR(16) NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'processing', 'indexed', 'failed')),
    attempt_count INTEGER NOT NULL DEFAULT 0 CHECK (attempt_count BETWEEN 0 AND 3),
    run_token VARCHAR(64),
    lease_expires_at TIMESTAMP,
    raw_uri TEXT,
    normalized_uri TEXT,
    expected_chunks INTEGER,
    error_code VARCHAR(64),
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS ix_rag_ingestions_tenant_status ON rag_ingestions (tenant_id, status);
CREATE INDEX IF NOT EXISTS ix_rag_ingestions_source ON rag_ingestions (tenant_id, source_name, source_hash);
