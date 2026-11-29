CREATE TABLE IF NOT EXISTS inference_jobs (
    job_id VARCHAR(64) PRIMARY KEY,
    status VARCHAR(32) NOT NULL,
    input_uri TEXT NOT NULL,
    predictions TEXT,
    report_uri TEXT,
    error_message TEXT,
    created_at TIMESTAMP NOT NULL,
    updated_at TIMESTAMP NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_inference_jobs_status ON inference_jobs (status);

CREATE TABLE IF NOT EXISTS rag_documents (
    document_id VARCHAR(36) PRIMARY KEY,
    tenant_id VARCHAR(64) NOT NULL,
    source_name VARCHAR(512) NOT NULL,
    source_hash VARCHAR(64) NOT NULL,
    raw_uri TEXT NOT NULL,
    normalized_uri TEXT NOT NULL,
    parser_name VARCHAR(64) NOT NULL,
    parser_version VARCHAR(128) NOT NULL,
    embedding_model VARCHAR(256) NOT NULL,
    chunker_version VARCHAR(128) NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_rag_documents_tenant_id ON rag_documents (tenant_id);
CREATE INDEX IF NOT EXISTS ix_rag_documents_source_hash ON rag_documents (source_hash);

CREATE TABLE IF NOT EXISTS rag_chunks (
    chunk_id VARCHAR(36) PRIMARY KEY,
    document_id VARCHAR(36) NOT NULL,
    tenant_id VARCHAR(64) NOT NULL,
    text TEXT NOT NULL,
    start_offset INTEGER NOT NULL,
    end_offset INTEGER NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS ix_rag_chunks_document_id ON rag_chunks (document_id);
CREATE INDEX IF NOT EXISTS ix_rag_chunks_tenant_id ON rag_chunks (tenant_id);
