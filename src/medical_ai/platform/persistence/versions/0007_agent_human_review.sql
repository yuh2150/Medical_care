CREATE TABLE IF NOT EXISTS agent_human_reviews (
    review_id VARCHAR(36) PRIMARY KEY,
    thread_id VARCHAR(36) NOT NULL UNIQUE,
    tenant_id VARCHAR(64) NOT NULL,
    subject_id VARCHAR(255) NOT NULL,
    request_id VARCHAR(64) NOT NULL,
    request_hash VARCHAR(64) NOT NULL,
    evidence_digest VARCHAR(64) NOT NULL,
    evidence_json TEXT NOT NULL,
    required_role VARCHAR(64) NOT NULL,
    required_scope VARCHAR(64) NOT NULL,
    assigned_reviewer_id VARCHAR(255),
    status VARCHAR(32) NOT NULL,
    revision INTEGER NOT NULL,
    token_hash VARCHAR(64) NOT NULL,
    token_expires_at TIMESTAMP NOT NULL,
    token_consumed_at TIMESTAMP,
    decision_actor_id VARCHAR(255),
    reason_code VARCHAR(128),
    policy_version VARCHAR(64) NOT NULL,
    created_at TIMESTAMP NOT NULL,
    updated_at TIMESTAMP NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_agent_human_reviews_tenant ON agent_human_reviews (tenant_id);
CREATE INDEX IF NOT EXISTS ix_agent_human_reviews_status ON agent_human_reviews (status);

CREATE TABLE IF NOT EXISTS agent_human_review_audit (
    audit_id VARCHAR(36) PRIMARY KEY,
    review_id VARCHAR(36) NOT NULL,
    tenant_id VARCHAR(64) NOT NULL,
    actor_id VARCHAR(255) NOT NULL,
    transition VARCHAR(64) NOT NULL,
    reason_code VARCHAR(128) NOT NULL,
    policy_version VARCHAR(64) NOT NULL,
    occurred_at TIMESTAMP NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_agent_human_review_audit_review ON agent_human_review_audit (review_id);
CREATE INDEX IF NOT EXISTS ix_agent_human_review_audit_tenant ON agent_human_review_audit (tenant_id);
