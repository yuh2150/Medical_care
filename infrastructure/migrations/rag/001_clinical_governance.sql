-- Apply through the deployment migration runner before deploying this release.
-- SQLite adapter tests create the schema from SQLAlchemy metadata instead.
ALTER TABLE rag_documents
    ADD COLUMN IF NOT EXISTS governance_json TEXT NOT NULL DEFAULT '{}';
