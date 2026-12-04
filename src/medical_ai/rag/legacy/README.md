# Deprecated RAG implementation

This directory preserves the pre-Phase-2 Chroma, JSON metadata, MiniLM, and
standalone API implementation solely for controlled data migration reference.
It is not imported by the FastAPI API, Airflow DAG, or composition root.

Do not add new runtime dependencies here. Remove it after production data has
been migrated and a rollback retention period has elapsed.
