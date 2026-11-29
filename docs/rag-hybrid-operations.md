# Canonical RAG retrieval operations

The supported runtime is `medical_ai.rag`. `medical_ai.rag.legacy` remains
unwired compatibility code and must not be used for new ingestion or serving.

Dense-only mode (the default) requires Qdrant, PostgreSQL, and S3/MinIO only:

```powershell
$env:RAG_RETRIEVAL_MODE = "dense"
$env:RAG_BM25_ENABLED = "false"
$env:RAG_RERANKER_ENABLED = "false"
uv run uvicorn medical_ai.bootstrap.api:create_app --factory
```

Hybrid mode additionally requires an OpenSearch index populated with the same
logical `chunk_id` values as Qdrant. Start the optional service with:

```powershell
docker compose -f infrastructure/compose/opensearch.yaml --profile hybrid-rag up -d
$env:RAG_RETRIEVAL_MODE = "hybrid"
$env:RAG_BM25_ENABLED = "true"
$env:OPENSEARCH_URL = "http://localhost:9200"
uv run uvicorn medical_ai.bootstrap.api:create_app --factory
```

`OpenSearchBm25Retriever.bootstrap()` creates the conservative BM25 mapping and
`upsert()` is idempotent by `chunk_id`; deployment workers should invoke those
methods from the existing Celery indexing workflow after the canonical metadata
transaction commits. A durable outbox/reindex command is intentionally not
claimed here because the current repository has no chunk-list/query or job-outbox
contract for safely replaying all canonical chunks.

Hybrid trace stages are: normalized lexical query + optional dense rewrite,
parallel Qdrant/OpenSearch retrieval, rank-based RRF, optional CrossEncoder,
relevance gate, context builder, OpenAI-compatible LLM, and citation mapping.

## Clinical governance migration

Apply `infrastructure/migrations/rag/001_clinical_governance.sql` through the
normal database migration process. New ingestion assigns `PASS`,
`REVIEW_REQUIRED`, or `REJECTED` based on the deterministic quality gate.
Only `PASS` chunks are eligible for Qdrant/OpenSearch clinical retrieval.
