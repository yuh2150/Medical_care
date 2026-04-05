# MinIO Policies (Sample)

This folder contains sample IAM-style MinIO policies for separating ML and RAG access by object prefix.

## Files
- `ml-policy.json`: allows access only to ML prefixes (`ml/*`, `artifacts/*`, `${S3_PREFIX}/*`)
- `rag-policy.json`: allows access only to RAG prefixes (`rag/*`, `${RAG_MINIO_PREFIX}/*`)

## Notes
- Replace `${S3_BUCKET}`, `${S3_PREFIX}`, `${RAG_MINIO_PREFIX}` with concrete values in your deployment pipeline.
- For stronger isolation, use separate service accounts and attach only one policy per workload.
- Prefer immutable object versioning on document prefixes used by RAG update/reindex workflows.
