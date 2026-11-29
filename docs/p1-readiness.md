# P1 readiness and environment boundaries

## PostgreSQL environments

| Environment | Database source | Intended use |
| --- | --- | --- |
| DEV | `infrastructure/compose/postgres.yaml`, port 5433 | Existing local development data; never use for staging verification by assumption. |
| TEST | `infrastructure/compose/postgres.test.yaml`, loopback port 55434, tmpfs | Disposable PostgreSQL 16 for integration tests. Run with `docker compose -f infrastructure/compose/postgres.test.yaml up -d` only when Docker is available. |
| STAGING | Separate provisioned PostgreSQL and `medicalcare-staging-runtime` Kubernetes Secret | Identify host/database and permissions explicitly before running migration tests. Never reuse the unclassified `.env` `DATABASE_URL`. |
| PRODUCTION | `medicalcare-prod-runtime` Kubernetes Secret | No migration or data change in this preparation phase. |

The P0.5 integration suite reads only `P05_POSTGRES_URL` plus `P05_DATABASE_VERIFIED=test|staging`.
It creates a unique schema, tests fresh/existing/idempotent/concurrent/rollback migration behavior and job owner persistence,
then removes only that schema. It never reads application `DATABASE_URL`. `TEST_POSTGRES_URL` remains the older RAG test input.
Before using staging, verify the target identity and permission to create isolated test schemas. Legacy jobs without verified
owner/tenant remain inaccessible; do not infer ownership from `input_uri` or backfill automatically.

## Helm and ingress

The chart is `infrastructure/helm/medicalcare-mlops`. Staging and production values set
`DATABASE_INIT_ON_STARTUP=false` and reference separate, externally provisioned runtime Secrets.
Ingress is disabled until the NGINX controller, real host and TLS Secret are known. When enabled, the chart requires
NGINX and at least `21m` for `nginx.ingress.kubernetes.io/proxy-body-size`, leaving room for a 20 MiB document and multipart framing.
The application still enforces its own 10 MiB image and 20 MiB document limits. Verify rendered manifests with
`helm lint` and `helm template`, then send over-limit requests to the actual staging ingress before marking the runtime gate PASS.
No deployment is performed by these checks.

## Ruff triage (current source tree)

After the scoped observability fix: **642** errors remain. Largest rules: `UP006` 210, `UP045` 144,
`I001` 83, `UP035` 69, `F401` 35, `TRY201` 16, `BLE001` 14, `RUF046` 10.
Largest areas: `medical_ai/ml` 266, `medical_ai/rag` 75 (72 legacy, 3 canonical), `src/entity` 73,
`medical_ai/platform` 60, `src/airflow_tasks` 26, `scripts` 23, `medical_ai/api` 21.
Treat control-flow/error-handling rules (`B012`, `BLE001`, `TRY201`, `RUF046`) as review-first;
batch the typing/import rules only after focused tests. The active P0 files are checked separately.

## P1 implementation order

1. **Celery job reliability:** address DB commit followed by broker enqueue in `api/api/inference.py`, unconditional worker updates
   in `workers/worker.py`, and missing transition/idempotency rules in `platform/persistence/sqlalchemy_jobs.py`.
   Add an outbox or recoverable dispatch state, retries with bounded backoff, duplicate-task safety and stale-job recovery.
   Acceptance: broker outage, worker crash and duplicate delivery tests leave no permanently queued or double-completed job.
2. **RAG data consistency:** `rag/application/services.py` writes S3, Qdrant and PostgreSQL sequentially without compensation.
   Add an ingest state/outbox, per-tenant reconciliation and deterministic retry. Include OpenSearch when hybrid mode is enabled.
   Acceptance: injected failure after every write converges to one consistent document version, without cross-tenant access.
3. **RAG lifecycle:** implement the `501` update/delete/reindex/sync-check routes in `api/api/rag.py` through explicit ports.
   Add versioning, review state, tenant-scoped deletion and index cleanup; keep request/response contracts where possible.
   Acceptance: lifecycle integration tests cover PostgreSQL, object storage and both configured indexes, including repeat calls.
4. **Lint debt:** resolve active ML/platform correctness rules first, then mechanical typing/import batches by module.
   Keep a before/after rule count and run focused tests for each batch; avoid bulk changes to legacy RAG until its removal plan is settled.
