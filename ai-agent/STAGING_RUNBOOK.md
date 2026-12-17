# MedicalCare staging and recovery runbook

Updated 2026-12-10 (Asia/Saigon). This is an isolated local staging deployment, not a shared remote environment or production rollout.

## Scope and configuration

AI source: `D:\HOCTAP8\Medical_care`. Core and Next.js source: `D:\Project\MedicalCare\medicalcare-core` and `medicalcare-client`. These are separate repositories and must be reviewed together.

Compose project `medicalcare-staging` uses its own Mongo replica set/database `medicalcare_staging`, Redis, encrypted Care state volume and generated staging credentials. It never reads APP `.env` files. Published ports bind loopback only: web 3330, TLS gateway 15443. Core and AI communicate through a private TLS gateway; Node and httpx validate the generated CA and hostnames. There is no TLS verification bypass.

`ASSISTANT_CLINICAL_ENABLED=false` in Core and `CARE_CLINICAL_ENABLED=false` in AI. Clinical execution returns 503 even for an admin. The FE follows the server tool catalog. Image/audio/legacy chat controls were removed from the supported assistant page/widget. Model release operations default disabled; training endpoints cannot return fabricated job receipts.

## Start or rerun staging

Use the workspace Python environment with the Care dependencies and Docker Desktop:

```powershell
.venv/Scripts/python.exe ai-agent/staging/prepare.py
docker compose --env-file .cache/care-staging/runtime.env -f ai-agent/staging/compose.yml up -d --build
.venv/Scripts/python.exe ai-agent/staging/e2e.py
```

Run `prepare.py` only once. On later runs reuse the generated CA, JWT secrets and Fernet key; the script refuses silent key rotation. The local CA expires after 30 days. A new staging environment/key requires deliberate disposal or migration of the old encrypted state.

The runner verifies the Compose project label before seeding. Each run creates synthetic accounts, doctor and plan; it resets only auth test counters in the isolated Redis. Authentication and rate limiting remain enabled. Requests go through the actual Next `/api/v1` rewrite to Core, AI, and Mongo. E2E tests restart only the Care container. Do not execute this runner against a production gateway.

For browser acceptance, install test tooling only under ignored cache, then use a fresh fixture from `e2e.py`:

```powershell
npm install --prefix ../medicalcare-client/.cache/browser-e2e --no-save --package-lock=false --ignore-scripts playwright@1.58.2
node ../medicalcare-client/scripts/e2e/staging/care-agent.cjs
```

The browser runner uses installed Chrome with a temporary isolated profile. It logs in through the UI and searches/books through the UI; it does not inject tokens into browser storage. Do not rerun booking on the same occupied fixture slot; run API E2E again first.

Local evidence: `.cache/care-staging/e2e-results.json`, `browser-results.json`, `browser-staging.png`. Test passwords, JWTs and TLS private keys stay only in ignored runtime files, separate from sanitized committed evidence.

## Booking behavior and deployment limits

The first request stages immutable arguments without reserving a slot. Explicit confirmation rechecks availability. For booking, the confirmation UUID becomes a Core `Idempotency-Key`, scoped to the authenticated actor. A unique receipt and the slot reservation commit in the same Mongo transaction. Same key and payload return the original appointment; changed payload returns 409. Two concurrent identical requests produce one appointment. Completed confirmation IDs cannot be reused through AI.

The index provisioning command runs only inside this staging Core container. A future release needs its own additive index migration review. Keep Care at one instance: its SQLite state and quotas are not a shared multi-instance coordination system. Do not scale it horizontally on the strength of this test.

## Recovery drill

`scripts/rag_backup_restore.py` now uses canonical `S3_*`, `QDRANT_URL`, `QDRANT_COLLECTION`, and `DATABASE_URL` settings. All endpoints and credentials must be explicit. PostgreSQL passwords are passed through environment variables, never argv. PostgreSQL client executables must be installed, or supplied with `PG_DUMP_BIN`, `PG_RESTORE_BIN`, `PSQL_BIN`.

Stop all RAG ingestion, API writes and workers for the full backup window. `--writers-paused` is an operator assertion, not an automatic distributed lock. The backup includes a custom-format PostgreSQL dump, the full configured S3 bucket with exact keys/metadata, and the exact configured Qdrant collection; `--all-qdrant-collections` includes all collections. Named/sparse vector configuration, empty collections and payload index definitions are retained. Hashes cover every backup payload. Restore validates paths/checksums before writes and requires empty destinations, `RECOVERY_ENVIRONMENT=staging` or `recovery`, `--allow-restore` and `--writers-paused`.

```powershell
python scripts/rag_backup_restore.py backup --out <new-backup-directory> --writers-paused
python scripts/rag_backup_restore.py restore --in <backup-directory> --allow-restore --writers-paused
```

A cross-store restore is not a distributed transaction. On failure, keep writers stopped, discard only the designated disposable recovery stores and restore all stores again. Verify document identities and counts before switching readers. This is not a complete system DR plan: Mongo business data, Care encryption keys/state, Neo4j, OpenSearch, MLflow and their recovery procedures need separate coverage. Historical S3 versions, bucket policy/encryption configuration, and Qdrant aliases/cluster topology are not recreated by this logical backup.

The reproducible synthetic drill uses separate tmpfs stores and loopback ports 19092/16333/16334:

```powershell
docker compose --env-file .cache/care-staging/runtime.env -f ai-agent/staging/recovery-compose.yml up -d --wait
python ai-agent/staging/recovery-drill.py
docker compose --env-file .cache/care-staging/runtime.env -f ai-agent/staging/recovery-compose.yml down
```

The drill uses real PostgreSQL dump/restore processes via Docker transport, real MinIO and real Qdrant. It verifies SQL rows, collision-safe object keys, metadata, named vectors/distance, document linkage, and rejection of a nonempty target. The installed client 1.19.1 emits a compatibility warning for cached Qdrant 1.13.6; the exercised operations passed, but other server/client combinations need their own validation.

## Rollback and remaining holds

Stop only this staging project with `docker compose --env-file .cache/care-staging/runtime.env -f ai-agent/staging/compose.yml stop`. Keep its volumes and runtime keys for investigation. Roll back the three repositories together to reviewed revisions and rebuild only this staging project. Do not remove production volumes or reuse staging secrets in another environment.

No trainer, model promotion, clinical release or production deployment was executed. Skin/OOD acceptance remains failed, medical documents remain pending, and KG/relation emissions remain unapproved. No MLflow serving alias was invented. Airflow now has a separately validated 2.11.2/Python 3.12 orchestration image and PostgreSQL staging; all DAGs remain paused and training/ingestion gates are disabled. See [Airflow runbook](../airflow/README.md).

Application CI files and AI CI/CD dependency gates were added. Actionlint/ShellCheck, offline staging/prod Helm lint/render and missing-secret rejection are checked by `scripts/check_delivery.py`. CD validates environment-specific kubeconfig/readiness inputs before publication/deployment and uses atomic Helm rollout plus a mandatory readiness check. Staging and production require separate opt-in variables, environment secrets and declared environments. Remote GitHub workflows/environment protection rules were not executed or configured; protection rules must be configured by the repository owner before any future release.
