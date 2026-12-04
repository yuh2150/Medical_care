from __future__ import annotations

from collections import Counter
from pathlib import Path

from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.table import Table, TableStyleInfo


HEADERS = [
    "ID", "Phase", "Area", "Task", "File/Module", "Problem",
    "Action Required", "Priority", "Severity", "Dependency", "Owner",
    "Status", "Acceptance Criteria", "Test Required", "Notes",
]


def task(
    task_id, phase, area, title, module, problem, action, priority, severity,
    dependency, acceptance, test, notes="",
):
    return [
        task_id, phase, area, title, module, problem, action, priority, severity,
        dependency, "Unassigned", "TODO", acceptance, test, notes,
    ]


TASKS = [
    task("P0-001", "Phase 0", "API", "Remove broken agent router from API composition", "src/serving/fastapi_app/main.py; src/serving/fastapi_app/api/agents.py", "The primary FastAPI app imports missing package agents and cannot boot.", "Temporarily remove router registration and keep a tracked placeholder only after API boot passes.", "P0", "Critical", "", "The API imports and /health responds without an agents package.", "API boot smoke test"),
    task("P0-002", "Phase 0", "Dependency", "Create a complete direct dependency manifest", "requirements.txt", "Runtime imports include undeclared packages such as torch, pydantic-settings, langfuse, chromadb and nemoguardrails.", "Declare direct dependencies, move optional stacks into extras, and generate a lockfile with hashes.", "P0", "Critical", "P0-001", "A clean environment installs and imports every enabled runtime path.", "Clean-install and import smoke test"),
    task("P0-003", "Phase 0", "Docker/Kubernetes", "Make Docker build use the canonical repository paths", "infrastructure/docker/fastapi.Dockerfile; .github/workflows/cd.yml", "CD references infra/docker while the repository uses infrastructure/docker.", "Update CD path references and add a Docker build verification job.", "P0", "High", "P0-002", "CI builds the same Dockerfile that production deploys.", "Docker build smoke test"),
    task("P0-004", "Phase 0", "Auth", "Make API and internal authentication fail closed", "src/serving/fastapi_app/dependencies/auth.py", "Missing API_KEY, JWT_SECRET, or INTERNAL_API_KEY currently grants access.", "Reject startup in production when required auth settings are absent; return 401 for missing or invalid credentials.", "P0", "Critical", "", "Unauthenticated requests are rejected and production config validation fails without secrets.", "Auth unit and API integration tests"),
    task("P0-005", "Phase 0", "Config", "Remove development fallback secrets and placeholder LLM key", "src/config/rag_settings.py; infrastructure/compose/*.yaml; airflow/docker-compose.yaml", "Defaults include credentials and a placeholder LLM API key.", "Require environment-provided secrets outside local Compose and redact secret values in errors.", "P0", "Critical", "P0-004", "No production runtime has a default password, API key, or JWT secret.", "Settings validation tests"),
    task("P0-006", "Phase 0", "CI/CD", "Add API import and health smoke tests to CI", ".github/workflows/ci.yml; tests/", "CI only lints and tests an effectively empty test tree.", "Add clean dependency install, app import, TestClient health, and container smoke test stages.", "P0", "High", "P0-001,P0-002", "A pull request fails when either app cannot import or /health is unavailable.", "GitHub Actions workflow test"),
    task("P0-007", "Phase 0", "Config", "Choose one Python runtime baseline", "infrastructure/docker/fastapi.Dockerfile; airflow/docker-compose.yaml; .github/workflows/ci.yml", "API and CI use 3.11 while Airflow uses 3.10; target is 3.12.", "Create a compatibility matrix, then pin all application runtimes to Python 3.12.", "P0", "High", "P0-002", "API, worker, Airflow, and CI use the same supported Python minor version.", "Runtime matrix smoke tests"),
    task("P0-008", "Phase 0", "RAG", "Disable or document the unshippable standalone RAG runtime", "src/rags/main.py", "Standalone RAG requires undeclared dependencies and runs with reload=True/CORS wildcard.", "Mark it development-only until consolidated; do not expose it in deployment manifests.", "P0", "High", "P0-002", "Production deployment contains no second unverified RAG API process.", "Deployment manifest review"),
    task("P0-009", "Phase 0", "Worker", "Fix batch worker database session contract", "src/serving/batch/worker.py; src/serving/fastapi_app/service/jobs.py", "Worker passes a SQLAlchemy Connection to functions expecting Session.", "Use a worker-owned Session factory and transaction boundary for job status updates.", "P0", "High", "P0-002", "A successful and failed task both persist job status without attribute errors.", "Celery task integration test"),
    task("P0-010", "Phase 0", "Database", "Create a singleton database engine/session lifecycle", "src/serving/fastapi_app/service/database.py", "A new engine and sessionmaker are created per request.", "Create application-scoped engine/session factory and dispose it during shutdown.", "P0", "High", "P0-001", "Concurrent requests reuse a bounded connection pool.", "Database integration test"),
    task("P0-011", "Phase 0", "Security", "Validate uploaded image size, type, and filename", "src/serving/fastapi_app/api/inference.py", "Upload endpoints read unbounded bytes and use user-provided filenames in object keys.", "Enforce content length, decode with Pillow, generate server object IDs, and reject invalid image types.", "P0", "High", "P0-004", "Oversized, malformed, and path-like filenames are rejected before storage.", "API upload security tests"),
    task("P0-012", "Phase 0", "Testing", "Establish the test directory layout and baseline fixtures", "tests/", "Only tests/__init__.py exists.", "Create unit, integration, contract, smoke, and e2e directories with reusable settings and fake adapters.", "P0", "High", "P0-002", "pytest collects baseline tests and test markers work locally and in CI.", "pytest collection test"),

    task("P1-001", "Phase 1", "Architecture", "Create the medical_ai package and bootstrap composition root", "src/; new src/medical_ai/bootstrap/", "Current top-level packages do not define a single composition boundary.", "Introduce medical_ai package, create_app(), worker bootstrap, and a dependency container.", "P1", "High", "P0-001,P0-012", "Only bootstrap wires concrete adapters to application services.", "Architecture import test"),
    task("P1-002", "Phase 1", "Config", "Replace parallel settings classes with BaseSettings", "src/config/runtime_settings.py; src/config/rag_settings.py", "Runtime and RAG settings use incompatible defaults, aliases, and secret handling.", "Create core/settings.py with environment validation; retain YAML only for experiment configuration.", "P1", "High", "P0-005", "API, worker, and RAG use one validated settings object.", "Settings contract tests"),
    task("P1-003", "Phase 1", "ML/MLOps", "Move ML domain contracts and use cases into bounded package", "src/components/*.py; src/pipelines/*.py; src/mlflow_utils/", "Training, evaluation, registry, deployment, and pipeline wrappers are mixed by technical layer.", "Move incrementally to medical_ai/ml/domain, application, infrastructure, and workflows; keep import shims temporarily.", "P1", "High", "P1-001", "ML application code depends only on ML domain contracts and ports.", "Architecture and ML unit tests"),
    task("P1-004", "Phase 1", "RAG", "Move RAG code under one bounded package", "src/rags/", "RAG contains domain, API, adapters, old services, and a nested src tree.", "Move canonical code to medical_ai/rag and add explicit application ports.", "P1", "High", "P1-001", "No runtime import references src.rags or src.rag after shims are retired.", "Import migration test"),
    task("P1-005", "Phase 1", "API", "Separate routers from application services", "src/serving/fastapi_app/api/; src/serving/fastapi_app/service/", "Routes construct service concerns directly and share legacy imports.", "Move HTTP-only code to api and call application command/query handlers through dependencies.", "P1", "Medium", "P1-001,P1-002", "Routers contain validation, auth, mapping, and no SDK/database calls.", "API contract tests"),
    task("P1-006", "Phase 1", "Infrastructure", "Define shared ports for storage, database, cache, and LLM", "src/infra/; src/utils/artifact_store.py", "Adapters coexist without a consistent application-facing interface.", "Create Protocol ports in application layers and adapt existing implementations behind them.", "P1", "High", "P1-001", "Concrete SDK clients are constructed only in infrastructure/bootstrap.", "Fake-adapter unit tests"),
    task("P1-007", "Phase 1", "Worker", "Move Celery app and tasks into workers package", "src/serving/batch/worker.py", "Background task runtime is coupled to serving layout.", "Create workers/celery_app.py and task modules calling application services.", "P1", "Medium", "P0-009,P1-001", "Worker imports no FastAPI router or HTTP schema.", "Celery task smoke test"),
    task("P1-008", "Phase 1", "Observability", "Move observability code to platform and preserve API instrumentation", "src/observability/", "Observability is reusable but has inconsistent import roots.", "Relocate behind platform/observability and update bootstrap wiring only.", "P1", "Medium", "P1-001", "Structured logs, traces, and metrics remain available after relocation.", "Observability regression test"),
    task("P1-009", "Phase 1", "Architecture", "Add import-boundary enforcement", "pyproject.toml or tooling config; tests/architecture/", "No guard prevents API, workers, and domains from importing each other arbitrarily.", "Configure import-linter or equivalent architecture tests for the dependency direction.", "P1", "Medium", "P1-003,P1-004,P1-005", "Forbidden imports fail CI with actionable output.", "Architecture test in CI"),
    task("P1-010", "Phase 1", "Documentation", "Publish one canonical local command map", "README.md; docs/deployment.md; docs/repo-structure.md", "Docs reference stale paths, Streamlit, src/rag, and multiple entrypoints.", "Document canonical API, worker, Airflow, migration, and test commands based on the new bootstrap.", "P1", "Medium", "P1-001", "Every documented path and command resolves in CI.", "Documentation command smoke test"),

    task("P2-001", "Phase 2", "RAG", "Select Qdrant as the sole production vector database", "src/rags/orchestration/ingestion_entrypoint.py; src/rags/infrastructure/vector_stores/chroma_client.py", "Ingestion uses Qdrant while query uses Chroma.", "Freeze new Chroma writes and make the RAG application depend on QdrantVectorIndexPort only.", "P0", "Critical", "P1-004,P1-006", "Ingested chunks are retrievable from the same Qdrant collection.", "RAG ingest-retrieve integration test"),
    task("P2-002", "Phase 2", "RAG", "Retire Chroma runtime and persistence configuration", "src/rags/infrastructure/adapters/chroma_vector_store_adapter.py; src/config/rag_settings.py", "Chroma duplicates vector storage and hides the split-brain defect.", "Delete after Qdrant migration; remove Chroma dependencies, settings, and deployment references.", "P1", "High", "P2-001", "No production import or dependency references Chroma.", "Dependency and import scan"),
    task("P2-003", "Phase 2", "RAG", "Create PostgreSQL document and chunk metadata schema", "new medical_ai/rag/infrastructure/repositories/; migrations/", "Current RAG run summaries are JSON files and cannot support audit, filtering, or lifecycle management.", "Create document, document_version, chunk, ingestion_run, and citation tables with tenant keys.", "P0", "High", "P1-006", "Metadata supports document lifecycle, source hash, parser/chunker/embedding versions, and tenant filtering.", "Migration and repository integration tests"),
    task("P2-004", "Phase 2", "Database", "Adopt Alembic for all application database schemas", "src/serving/fastapi_app/service/database.py; new migrations/", "Tables are created at runtime with create_all and no migration history.", "Add Alembic baseline and migrate inference jobs plus RAG metadata.", "P0", "High", "P0-010,P2-003", "A blank database upgrades to head and downgrades in a controlled test.", "Alembic migration tests"),
    task("P2-005", "Phase 2", "Storage", "Persist original and normalized RAG documents in object storage", "src/rags/ingestion/stores/minio_document_store.py; src/infra/storage/minio_documents_store.py", "Document storage has duplicate implementations and no canonical lifecycle.", "Create one ObjectStorePort adapter using MinIO/S3 with versioned object keys.", "P1", "High", "P1-006,P2-003", "Every metadata document version points to immutable raw and normalized object URIs.", "MinIO integration test"),
    task("P2-006", "Phase 2", "RAG", "Implement Docling as the canonical parser", "src/rags/ingestion/loaders/docling_reader.py; docling_converter.py", "Docling exists but is disconnected and undeclared.", "Add declared optional dependency, parser port, supported format policy, and parser version metadata.", "P1", "High", "P2-003,P2-005", "PDF and DOCX parsing creates normalized document sections with provenance.", "Parser integration tests"),
    task("P2-007", "Phase 2", "RAG", "Add PaddleOCR fallback based on extraction quality", "new medical_ai/rag/infrastructure/parsers/paddle_ocr.py", "OCR is disabled and scanned documents have no recovery path.", "Invoke OCR only when parser text density/quality threshold is below policy.", "P2", "Medium", "P2-006", "Scanned PDF fallback is recorded and normal digital PDFs avoid OCR.", "OCR decision and integration tests"),
    task("P2-008", "Phase 2", "RAG", "Add Crawl4AI source adapter for approved web ingestion", "new medical_ai/rag/infrastructure/parsers/crawl4ai_source.py", "No web ingestion runtime exists.", "Implement allow-listed crawl jobs with robots, timeout, content hash, and provenance capture.", "P2", "Medium", "P2-003,P2-005", "Approved URL ingestion is idempotent and stores source metadata.", "Crawler adapter integration test"),
    task("P2-009", "Phase 2", "RAG", "Use BGE-M3 as the only RAG embedding model", "src/rags/infrastructure/embeddings/embeddings.py; sentence_transformer_embedding_adapter.py", "MiniLM and multilingual MPNet coexist on incompatible indexes.", "Implement BGE-M3 embedding port, record model revision, and rebuild affected collections.", "P0", "High", "P2-001,P2-003", "Index and query vectors have one declared model/version and dimension.", "Embedding contract test"),
    task("P2-010", "Phase 2", "RAG", "Implement stable token-aware chunk identities", "src/rags/infrastructure/adapters/simple_document_chunker_adapter.py", "Character chunking and UUID4 IDs make re-ingestion non-idempotent.", "Use parser-aware/token-aware chunking and deterministic IDs from document version, offsets, and chunker version.", "P0", "High", "P2-006,P2-009", "Re-ingesting unchanged content creates no duplicate chunk records or vectors.", "Idempotency integration test"),
    task("P2-011", "Phase 2", "RAG", "Implement Qdrant dense plus sparse retrieval", "new medical_ai/rag/infrastructure/retrieval/qdrant_index.py", "Current runtime has only disconnected dense stores; BM25 code is legacy.", "Store BGE-M3 dense and sparse representations in Qdrant with tenant/document filters.", "P1", "High", "P2-001,P2-009,P2-010", "Query returns filtered dense and sparse candidate sets from Qdrant.", "Qdrant retrieval integration test"),
    task("P2-012", "Phase 2", "RAG", "Implement RRF fusion and BGE reranking", "new medical_ai/rag/infrastructure/retrieval/hybrid_retriever.py; reranker.py", "RRF and reranking are documented but not in the active runtime.", "Fuse candidate lists with RRF then rerank top candidates using BGE-Reranker-v2-m3.", "P1", "High", "P2-011", "Response records candidate, fusion, and reranked order deterministically.", "Retrieval ranking unit tests"),
    task("P2-013", "Phase 2", "RAG", "Build context and citation contracts", "new medical_ai/rag/domain/citations.py; application/query_knowledge.py", "Current generated responses do not have a production citation contract.", "Define citation DTOs with document version, chunk ID, score, offsets, and source URI.", "P0", "High", "P2-003,P2-012", "Every answer backed by RAG returns verifiable citations or an explicit insufficient-evidence result.", "Citation contract tests"),
    task("P2-014", "Phase 2", "API", "Replace RAG 501 chat endpoint with query use case", "src/serving/fastapi_app/api/rag.py", "The primary API exposes RAG chat but always returns not implemented.", "Wire authenticated tenant-scoped query handler and remove standalone RAG API dependency.", "P0", "High", "P2-012,P2-013", "POST /v1/rag/chat returns answer, citations, trace ID, and safe no-answer behavior.", "RAG API integration test"),
    task("P2-015", "Phase 2", "RAG", "Replace legacy RAG evaluation scripts", "scripts/rag_retrieval_offline_eval.py; scripts/rag_backup_restore.py", "Scripts import nonexistent src.rag modules.", "Rewrite against canonical ports and collect Recall@K, MRR, nDCG, latency, faithfulness, and answer relevance.", "P1", "Medium", "P2-012,P2-013", "Evaluation runs from a versioned fixture dataset and publishes a machine-readable report.", "Evaluation CLI integration test"),

    task("P3-001", "Phase 3", "ML/MLOps", "Create lesion-group-aware data split service", "src/components/data_transformation.py; configs/pipeline/data.yaml", "Existing split groups by diagnosis and can leak lesion images between train and test.", "Split by lesion_id/patient group with stratification and persist split manifest/version.", "P0", "Critical", "P1-003", "No lesion_id appears in more than one split and class distribution is reported.", "Data leakage unit test"),
    task("P3-002", "Phase 3", "ML/MLOps", "Fail pipeline on invalid data validation report", "src/components/data_transformation.py; src/components/data_validation.py", "Validation logs a warning but transformation can continue.", "Make invalid schema, missing columns, or leakage checks raise a domain error.", "P0", "High", "P3-001", "No downstream ML artifact is created when validation fails.", "Pipeline failure test"),
    task("P3-003", "Phase 3", "ML/MLOps", "Version preprocessing and model input contract", "src/components/data_transformation.py; model_packager.py", "Transform configuration is loosely coupled to packaging and serving.", "Define a versioned inference input contract with image size, normalization, labels, and checksum.", "P1", "High", "P3-001", "Training, packaged model, and inference use the same transform contract.", "Train-package-infer contract test"),
    task("P3-004", "Phase 3", "ML/MLOps", "Fix MLflow pyfunc prediction output handling", "src/components/model_packager.py", "ViT output uses logits but packaging applies softmax to the model output object.", "Read output.logits, validate output shape, and add a representative pyfunc test.", "P0", "Critical", "P3-003", "MLflow pyfunc predicts class probabilities for a valid sample image.", "MLflow pyfunc integration test"),
    task("P3-005", "Phase 3", "Security", "Harden checkpoint loading", "src/components/model_trainer.py; model_evaluator.py; model_predictor.py; model_packager.py", "torch.load may deserialize unsafe pickles from artifacts.", "Use safetensors where feasible or weights_only loading with signed/checksummed artifacts.", "P1", "High", "P3-003", "Untrusted serialized payloads are rejected and trusted checkpoints verify integrity.", "Artifact security tests"),
    task("P3-006", "Phase 3", "ML/MLOps", "Resolve object storage URIs before inference", "src/services/inference/inference_service.py; src/components/model_packager.py", "Serving uploads s3:// URIs while pyfunc opens image_path as local filesystem path.", "Implement ObjectStorePort download/stream resolution inside inference adapter.", "P0", "Critical", "P2-005,P3-004", "Synchronous and batch inference work for object-store-backed uploads.", "Inference storage integration test"),
    task("P3-007", "Phase 3", "ML/MLOps", "Separate training dependencies from API runtime image", "requirements.txt; infrastructure/docker/fastapi.Dockerfile", "API image currently inherits training and experimental dependencies.", "Create api, worker, training, and optional RAG dependency groups/images.", "P1", "Medium", "P0-002,P3-004", "API image excludes training-only packages while inference smoke tests still pass.", "Image size and API smoke tests"),
    task("P3-008", "Phase 3", "ML/MLOps", "Standardize MLflow model resolution by alias", "src/services/inference/inference_service.py; configs/pipeline/deployment.yaml", "Serving and deployment use URI/stage/alias variants inconsistently.", "Use immutable model version for audit and approved alias for release selection.", "P1", "High", "P3-004", "Response/audit identifies both resolved version and release alias.", "Registry resolution integration test"),
    task("P3-009", "Phase 3", "Worker", "Make inference jobs idempotent", "src/serving/batch/worker.py; service/jobs.py", "Retries can duplicate inference work and status updates.", "Add idempotency key, state transitions, result URI, and retry-safe locking.", "P1", "High", "P0-009,P0-010", "Repeated delivery of the same task produces one final result record.", "Celery retry integration test"),
    task("P3-010", "Phase 3", "ML/MLOps", "Create canonical ML workflow command", "main.py; pipeline_mlflow_tracking.py; airflow/dags/", "One entrypoint runs only ingestion while another runs a full pipeline.", "Choose Airflow as scheduled orchestrator and expose one local CLI that invokes the same use cases.", "P1", "Medium", "P1-003", "Documented local and scheduled paths execute the same ordered stages.", "Workflow contract test"),

    task("P4-001", "Phase 4", "Agent", "Create typed LangGraph agent state", "new medical_ai/agents/graph/state.py", "Current agents endpoint references a missing implementation and has no explicit state contract.", "Define immutable request, identity, consent, tool result, citation, and escalation state fields.", "P1", "High", "P1-001,P2-014,P3-008", "Graph state is serializable, validated, and contains no raw secret fields.", "State unit tests"),
    task("P4-002", "Phase 4", "Agent", "Implement agent graph routing nodes", "new medical_ai/agents/graph/clinical_graph.py; nodes.py", "No agent orchestration currently exists.", "Add authorize, classify intent, invoke tool, clinical policy, compose answer, and escalation nodes.", "P1", "High", "P4-001", "Every graph route has explicit terminal success, refusal, or escalation state.", "LangGraph route tests"),
    task("P4-003", "Phase 4", "Agent", "Create allow-listed tool registry", "new medical_ai/agents/tools/registry.py", "Agent tools must not expose arbitrary code or infrastructure clients.", "Register tools by capability and required role; deny unknown tool names.", "P0", "High", "P4-001", "Only approved tools are callable for an authorized role.", "Tool authorization tests"),
    task("P4-004", "Phase 4", "Agent", "Implement RAG tool adapter", "new medical_ai/agents/tools/rag_tool.py", "Agent must not embed retrieval logic.", "Wrap the RAG query application service and return citations/evidence DTOs.", "P1", "High", "P2-014,P4-003", "Agent RAG calls preserve tenant filters and citations.", "Agent-RAG contract test"),
    task("P4-005", "Phase 4", "Agent", "Implement ML inference tool adapter", "new medical_ai/agents/tools/ml_inference_tool.py", "Agent must not load MLflow/PyTorch artifacts directly.", "Wrap the ML prediction application service with strict input and consent checks.", "P1", "High", "P3-008,P4-003", "Tool result includes prediction, model version, and uncertainty metadata.", "Agent-ML contract test"),
    task("P4-006", "Phase 4", "Agent", "Define FHIR/patient data port without implementation coupling", "new medical_ai/agents/tools/fhir_tool.py; application ports", "FHIR is a target capability but no compliant adapter exists in this repository.", "Define a minimal patient data port and do not register it until identity, consent, and adapter are approved.", "P2", "Medium", "P4-003", "No graph path calls a patient system when adapter/config is absent.", "Feature-disabled test"),
    task("P4-007", "Phase 4", "Security", "Implement clinical safety and human escalation policy", "new medical_ai/agents/graph/nodes.py; core/security.py", "Medical responses require explicit refusal/escalation behavior.", "Define policy triggers for emergency, low evidence, missing consent, and high-risk diagnostic language.", "P0", "Critical", "P4-002,P4-004,P4-005", "Risky requests produce safe escalation, not unsupported clinical conclusions.", "Safety scenario tests"),
    task("P4-008", "Phase 4", "Observability", "Audit each agent decision and tool call", "new medical_ai/agents/application/run_agent.py; platform/audit", "Current design has no complete agent audit trail.", "Persist actor, tenant, consent decision, graph route, tool names, model versions, and trace ID with redaction.", "P1", "High", "P4-002,P5-003", "Every agent invocation has an auditable redacted event chain.", "Audit integration test"),

    task("P5-001", "Phase 5", "Auth", "Integrate OIDC/OAuth2 authentication and RBAC", "src/serving/fastapi_app/dependencies/auth.py; new medical_ai/platform/auth/", "Custom API key/JWT validation has no issuer, audience, scopes, or roles.", "Validate OIDC tokens, map scopes/roles to policies, and retain a separate service credential path.", "P0", "Critical", "P0-004,P1-005", "Protected routes enforce issuer, audience, expiry, role, and tenant scope.", "OIDC integration tests"),
    task("P5-002", "Phase 5", "Security", "Introduce secret provider abstraction", "new medical_ai/core/settings.py; deploy/", "Secrets currently come from defaults, env aliases, and local files without rotation model.", "Use Vault or the selected cloud secret manager via External Secrets; prohibit secret values in YAML.", "P0", "Critical", "P1-002", "Pods receive secrets through managed secret references and rotation does not require image rebuild.", "Secret injection smoke test"),
    task("P5-003", "Phase 5", "Observability", "Add PII and medical-data redaction before logs and traces", "src/observability/logging_config.py; src/rags/services/application/rag.py", "Prompts, chat history, user IDs, and errors are printed or sent to tracing unredacted.", "Create redaction processor and structured allow-list for telemetry fields.", "P0", "Critical", "P1-008", "Known PHI test fixtures never appear in logs, OTEL spans, or Langfuse payloads.", "Redaction unit and integration tests"),
    task("P5-004", "Phase 5", "Observability", "Propagate trace and request context across Celery", "src/observability/tracing.py; src/serving/batch/worker.py", "Request tracing stops at asynchronous job boundaries.", "Inject trace context into task headers and restore it in workers.", "P1", "High", "P3-009,P5-003", "API request and worker task appear in one distributed trace.", "Trace propagation integration test"),
    task("P5-005", "Phase 5", "Observability", "Define production metrics for ML and RAG", "src/observability/metrics.py; new application metrics", "Existing metrics do not cover RAG retrieval quality, reranking, queue state, and model version outcomes consistently.", "Add bounded-cardinality metrics for latency, errors, queue depth, retrieval/rerank counts, no-answer, and model alias.", "P1", "High", "P2-014,P3-009", "Prometheus scrape exposes documented metrics without tenant, prompt, or patient identifiers.", "Metrics contract test"),
    task("P5-006", "Phase 5", "Security", "Add API rate limiting and request quotas", "new medical_ai/api/middleware/rate_limit.py", "Inference, RAG, and agent endpoints have no abuse protection.", "Use Redis-backed limits per client/service/tenant and separate expensive-operation quotas.", "P1", "High", "P5-001", "Burst and sustained limits return consistent 429 responses without bypassing auth.", "Rate-limit integration tests"),
    task("P5-007", "Phase 5", "Worker", "Set retry, timeout, and dead-letter policy per task type", "new medical_ai/workers/tasks/", "Tasks use defaults and external dependency failure modes are not standardized.", "Configure bounded retries, backoff, task time limits, and failure recording for inference and ingestion.", "P1", "High", "P3-009", "Transient failures retry; permanent failures stop and are visible in job metadata.", "Celery retry policy tests"),
    task("P5-008", "Phase 5", "Database", "Add audit log and retention policy", "new medical_ai/platform/database/audit.py; migrations/", "Audit behavior is incomplete and not designed for medical-data retention.", "Create append-only audit records with actor, action, resource, outcome, trace ID, and retention schedule.", "P1", "High", "P2-004,P5-003", "Audit data is queryable by authorized operators and excludes raw PHI.", "Audit repository integration test"),
    task("P5-009", "Phase 5", "RAG", "Add LLM timeout, retry, and circuit-breaker adapter policy", "new medical_ai/platform/llm/litellm_client.py", "LLM calls lack a unified resilience policy.", "Implement per-provider timeout, bounded retry, circuit breaker, and safe degraded no-answer response.", "P1", "High", "P2-014", "Provider outage returns a safe typed error without exhausting workers.", "LLM adapter resilience tests"),
    task("P5-010", "Phase 5", "Observability", "Integrate Langfuse through a redacted adapter", "src/rags/services/application/rag.py; new platform/observability/langfuse.py", "Langfuse is used directly and dependency/config are incomplete.", "Centralize Langfuse setup, sampling, redaction, and failure isolation.", "P2", "Medium", "P5-003,P5-009", "Langfuse outage cannot fail API responses; permitted traces retain correlation IDs.", "Telemetry failure-mode test"),

    task("P6-001", "Phase 6", "Docker/Kubernetes", "Create production Docker images by workload", "infrastructure/docker/; requirements files", "One image conflates API, training, and experimental dependencies.", "Build versioned api, worker, rag-ingestion, and training images from lockfile dependencies.", "P1", "High", "P3-007", "Each workload image starts its own bootstrap and has minimal required dependencies.", "Container smoke tests"),
    task("P6-002", "Phase 6", "Docker/Kubernetes", "Create complete local Docker Compose stack", "deploy/compose/", "Current Compose files are scattered and omit Redis, Qdrant, MLflow, API, and worker composition.", "Create one local profile-based Compose stack for required services and development-only observability.", "P1", "High", "P2-001,P2-005,P3-008,P5-005", "docker compose up starts API, worker, Postgres, Redis, Qdrant, MinIO, and dependencies healthily.", "Compose e2e smoke test"),
    task("P6-003", "Phase 6", "Docker/Kubernetes", "Build a real Helm chart", "infrastructure/helm/medicalcare-mlops/", "Chart templates directory is empty while CD expects it.", "Add deployments, services, config, ingress, jobs, HPA, PDB, and values per environment.", "P0", "Critical", "P6-001", "helm template renders valid manifests for dev, staging, and production.", "Helm lint and template tests"),
    task("P6-004", "Phase 6", "Docker/Kubernetes", "Deploy API, worker, and RAG ingestion separately", "new deploy/helm/templates/", "Independent scaling boundaries are not represented.", "Create separate deployments/queues/resources for API, inference worker, and ingestion worker.", "P1", "High", "P6-003,P3-009", "Scaling ingestion workers does not change API or inference worker replicas.", "Kubernetes manifest tests"),
    task("P6-005", "Phase 6", "Docker/Kubernetes", "Add Kubernetes ingress, TLS, and network policy", "new deploy/helm/templates/ingress.yaml; networkpolicy.yaml", "No reverse proxy/ingress or network isolation exists.", "Use cluster Ingress controller, cert management, internal-only data services, and explicit egress rules.", "P0", "High", "P6-003,P5-001", "Only ingress exposes API; Postgres, Redis, Qdrant, and MinIO are private.", "Manifest policy tests"),
    task("P6-006", "Phase 6", "Security", "Deploy managed secrets with External Secrets", "new deploy/helm/templates/externalsecret.yaml", "Values files do not bind production credentials safely.", "Reference Vault/cloud secret backend and mount only workload-specific secrets.", "P0", "Critical", "P5-002,P6-003", "No plaintext production secret appears in Helm values or rendered manifests.", "Secret manifest scan"),
    task("P6-007", "Phase 6", "Database", "Run migrations as a controlled deployment job", "new deploy/helm/templates/migrate-job.yaml", "Schema changes currently occur at application startup.", "Create pre-deploy migration job with lock, timeout, rollback procedure, and observability.", "P0", "High", "P2-004,P6-003", "Application pods start only after database schema reaches the expected revision.", "Migration job integration test"),
    task("P6-008", "Phase 6", "CI/CD", "Fix and harden GitHub Actions deployment pipeline", ".github/workflows/cd.yml", "Existing CD has invalid paths and no verified chart or migration step.", "Build immutable image digests, scan, run Helm tests, deploy migrations, deploy chart, then smoke test.", "P0", "High", "P6-003,P6-007", "A release deploys the exact scanned image digest and supports rollback.", "Staging deployment smoke test"),
    task("P6-009", "Phase 6", "Observability", "Provision Prometheus and Grafana dashboards as deployment assets", "infrastructure/observability/; deploy/helm/", "Observability Compose config is not connected to production deployment.", "Package scrape configuration, alerts, dashboards, and OTEL exporter settings with environment-specific endpoints.", "P1", "Medium", "P5-005,P6-003", "Staging exposes dashboards and alerts for API, worker, RAG, and ML inference.", "Observability deployment test"),
    task("P6-010", "Phase 6", "CI/CD", "Add staging end-to-end release gate", ".github/workflows/ci.yml; .github/workflows/cd.yml; tests/e2e/", "Current pipeline lacks real service-level verification.", "Run authenticated API boot, image inference, RAG ingest-retrieve, worker, and migration checks against staging.", "P0", "High", "P6-002,P6-008", "Production promotion is blocked when any critical workflow fails in staging.", "Staging e2e suite"),
    task("P6-011", "Phase 6", "Docker/Kubernetes", "Define backup and restore runbooks for stateful services", "docs/runbook.md; deploy/", "Postgres, Qdrant, MinIO, and MLflow recovery is not operationalized.", "Automate scheduled backups, restore drills, retention, and recovery ownership.", "P1", "High", "P2-003,P2-005,P3-008,P6-003", "A restore drill recreates a known RAG document and model registry state within the RTO target.", "Disaster recovery drill"),
]


def build_workbook(output_path: Path) -> None:
    workbook = Workbook()
    backlog = workbook.active
    backlog.title = "Backlog"
    backlog.append(HEADERS)
    for row in TASKS:
        backlog.append(row)

    header_fill = PatternFill("solid", fgColor="1F4E78")
    phase_fills = {
        "Phase 0": PatternFill("solid", fgColor="F4CCCC"),
        "Phase 1": PatternFill("solid", fgColor="FCE5CD"),
        "Phase 2": PatternFill("solid", fgColor="FFF2CC"),
        "Phase 3": PatternFill("solid", fgColor="D9EAD3"),
        "Phase 4": PatternFill("solid", fgColor="D9EAF7"),
        "Phase 5": PatternFill("solid", fgColor="D9D2E9"),
        "Phase 6": PatternFill("solid", fgColor="EAD1DC"),
    }
    thin = Side(style="thin", color="D9E2F3")
    for cell in backlog[1]:
        cell.fill = header_fill
        cell.font = Font(color="FFFFFF", bold=True)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for row in backlog.iter_rows(min_row=2, max_row=backlog.max_row):
        phase = row[1].value
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)
            cell.border = Border(bottom=thin)
        row[1].fill = phase_fills[phase]
        row[0].font = Font(bold=True)
    backlog.freeze_panes = "A2"
    backlog.auto_filter.ref = f"A1:O{backlog.max_row}"
    table = Table(displayName="ProductionRefactorBacklog", ref=f"A1:O{backlog.max_row}")
    table.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=True, showColumnStripes=False)
    backlog.add_table(table)

    widths = [12, 11, 18, 39, 48, 46, 54, 10, 12, 20, 16, 12, 55, 34, 34]
    for index, width in enumerate(widths, start=1):
        backlog.column_dimensions[chr(64 + index)].width = width
    backlog.row_dimensions[1].height = 32

    priority_validation = DataValidation(type="list", formula1='"P0,P1,P2,P3"', allow_blank=False)
    severity_validation = DataValidation(type="list", formula1='"Critical,High,Medium,Low"', allow_blank=False)
    status_validation = DataValidation(type="list", formula1='"TODO,IN PROGRESS,BLOCKED,IN REVIEW,DONE"', allow_blank=False)
    backlog.add_data_validation(priority_validation)
    backlog.add_data_validation(severity_validation)
    backlog.add_data_validation(status_validation)
    priority_validation.add(f"H2:H{backlog.max_row}")
    severity_validation.add(f"I2:I{backlog.max_row}")
    status_validation.add(f"L2:L{backlog.max_row}")
    backlog.conditional_formatting.add(f"H2:H{backlog.max_row}", CellIsRule(operator="equal", formula=['"P0"'], fill=PatternFill("solid", fgColor="EA9999")))
    backlog.conditional_formatting.add(f"I2:I{backlog.max_row}", CellIsRule(operator="equal", formula=['"Critical"'], fill=PatternFill("solid", fgColor="EA9999")))
    backlog.conditional_formatting.add(f"L2:L{backlog.max_row}", CellIsRule(operator="equal", formula=['"DONE"'], fill=PatternFill("solid", fgColor="B6D7A8")))

    summary = workbook.create_sheet("Summary")
    summary.append(["Production Refactor Backlog Summary"])
    summary["A1"].font = Font(bold=True, size=16, color="FFFFFF")
    summary["A1"].fill = header_fill
    summary.merge_cells("A1:D1")
    summary.append(["Generated tasks", len(TASKS), "Default status", "TODO"])
    summary.append([])
    summary.append(["Phase", "Tasks", "P0", "Critical"])
    for phase in [f"Phase {number}" for number in range(7)]:
        phase_rows = [entry for entry in TASKS if entry[1] == phase]
        summary.append([
            phase,
            len(phase_rows),
            sum(1 for entry in phase_rows if entry[7] == "P0"),
            sum(1 for entry in phase_rows if entry[8] == "Critical"),
        ])
    summary.append([])
    summary.append(["Priority", "Tasks", "Severity", "Tasks"])
    priorities = Counter(entry[7] for entry in TASKS)
    severities = Counter(entry[8] for entry in TASKS)
    for priority, severity in zip(["P0", "P1", "P2", "P3"], ["Critical", "High", "Medium", "Low"]):
        summary.append([priority, priorities[priority], severity, severities[severity]])
    summary.append([])
    summary.append(["Recommended execution order"])
    summary.append(["Phase 0", "Boot, security, dependencies, tests"])
    summary.append(["Phase 1", "Boundaries and composition root"])
    summary.append(["Phase 2", "Single production RAG path"])
    summary.append(["Phase 3", "ML integrity and serving contract"])
    summary.append(["Phase 4", "LangGraph after stable RAG and ML contracts"])
    summary.append(["Phase 5", "Security, resilience, observability"])
    summary.append(["Phase 6", "Compose, Helm, deployment, recovery"])
    for row in summary.iter_rows():
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)
    for cell in summary[4]:
        cell.fill = header_fill
        cell.font = Font(color="FFFFFF", bold=True)
    for cell in summary[13]:
        cell.fill = header_fill
        cell.font = Font(color="FFFFFF", bold=True)
    summary.column_dimensions["A"].width = 28
    summary.column_dimensions["B"].width = 45
    summary.column_dimensions["C"].width = 18
    summary.column_dimensions["D"].width = 18
    summary.freeze_panes = "A4"

    readme = workbook.create_sheet("Read Me")
    readme_rows = [
        ["Field", "Usage"],
        ["Phase", "Execute phases in order unless an explicitly listed dependency is completed."],
        ["Priority", "P0 blocks production or creates critical risk; P1 is required before production; P2 is planned hardening; P3 is optional improvement."],
        ["Severity", "Impact of leaving the issue unresolved, independent of implementation order."],
        ["Dependency", "Comma-separated task IDs that must be completed first."],
        ["Owner", "Assign an accountable engineering owner; default is Unassigned."],
        ["Status", "TODO, IN PROGRESS, BLOCKED, IN REVIEW, DONE."],
        ["Acceptance Criteria", "Objective definition of done; avoid subjective completion claims."],
        ["Test Required", "Minimum verification that must be automated where feasible."],
        ["Scope", "Backlog is based on the current architecture/refactor report. It does not authorize code deletion without completing migration acceptance criteria."],
    ]
    for row in readme_rows:
        readme.append(row)
    for cell in readme[1]:
        cell.fill = header_fill
        cell.font = Font(color="FFFFFF", bold=True)
    for row in readme.iter_rows():
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)
    readme.column_dimensions["A"].width = 25
    readme.column_dimensions["B"].width = 110
    readme.freeze_panes = "A2"

    workbook.properties.title = "MedicalCare Production Refactor Backlog"
    workbook.properties.subject = "Production readiness and architecture migration plan"
    workbook.properties.creator = "Codex"
    workbook.save(output_path)


if __name__ == "__main__":
    output = Path("production_refactor_backlog.xlsx")
    build_workbook(output)
    print(output.resolve())
