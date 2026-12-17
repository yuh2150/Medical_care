# Knowledge / Skin Agent integration — 2026-12-14

Engineering integration is verified on isolated staging. Clinical knowledge serving,
approved GraphRAG and model release are **not accepted**. No full training or final
test-set model evaluation was performed.

## Changes

- Reuse the existing publisher collector, semantic ingestion, BGE-M3, PostgreSQL,
  MinIO, Qdrant and OpenSearch adapters. `collect_knowledge` accepts `--catalog` and
  `--output`; `run_knowledge_experiment` accepts `--manifest`, `--tenant` and existing
  service environment settings. It still defaults to the previous corpus.
- PMC extraction rejects retraction articles and NC/ND licenses. It handles the
  explicit Cureus CC-BY 4.0 wording and retains DOI, PMCID, PMID, title, article type
  and the actual license notice. DOI/license fields survive ingestion into chunks.
- Core adds authenticated knowledge status/chat/clear endpoints. It signs scoped,
  short-lived service credentials for the verified owner and server-side tenant.
  Optional `MEDICAL_AI_AGENT_URL` separates Agent routing from document ingestion.
- Existing staging-only Admin image API now accepts 1–5 images (10 MB each,
  20 MB total), forwards to the canonical Skin Agent, and preserves blocked-release
  semantics. Existing single-image prediction and artifact endpoints remain.
- `/ai-assistant` adds knowledge/image conversation without replacing booking.
  It supports follow-up with the same conversation ID, citations, authenticated
  Grad-CAM blobs, context clearing and account-change reset. Image access remains
  restricted to explicitly enabled Admin research staging.
- The operator launcher now uses the current Skin22 EfficientNet-B0 checkpoint,
  ONNX and real calibration artifact. An optional `--env-file` binds an isolated
  hybrid paper runtime. Training, outbound generation and clinical release stay off.

## Public papers actually collected and indexed

Catalogue: `configs/dermatology_papers.json`. All three articles passed per-document
CC-BY checks; open availability alone is not used as license evidence.

| Topic | PMCID | DOI | Semantic chunks |
| --- | --- | --- | ---: |
| Acne vulgaris review | PMC11031619 | 10.7759/cureus.56596 | 45 |
| Atopic dermatitis review | PMC11597258 | 10.3390/pharmaceutics16111425 | 56 |
| Psoriasis review | PMC11769081 | 10.3390/pharmaceutics17010056 | 75 |

Manifest: `artifacts/knowledge/papers-v1/manifest.json`. Original XML, policy evidence,
raw/text hashes and immutable metadata receipts are retained in ignored artifacts.
These are research reviews, not an independently approved clinical guideline corpus.

Actual store verification found **176 PostgreSQL chunks = 176 Qdrant vectors =
176 OpenSearch documents**, corresponding MinIO objects and preserved DOI/license
metadata. Physical BM25 returned 39 matching indexed chunks for the audit query.
The serving retriever returned zero because ingestion marked treatment content
`REVIEW_REQUIRED`. No chunk was relabelled PASS and no source was self-approved.

## Validation evidence

| Check | Result | Evidence |
| --- | --- | --- |
| Full AI suite | 700 passed, 10 skipped; 52 warnings | `.cache/knowledge-integration-full-tests.log` |
| Core suite | 92 passed | `../.audit-work/knowledge-core-tests.log` |
| Core E2E with real test MongoDB | 37 passed | `../.audit-work/knowledge-core-e2e.log` |
| FE suite | 58 passed | `../.audit-work/knowledge-fe-tests.log` |
| Changed-file Ruff/ESLint, FE/Core typecheck | Passed | Commands below / execution log |
| Docker FE + Core production builds | Passed | `.cache/knowledge-staging-build.log` |
| Real Next → Core → AI image/memory/Grad-CAM | 12 checks passed | `.cache/final-integration/knowledge-agent-runtime.json` |
| Real two-image analysis and graph-unavailable fallback | Passed | `.cache/final-integration/knowledge-multi-image-runtime.json` |
| Real paper stores, provenance, BM25 and tenant isolation | Passed for indexing; serving blocked | `.cache/final-integration/papers-store-runtime.json` |
| Actual PostgreSQL / Neo4j draft lifecycle | 5 checks passed on synthetic assertions | `.cache/final-integration/kg-runtime.json` |
| Edge headless UI → real API, image upload, Grad-CAM, follow-up | 8 checks passed | `../.audit-work/knowledge-ui-result.json` |

Temporary raw uploads were confirmed absent from the current MinIO paper bucket
after browser/multi-image tests. Derived Grad-CAM uses the existing retention policy.

The Graph runtime check verifies persistence, projection, tenant isolation, retirement
and rejection of unapproved serving projection. It does not establish clinical graph
quality. UI and HTTP image checks use VAL; the held-out test set is not used for model
evaluation, model/threshold selection or tuning.

## Remaining acceptance blockers

| Priority | Requirement | Status / next action |
| --- | --- | --- |
| P0 | Clinically approved knowledge | Three papers remain draft/restricted and REVIEW_REQUIRED. Independent content/claim review must resolve the existing gates before medical generation. Expand coverage with reviewed sources where needed. |
| P0 | Serving GraphRAG | No approved active snapshot with verified ontology mappings is available for these papers. Existing serving startup rejects draft snapshots. Build/review/activate through the current governance pipeline; do not point serving at the draft graph. |
| P0 | Clinical model release | Research model remains BLOCKED, including unvalidated OOD and remaining release gates. This change does not lower thresholds. |
| P1 | Multiple AI workers / durable context | Current candidate memory is process-local, bounded and expires in 15 minutes. Use one worker for this research flow; restart clears context. Durable/shared memory is not validated. |
| P1 | Reviewed medical answer E2E | Not executed against unapproved articles. Once review and graph activation are complete, validate citation correctness, contradiction handling and clinical answer quality with qualified reference answers. |

## Reproduce

Use the AI `.venv` for API/RAG, and Node 24 for FE/Core. Service credentials belong
in ignored environment files; never copy them into notebooks, commands or reports.
The existing isolated staging UI is available at `http://127.0.0.1:3330/ai-assistant`.

```powershell
# From medicalcare-ai, with PYTHONPATH=src;.
.venv/Scripts/python.exe -m scripts.collect_knowledge --research-only --catalog configs/dermatology_papers.json --output artifacts/knowledge/papers-v1
# With isolated DATABASE_URL, S3_* and QDRANT_URL already configured:
$env:OPENSEARCH_URL = 'http://127.0.0.1:19200'
.venv/Scripts/python.exe -m scripts.run_knowledge_experiment --ingest-only --manifest artifacts/knowledge/papers-v1/manifest.json --tenant final-documents-staging
.venv/Scripts/python.exe -m pytest -q
# Launch only if the operator's AI port is free; one worker, no training:
.venv/Scripts/python.exe -m integration.final_validation.skin_runtime --env-file .cache/skin-staging/api.env
.venv/Scripts/python.exe -m integration.final_validation.knowledge_agent_runtime
.venv/Scripts/python.exe -c "from integration.final_validation.knowledge_agent_runtime import verify_papers; verify_papers()"
```

The generated paper runtime profile/checkpoint references are local evidence; the
checked-in launcher contains no credentials. OpenSearch uses port 19200 because
Windows rejected the previous 58001 binding. PostgreSQL, MinIO, Qdrant, Neo4j and
FE/Core staging were restored without deleting persistent volumes.
