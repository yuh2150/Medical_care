# Skin image analysis and conversational evidence

Implemented 2026-12-13 on the existing FastAPI/LangGraph/skin tool/RAG/KG stack.
The original API change preserved frontend, backbone, model weights, dataset split and quality thresholds.
The selected research checkpoint remains unqualified for clinical release.

## Flow

1. Authenticated caller submits1–5 images and a message to `/v1/agents/skin-analysis`.
   Example intake: `Tôi đang bị bệnh gì?`. Validate image content, MIME, size and all
   fields before object-store writes. Client filesystem/object URIs are not accepted.
2. Existing skin tool resolves the temporary upload and runs the configured model
   (ONNX Runtime or PyTorch), calibrated topK and optional Grad-CAM.
3. Agent returns known bilingual class candidates and calibrated confidence with
   explicit research/uncertainty/clinical-review wording. It does not assert a diagnosis.
   `UNKNOWN`/invalid/unavailable results do not manufacture a disease suggestion.
4. Governed RAG and serving Knowledge Graph are queried for candidate information,
   subject to existing roles/scopes/tool registration. Missing/conflicting/unapproved
   evidence leads to fallback or a statement of insufficient evidence, not invented advice.
5. Response includes `conversation_id`. Only known unconfirmed candidate labels are
   retained in owner/tenant-scoped TTL memory; raw uploads are deleted in `finally`.
6. A follow-up to `/v1/agents/run` with the SAME conversation ID, owner and tenant can
   ask `Bệnh này có nguy hiểm không?`, `Bệnh đó có lây không?` or `Tell me more`.
   The request receives unconfirmed candidate search context, calls RAG/KG and preserves
   citation/evidence validation. It does not rerun the model or need the original photo.

Medical knowledge is drawn from the existing RAG/KG adapters; no parallel knowledge store
or independent LLM chain was created. The existing RAG provider/LiteLLM configuration
continues to govern answer generation. A retrieval about a candidate does not validate
that the user has that condition.

## API usage

Upload multipart fields: `files` (repeated), `message`, `top_k` (default3),
`xai_method` (`none`/`gradcam`/`gradcam++`), optional `skin_context`, and optional
`conversation_id`. If omitted, the upload generates a new opaque ID and returns it.
The ID validation is unchanged (16–128 URL-safe letters/digits/underscore/hyphen).

Example multipart request body (using an existing authorized bearer JWT):

```text
POST /v1/agents/skin-analysis
Authorization: Bearer <authorized JWT>
Content-Type: multipart/form-data; boundary=...

files=<image bytes>
message=Tôi đang bị bệnh gì?
top_k=3
xai_method=gradcam
```

The caller receives `answer`, `skin_analysis`, `citations`, `escalated`,
`status` and `conversation_id`. Reuse the returned ID in the next JSON request:

```json
{
  "tenant_id": "<same authenticated tenant>",
  "conversation_id": "<returned conversation_id>",
  "message": "Bệnh này có nguy hiểm không?"
}
```

Send this JSON to `POST /v1/agents/run` with the same owner's JWT. Do not send an
image path on this endpoint. A follow-up returns `skin_analysis:null`; the answer
explicitly refers to prior unconfirmed candidates rather than fabricating a new analysis.
To forget the context: `DELETE /v1/agents/conversations/{conversation_id}`.

Authentication is preserved: upload requires `ml:infer`, `rag:read` and an existing
clinician/admin/service role. KG additionally needs `kg:read` and the registered serving
tool. `/run` preserves the caller's already-granted `kg:read`, without granting it to
others. Customer/anonymous inference remains disabled. The staging UI/Backend integration
added on 2026-12-14 is described below.

## FE / Core integration (2026-12-14)

`/ai-assistant` now includes a knowledge conversation next to the existing booking flow.
Core signs a 60-second service JWT for the verified owner and configured tenant. Browser
credentials never reach the AI API. Text uses `POST /assistant/knowledge/chat`; clearing
uses `DELETE /assistant/knowledge/conversations/:id`. `MEDICAL_AI_AGENT_URL` optionally
selects the full Agent API while `MEDICAL_AI_URL` continues to serve existing documents.

Only Admin in explicitly isolated staging can use `POST /assistant/skin-research/analyze`:
1–5 images, 10 MB/image and 20 MB total. Grad-CAM is loaded as an authenticated blob
through the existing artifact proxy. Follow-up uses the returned conversation ID and
does not re-upload the image. UI context resets on account changes; memory remains
owner/tenant-scoped, process-local, with the existing 15-minute TTL.

See [KNOWLEDGE_AGENT_INTEGRATION.md](KNOWLEDGE_AGENT_INTEGRATION.md) for current evidence
and the independent knowledge/graph review blockers.

## Memory and safety

Memory uses the existing `ConceptConversationMemory`, max1024sessions,15minute TTL,
keyed by a hash of tenant + authenticated subject + conversation ID. It retains at most
5known candidate labels with an unconfirmed-kind marker, not raw images, messages,
answers, contact information or patient history. No label is promoted to a confirmed
clinical fact. Unknown_Normal is not retained as a disease or proof of healthy skin.
New image inference replaces previous image context; an explicitly named new topic
avoids accidental carryover. Expiry/deletion/another owner or tenant cannot read it.

This memory is process-local and clears on restart; it is NOT a durable patient chart or
a cross-worker/shared memory system. Use one application worker or session affinity for
the isolated research flow. Durable/shared memory would require a separately reviewed
retention/storage change; no extra database/framework was introduced here.

The narrow image-intake phrase can reach advisory inference; other checks are unchanged.
Emergency, patient identifiers/contacts, prescribing/dosing, policy-override and explicit
diagnosis requests still preflight-refuse/escalate. Safety is applied before memory access.
No image-model output permits clinical writes or prescriptions. Low-confidence, calibration,
OOD-unvalidated, human-review and RESEARCH_ONLY/release BLOCKED semantics remain.

## Configure the existing research model

`.env.example` lists the optional environment variables for
`artifacts/skin22/research-b0-5plus45/`: `SKIN_MODEL_PROVIDER=local`,
`SKIN_MODEL_RUNTIME=onnx`, `SKIN_MODEL_CHECKPOINT`, `SKIN_MODEL_METADATA`,
`SKIN_MODEL_ONNX`, `SKIN_CALIBRATION_ARTIFACT`. Configure the existing RAG/KG deployment
as before; KG is only registered when the serving retriever is configured. Defaults and
live `.env`/deployment were not changed. A process restart is needed to load code/config.
Do not infer clinical deployment approval from this integration.

## Evidence

`tests/ml/test_skin_conversation.py` covers image-intake wording, PII/emergency/medicine/
override rejection, owner/tenant separation, expiry, new-image replacement, unknown or
malicious candidate exclusion, two API turns, deletion and malformed conversation IDs.
Synthetic scores are protocol fixtures, not measured medical model performance.

A separate real-checkpoint probe ran with env_cv, the frozen calibrated ONNX model and
an actual VALIDATION image (not TEST). Both requests returned HTTP200; model called
exactly once, follow-up called RAG/evidence validation/KG, returned one source citation,
and raw uploads were deleted. The probe uses local Qdrant/SQLite, synthetic evidence/
embedding/answer fixtures and an unavailable-KG stub. It proves the local wiring, NOT
live Neo4j/cloud LLM/storage/JWT network E2E or clinical validity.

Probe: `.cache/skin22-final/skin-memory-real-probe.json` and `.log`.
Regression evidence: `.cache/skin22-final/skin-memory-regression.xml` and `.log`.
Final env_cv regression: **242 passed /0 failed**,16 dependency warnings,65.88seconds.
Includes Agent/ML/architecture/safety and unchanged release-threshold checks. Ruff lint/
format and compileall passed. Legacy single-URI supervisor benchmark remains unchanged;
the new supporting-evidence plan applies to upload lists and remembered image follow-ups.
No training, TEST inference or production release was performed.
