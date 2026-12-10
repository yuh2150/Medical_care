# Khảo sát, thiết kế và API mapping

Khảo sát ngày 09/12/2026 bằng source hiện có, không dùng `.env` hoặc truy vấn database thật.
Git workspace AI sạch trước khi thay đổi; FE/BE đã có nhiều sửa đổi và module assistant chưa tracked.
Chỉ thêm file và chèn theo anchor vào source hiện tại; không reset/revert thay đổi của người dùng.

## Hiện trạng và quyết định

| Thành phần | Source và kết luận |
|---|---|
| FE | `medicalcare-client`: Next.js App Router, React, TypeScript, Axios, Zod; `/ai-assistant` và AssistantToolsPanel đã tồn tại |
| BE | `medicalcare-core`: NestJS controllers → services → repositories, Mongoose/MongoDB; prefix `/api/v1`, response envelope |
| Authentication | JwtAuthGuard/Passport: issuer `medicalcare-api`, audience `medicalcare-client`, user còn active trong DB. Role customer/doctor/admin lấy từ DB |
| Authorization | AssistantService catalog/clinician/patient, AppointmentsService ownership; doctor cần careTeamIds consent khi đọc hồ sơ khác; admin quyền quản trị một tenant |
| Patient | User(customer) là patient; health record tham chiếu patientId, careTeamIds; dữ liệu tự khai, không coi là hồ sơ xác thực |
| Scheduling | Doctor → Specialist; Plan → Doctor, timeSlots; Appointment → Doctor/User/Plan. Slot reserve/update/release theo transaction, unique active-slot index |
| Facilities | assistant_facilities và specialtyIds đã có; danh mục thật cần quản trị nhập |
| Payment | Orders/paymentStatus hiện có; AssistantRepository kiểm tra owner, không thay đổi thanh toán |
| Clinical | assistant_clinical_drafts; trạng thái draft/pending_review/approved/rejected; không ghi trực tiếp vào hồ sơ chính thức |
| Notification | assistant_reminders lưu bền vững; FE polling in-app, không có SMS/email/push background được xác nhận |
| OpenAPI | BE dùng Swagger decorators; service mới có FastAPI Swagger/OpenAPI riêng |
| AI runtime | Python/FastAPI/LangGraph, canonical RAG, Qdrant, KG adapters, LLMPort/OpenAI-compatible, human-review persistence đã có trong workspace AI |
| Conversation | Existing ConceptConversationMemory chỉ lưu concepts TTL; không đủ cho immutable write confirmation. Thêm ancillary SQLite mã hóa riêng, không thêm business tables |

Quyết định: không khởi tạo lại stack LangGraph/RAG. Service mới điều phối luồng Core tools một cách xác định,
ba specialist có capability allowlist dùng chung một registry. Core giữ toàn bộ business rules.
Các tác vụ evidence tiếp tục Core → existing AI runtime bằng service JWT riêng của AssistantEvidenceService.

## API mapping

Tất cả tool dưới đây dùng **POST `/api/v1/assistant/run`**, body `{tool, ...arguments}` và **Core user Bearer JWT**.
AVAILABLE nói API tồn tại trong source, không khẳng định môi trường runtime/dữ liệu đã sẵn sàng.

| Agent Tool | Existing Backend API | HTTP Method | Authentication | Implementation Status |
|---|---|---|---|---|
| search_doctors | assistant/run → DoctorsService.findPage | POST | Core JWT | AVAILABLE |
| search_facilities | assistant/run → AssistantRepository.searchFacilities | POST | Core JWT | AVAILABLE; cần danh mục thật |
| check_availability | assistant/run → PlansService.findByDateAndDoctor/futureSlots | POST | Core JWT | AVAILABLE |
| recommend_specialty | assistant/run → specialtyRoutes + SpecialistsService | POST | Core JWT | PARTIAL; cần quy tắc chuyên môn được duyệt |
| book_appointment | assistant/run → AppointmentsService.create | POST | Core JWT, customer/admin | AVAILABLE; PARTIAL đối với durable idempotency-key |
| get_appointment | assistant/run → findByIdForActor | POST | Core JWT + ownership | AVAILABLE |
| reschedule_appointment | assistant/run → AppointmentsService.update | POST | Core JWT + ownership | AVAILABLE |
| cancel_appointment | assistant/run → cancelAppointment | POST | Core JWT + ownership | AVAILABLE |
| appointment_reminder | assistant/run → saveReminder | POST | Core JWT + ownership | PARTIAL; in-app polling |
| check_payment_status | assistant/run → payment | POST | Core JWT + patient authorization | AVAILABLE |
| collect_symptoms | assistant/run → saveRecord | POST | Core JWT + patient authorization | AVAILABLE; self reported |
| check_red_flags | assistant/run → assessSymptoms | POST | Core JWT | PARTIAL; conservative intake, chưa validated triage |
| triage_patient | assistant/run → assessSymptoms | POST | Core JWT | PARTIAL; không tạo ROUTINE/SELF_CARE |
| calculate_bmi | assistant/run → adultBmi | POST | Core JWT | AVAILABLE; deterministic, age-specific limitation |
| get_vital_signs | assistant/run → record | POST | Core JWT + patient authorization | AVAILABLE |
| get_medical_history | assistant/run → record | POST | Core JWT + patient authorization | AVAILABLE |
| check_allergies | assistant/run → record | POST | Core JWT + patient authorization | AVAILABLE |
| recommend_health_screening | assistant/run → AssistantEvidenceService | POST | Core JWT | PARTIAL; evidence runtime cần cấu hình |
| medical_rag_search | assistant/run → AssistantEvidenceService | POST | doctor/admin | PARTIAL; approved corpus/runtime |
| verify_medical_claim | assistant/run → AssistantEvidenceService | POST | doctor/admin | PARTIAL; approved corpus/runtime |
| query_knowledge_graph | assistant/run → AssistantEvidenceService | POST | doctor/admin | PARTIAL; KG serving graph |
| search_clinical_guidelines | assistant/run → AssistantEvidenceService | POST | doctor/admin | PARTIAL; evidence readiness |
| summarize_clinical_case | assistant/run → createDraft | POST | doctor/admin + patient consent | AVAILABLE; extractive draft, gated |
| suggest_differential_diagnosis | assistant/run → evidence search | POST | doctor/admin | PARTIAL; literature only, no automatic candidates |
| draft_clinical_note | assistant/run → createDraft | POST | doctor/admin + patient consent | AVAILABLE; extractive draft, gated |
| request_human_review | assistant/run → requestReview | POST | doctor/admin + author/consent | AVAILABLE |
| conversation/confirmation guard | service StateStore | n/a | verified Core subject | INTERNAL |
| background SMS/email reminders | no verified API | n/a | n/a | MISSING |
| durable booking idempotency key | no verified Core API parameter | n/a | n/a | MISSING |
| REVISION_REQUIRED review transition | no existing Core transition | n/a | n/a | MISSING |

## Workflows

```mermaid
flowchart TD
  FE[Existing FE] --> GW[Core authenticated gateway]
  GW --> S[Supervisor]
  S --> E{Emergency guard}
  E -->|Concern| STOP[Immediate emergency guidance; halt booking]
  E -->|No escalation detected| R{Intent and capability routing}
  R --> B[Booking Agent]
  R --> H[Health Check Agent]
  R --> C[Clinical Assistant Agent; disabled by default]
  B --> D[Core search doctors]
  D --> A[Core availability]
  A --> P[Encrypted expiring pending action]
  P --> U[User reviews immutable parameters]
  U --> X[Atomic one-shot confirmation]
  X --> A2[Recheck Core availability]
  A2 --> TX[Core appointment transaction]
  H --> FLAGS[Core check_red_flags]
  FLAGS -->|Emergency| STOP
  FLAGS -->|Missing/uncertain| Q[Ask information / clinician assessment]
  Q -->|User chooses booking tool| B
  C --> AUTH[Core patient consent]
  AUTH --> KNOW[Existing RAG/KG with evidence validation]
  AUTH --> DRAFT[Extractive case/note draft]
  KNOW --> REVIEW[Core human review]
  DRAFT --> REVIEW
  REVIEW --> APPROVED[Approved draft only; no official chart write]
```

Workflow 1: search → select doctor/date → availability → selected slot → stage → confirm → recheck → Core receipt.
Workflow 2: symptom intake → deterministic flags → unknown/clinician assessment → user selects Booking action.
Workflow 3: emergency guard precedes routing and stops an existing pending confirmation in that conversation.
Workflow 4/5: clinical permission + Core patient authorization → evidence or extractive draft → independent human review.

## Registry, output and orchestration

`ToolName`, `ToolArguments`, `ToolCall`, `REQUIRED` define typed Pydantic inputs. `FIELDS` rejects parameters not
belonging to a tool. `ToolRegistry.authorize` checks capability/role and default clinical gate before execution.
Specialists restrict tools further; Core reauthorizes each tool invocation against current data.
Every tool has a transport timeout, sanitized dependency errors, name/duration audit events and no automatic retries.
`AgentResponse` is typed; `structured_data` intentionally preserves Core's existing heterogeneous response contract.
Read output is not an instruction. No SQL/shell/arbitrary-URL tool is registered.

Writes include symptom persistence, reminders, drafts and review submission as well as appointments.
Confirmation is bound to verified subject, exact validated action, conversation and expiry, with atomic claim.
Same action in the same conversation reuses a pending ID and cannot be executed again after consumption.
Concurrent confirmation test checks a single winner. A crash after claim requires Core reconciliation.

## RAG and knowledge graph reuse

No new corpus, embeddings, medical facts or graph relationships were seeded. Existing canonical runtime owns
ingestion, parsing, chunking, embedding/indexing, metadata filtering, retrieval/reranking and citation validation.
See repository `docs/p1.7-rag-medical-safety.md`, `docs/p1.9-rag-readiness.md`, `docs/knowledge-graph-execution.md`
and `src/medical_ai/rag/application/clinical_safety.py` for existing mechanisms. This delivery does not re-certify them.
Core AssistantEvidenceService sends a query to `/v1/agents/run/internal` with a bounded service JWT; orchestration
never sends a patient record automatically. Empty/refused/insufficient evidence must remain visible.
KG relations need document provenance/reviewed serving data; no LLM-generated assertion becomes verified evidence.

`LLMPort` and `OpenAiCompatibleLlm` already separate provider implementation. OpenAI-compatible endpoints can be
configured in existing runtime; native Anthropic/Gemini adapters were not added or tested here. The new Supervisor
does not call an LLM or accept model-generated executable instructions, so no provider key is needed for booking.

## Remaining work and minimal additions

Core durable `Idempotency-Key` contract should atomically bind actor + canonical payload + receipt with its appointment
transaction; this was not invented in the AI client. Distributed deployment would require transactional shared state,
distributed quotas and equivalent emergency/confirmation semantics before adding replicas.
Approved corpus, clinical rule review, medical evaluation, external providers and live Core E2E are environment gates.
Natural-language multi-step planning, semantic multi-turn parameter collection, native provider adapters, background
notifications, full 5-level triage and review revision state remain unimplemented; existing UI supports structured steps.
