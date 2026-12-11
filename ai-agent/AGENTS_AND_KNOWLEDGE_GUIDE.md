# Chức năng agent và cách nạp knowledge base/RAG

Đối chiếu source ngày 10/12/2026. Luồng đang được nghiệm thu trên FE/BE là **Care Agent**. Full AI API có thêm agent/tool nghiên cứu; có code hoặc tool name không đồng nghĩa đã được phép sử dụng lâm sàng.

## 1. Care Agent đã tích hợp FE/BE

**Supervisor** phân loại nhu cầu, chuyển cho specialist theo allowlist, ưu tiên dấu hiệu nguy hiểm, lưu hội thoại theo tài khoản và yêu cầu xác nhận cho thao tác ghi. Planner hiện là deterministic, chưa phải agent tự do dùng mọi tool/LLM provider.

| Specialist | Chức năng và tool |
|---|---|
| Booking Agent | Tìm bác sĩ `search_doctors`; tìm cơ sở `search_facilities`; xem lịch trống `check_availability`; gợi ý chuyên khoa `recommend_specialty`; đặt lịch `book_appointment`; xem lịch `get_appointment`; đổi lịch `reschedule_appointment`; hủy lịch `cancel_appointment`; nhắc lịch trong ứng dụng `appointment_reminder`; xem thanh toán `check_payment_status`. |
| Health Check Agent | Ghi nhận triệu chứng `collect_symptoms`; kiểm tra dấu hiệu nguy hiểm `check_red_flags`; phân loại nhu cầu hỗ trợ `triage_patient`; tính BMI `calculate_bmi`; xem chỉ số `get_vital_signs`; tiền sử `get_medical_history`; dị ứng `check_allergies`; thông tin khám định kỳ `recommend_health_screening`; dùng chung `recommend_specialty`. |
| Clinical Assistant Agent | Tra cứu RAG `medical_rag_search`; kiểm chứng nhận định `verify_medical_claim`; tra cứu KG `query_knowledge_graph`; tìm guideline `search_clinical_guidelines`; tổng hợp ca `summarize_clinical_case`; gợi ý tài liệu chẩn đoán phân biệt `suggest_differential_diagnosis`; nháp bệnh án `draft_clinical_note`; yêu cầu bác sĩ duyệt `request_human_review`. **Cả nhóm đang tắt.** |

Có 26 tool name duy nhất. `recommend_specialty` được dùng chung giữa hai specialist. `recommend_health_screening` cũng đang bị Core ẩn/chặn khi clinical chưa bật. Các kiểm tra sức khỏe còn lại chỉ là quy tắc an toàn/thông tin đã ghi nhận; không thay thế chẩn đoán hoặc điều trị.

Tìm bác sĩ, đặt/đổi/hủy lịch dùng dữ liệu Core thật. Ghi nhận triệu chứng và các thao tác ghi cần xác nhận. Booking dùng idempotency receipt trong transaction Mongo. Nhắc lịch là dữ liệu trong ứng dụng, chưa phải gửi SMS/email/push. Care hiện dùng SQLite và quota một instance; chưa đủ điều kiện scale nhiều replica.

FE: http://127.0.0.1:3330/ai-assistant. Gateway Core: `/api/v1/assistant/agent/chat`, `/confirm`, và các route hội thoại. UI chức năng có cấu trúc ở cùng trang dùng catalog/options từ Core. Người dùng không thể tự bật clinical bằng prompt hoặc tham số tool.

Nguồn: `src/medical_ai/care_agent/{schemas,agents,service}.py` và `medicalcare-core/src/modules/assistant` trong APP checkout.

## 2. Full AI API / agent graph

Full AI API (`medical_ai.api.main:app`) có supervisor LangGraph: classify → plan → dispatch specialist/tool → aggregate → verify policy. Nó có RAG và kiểm chứng evidence, ML image inference, đọc metadata/phân tích tài liệu, kiểm chứng claim, human-review workflow; KG chỉ được đăng ký khi có serving graph hợp lệ. Các patient-context/booking-proposal tool trong graph này là demo riêng và chỉ đăng ký khi bật synthetic demo, không phải booking Core thật ở phần 1.

Code planner có nhánh web search/FHIR, nhưng bootstrap hiện không đăng ký web/FHIR tool trong registry mặc định; không ghi nhận hai nhánh đó là chức năng live. Model skin/OOD và clinical release vẫn chưa đạt/được duyệt. Không bật thêm agent graph/model/KG phục vụ lâm sàng trong công việc này.

## 3. Knowledge base, RAG và Knowledge Graph khác nhau thế nào?

**Knowledge base** là kho tài liệu cùng nguồn, phiên bản, tenant và trạng thái kiểm duyệt. **RAG** đọc kho đó để tìm đoạn liên quan và sinh câu trả lời có dẫn chứng. **Knowledge Graph** lưu assertion/entity/relation có evidence, là lớp bổ sung, không tự xuất hiện chỉ bằng cách upload PDF.

Luồng tài liệu: upload → kiểm tra định dạng/giới hạn → lưu bản gốc ở S3/MinIO → parse/OCR khi cần → chuẩn hóa/chia chunk → embedding → metadata PostgreSQL + vector Qdrant; hybrid có thêm OpenSearch → governance/review trước khi được retrieval phục vụ. Tạo embedding dùng model có sẵn, không train/fine-tune lại model.

## 4. Upload một tài liệu vào KB/RAG

Endpoint đúng là **`POST /v1/rag/upload` của Full AI API**, dạng `multipart/form-data` gồm `file` và `tenant_id`. `/v1/rag/ingest` batch legacy đã retire. `/v1/medical/documents/analyze` là phân tích tài liệu/bệnh án riêng, không phải đường nạp KB chung.

Staging Care tại cổng 3330/15443 chưa có màn hình upload KB hoặc route proxy tới Full AI RAG API. Vì vậy không gửi file vào chat Care và không đổi base URL thành `/api/v1/assistant`. Cần Full AI API cùng các store được cấu hình sẵn; hướng dẫn dưới đây không tự khởi động hay mở clinical.

Điều kiện:

- PostgreSQL/schema, S3/MinIO bucket, Qdrant và embedding/parser runtime có sẵn; nếu hybrid thì thêm OpenSearch. Các cấu hình canonical gồm `DATABASE_URL` (hoặc `FASTAPI_DATABASE_URL`), `S3_ENDPOINT_URL`, `S3_ACCESS_KEY`, `S3_SECRET_KEY`, `S3_BUCKET`, `QDRANT_URL`, `QDRANT_COLLECTION`; `RAG_RETRIEVAL_MODE`, `RAG_BM25_ENABLED`, `OPENSEARCH_URL`, `OPENSEARCH_INDEX` khi dùng hybrid.
- Token do issuer đáng tin của **AI API** cấp, có role `service` hoặc `admin`, scope `internal:write`, đúng tenant. JWT đăng nhập Core không tự động được AI API chấp nhận vì hai boundary có cấu hình issuer/audience khác nhau. Không dùng auth bypass hoặc token tự ký để giả quyền kiểm duyệt.
- Giữ `RAG_SYNTHETIC_DEMO_MODE=false`, `RAG_KNOWLEDGE_CLASSIFICATION=restricted`; không đổi thành synthetic/approved để né review. Chỉ nạp nguồn có quyền sử dụng và provenance rõ ràng. Tài liệu bệnh nhân cần workflow PHI/quyền riêng tư riêng.

Giới hạn: PDF, DOCX hoặc TXT UTF-8; tối đa **20MiB/file**, PDF tối đa **100 trang**. Content-Type và nội dung phải khớp; file rỗng/sai cấu trúc bị từ chối. DOCX có giới hạn cấu trúc/giải nén. OCR phụ thuộc parser/runtime và chất lượng tài liệu.

PowerShell, với origin/token đã được operator cấp và lưu trong biến môi trường:

```powershell
$origin = $env:AI_API_ORIGIN.TrimEnd('/')
$tenant = 'hospital-a' # phải trùng tenant được cấp cho token
curl.exe --fail-with-body --silent --show-error `
  -H "Authorization: Bearer $env:AI_KNOWLEDGE_TOKEN" `
  -F "tenant_id=$tenant" `
  -F "file=@D:/Knowledge/guideline.pdf;type=application/pdf" `
  "$origin/v1/rag/upload"
```

Thay path bằng file của bạn; TXT dùng `type=text/plain`, DOCX dùng `application/vnd.openxmlformats-officedocument.wordprocessingml.document`. Origin phải trỏ tới Full AI API qua HTTPS/cổng đã được cấu hình. Với CA nội bộ dùng `--cacert <ca.pem>`; không dùng `-k`.

Response gồm `document_id`, `status`, `source_uri`, `deduplicated`. `status` có thể là `prepared`, `indexed` hoặc `deduplicated`, tùy trạng thái ingest. Lưu receipt/document ID. Upload cùng nội dung/tenant có cơ chế dedup; không sửa DB/vector thủ công để tạo bản sao. Nếu lỗi giữa các store, dùng lifecycle/reconcile thay vì tự đánh dấu đã hoàn tất.

## 5. Upload xong có hỏi RAG được ngay không?

**Không mặc nhiên.** Với tài liệu thực ở cấu hình bình thường, document governance bắt đầu `draft`. `indexed` chỉ nói về ingest/index, không có nghĩa đã được duyệt lâm sàng. Tài liệu chưa đạt governance không được dùng như evidence phục vụ.

Người có role `knowledge_manager`, `clinician` hoặc `admin`, scope `rag:submit`, personal identity và đúng tenant có thể gửi tài liệu vào hàng chờ:

```http
POST /v1/rag/documents/{document_id}/review/submit
Authorization: Bearer <personal-submitter-token>
Content-Type: application/json

{"tenant_id":"hospital-a","expected_revision":1,"reason":"awaiting_independent_review"}
```

`expected_revision=1` chỉ đúng với document mới vừa ingest theo code hiện tại; với document deduplicated/đã chuyển trạng thái phải lấy revision hiện hành từ hồ sơ review/operator. Revision cũ trả 409. Endpoint upload hiện chưa trả approval revision hoặc cung cấp màn hình review; không đoán/tăng revision để bỏ qua conflict.

Approval/rejection/revocation thuộc reviewer có quyền `rag:review`; đây là quyết định độc lập. Nếu tài liệu ở staged ingest thì promotion là bước lifecycle riêng, cần personal admin JWT, `internal:write` + `rag:manage`, đúng tenant/revision và governance đã cho phép. Không tự gọi approve/promote để làm tài liệu draft xuất hiện trong câu trả lời.

Sau khi tài liệu thực sự được duyệt và đưa vào serving index, người có role đọc phù hợp, scope `rag:read` và đúng tenant có thể gọi `POST /v1/rag/chat` với `question`, `tenant_id`, tùy chọn `document_ids`. API trả answer/citations/insufficient_evidence. Trong phiên này không bật clinical hoặc gọi sinh câu trả lời trên tài liệu chưa duyệt.

## 6. Upload hàng loạt và nạp vào Knowledge Graph

Có thể lặp lại endpoint upload cho từng file và lưu receipt theo file. Airflow `ingest_data` đã được chuyển sang canonical HTTP upload, kiểm soát path/tenant/size, và không thực hiện approve/promote. Staging hiện giữ ingestion gate tắt; xem [Airflow runbook](../airflow/README.md) trước khi cấu hình một môi trường ingestion riêng.

Lệnh opt-in cho scheduler, cấu hình thư mục/token/CA, thao tác Trigger DAG và cách xem các monitor: [INGEST_AND_MONITOR.md](../airflow/INGEST_AND_MONITOR.md).

Đối với graph, repo hiện **không có API upload file trực tiếp hoặc endpoint Cypher tùy ý**. Pipeline nghiên cứu hiện có `scripts/build_medical_graph.py`, nhận corpus checkpoint/manifest/terminology, chạy extraction/linking bằng model có sẵn và tạo snapshot/assertion kèm evidence ở lane `draft_research`. `scripts/synchronize_medical_knowledge.py` đối soát corpus/index/graph. Các script này gắn với checkpoint và địa chỉ store thí nghiệm cụ thể; không phải lệnh upload tổng quát cho một file mới và không nên chạy nguyên trạng vào môi trường khác.

Muốn thêm nguồn graph: nạp tài liệu vào corpus có provenance → tạo checkpoint/manifest tương ứng → kiểm tra mapping store/tenant/ontology → chạy pipeline draft trong môi trường nghiên cứu → đối soát evidence → chờ review riêng cho source và assertion. Route `/v1/knowledge-graph/assertions/{assertion_id}/review` chỉ quản lý review assertion đã tồn tại. Upload vào RAG không tự duyệt source/assertion hoặc bật KG serving. Chưa chạy pipeline graph, training hoặc thay approval nào trong công việc hiện tại.
