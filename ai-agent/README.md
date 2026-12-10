# MedicalCare Agent Service

Service độc lập nằm tại `src/medical_ai/care_agent`, dùng lại nghiệp vụ Core tại `D:\Project\MedicalCare`.
Không tạo lại FE, BE hoặc database nghiệp vụ. Đây là bộ điều phối xác định với ba nhóm tool;
RAG/KG/LLM dùng runtime AI hiện có qua `AssistantEvidenceService` của Core.

## Chạy tại workspace AI

1. Cài `pip install -r ai-agent/requirements.txt` vào Python 3.12 environment riêng hoặc dùng `.venv` hiện có.
2. Tham khảo `.env.example`; tạo Fernet key riêng, lưu bằng secret manager khi triển khai.
3. Đặt `CARE_CORE_ORIGIN`, `CARE_STATE_KEY`, `CARE_STATE_PATH`; service không tự đọc `.env` chứa secret của repo.
4. PowerShell: `$env:PYTHONPATH='src'` rồi `python -m uvicorn medical_ai.care_agent.api:create_app --factory --port 8010 --workers 1 --no-access-log`.
5. Trong Core, cấu hình `CARE_AGENT_ORIGIN` đến service này và khởi động lại ứng dụng theo quy trình của bạn.
6. `/ai-assistant` hiện có thêm bảng hội thoại; bảng tool hiện có dùng workflow xác nhận phía server.

Swagger: `/docs`; OpenAPI: `/openapi.json`. Bản schema được xuất trong `docs/openapi.json`.
Docker: sao chép `.env.example` thành `ai-agent/.env`, đặt origin Core truy cập được từ container,
rồi `docker compose -f ai-agent/compose.yml build`. Không dùng loopback của host làm origin Core trong container.
Production cần HTTPS giữa Core và service; compose chỉ là cấu hình khởi chạy nội bộ, chưa cung cấp TLS ingress.

## Tích hợp

Gateway mới: `/api/v1/assistant/agent/{chat,confirm,conversations/:id,reviews}`.
Service: `/api/v1/agent/{chat,confirm,conversations/:id,reviews,health}`.
Gateway tái sử dụng JwtAuthGuard và API envelope Core. Bearer người dùng được chuyển tiếp qua kết nối tin cậy
và xác minh lại bằng Core `/auth/profile` ở mỗi request. Token chỉ nằm trong bộ nhớ request, không lưu/log/gửi LLM.
Đây là ranh giới mới, khác adapter AI-08 thử nghiệm dùng token exchange; adapter đó không bị thay đổi.
Core không có tenant: state scoped theo subject trong một Core origin cố định. Không ghép nhiều Core/tenant vào cùng store.

Request chat có `message`, `conversation_id` tùy chọn và `action: {tool, arguments}` tùy chọn.
Không nhận user_id/role/confirmed từ tool arguments. Khi có `requires_confirmation`, FE hiển thị tham số cố định rồi
gọi `/confirm` với `{confirmation_id, confirmed:true}`. Confirm không nhận tham số thay thế.
Người dùng chọn ID bác sĩ/plan và slot từ danh mục Core thật; bộ định tuyến không tự chọn slot.

## Giới hạn cần biết

- Bộ định tuyến ngôn ngữ tự nhiên là quy tắc bảo thủ, chưa phải planner LLM tổng quát. Thao tác nhiều bước dùng bảng tool.
- 26 tool chuyển tiếp API thật của Core; lâm sàng tắt mặc định và chưa được kiểm định lâm sàng.
- Screening chỉ chuyển cấp cứu hoặc yêu cầu bổ sung/bác sĩ đánh giá; không suy ra ROUTINE/SELF_CARE từ thiếu red flags.
- SQLite mã hóa ancillary state, TTL tối đa 24 giờ, lịch sử tối đa 20 kết quả; không lưu token hoặc câu hỏi nguyên văn riêng.
  Kết quả có thể chứa PHI và được mã hóa. Bảo vệ key, file permissions, encrypted volume và backup là trách nhiệm triển khai.
- TTL purge chạy khi có HTTP request. Khi dừng service, cần job bảo trì/retention backup riêng; không cam kết xóa vật lý an toàn.
- Một worker, một instance. Rate limit trong process sau xác thực; gateway/ingress cần quota trước xác thực và giới hạn body.
- Core chưa có idempotency-key cho appointment writes. Confirm một lần và dedupe cùng hành động trong cùng hội thoại;
  timeout trả outcome unknown, không retry. Core vẫn chịu trách nhiệm unique slot/transaction. Không cam kết exactly-once toàn hệ thống.
- RAG, KG và credential MEDICAL_AI_* phải được cấu hình và có dữ liệu được duyệt; chưa gọi provider/DB thật trong đợt kiểm thử này.
- Streaming không thêm vì FE hiện tại dùng request/response; không phát sự kiện token giả.
- Human review vẫn dùng consent/anti-self-review và state machine Core hiện có; chưa thêm REVISION_REQUIRED vào contract Core.

Xem [khảo sát và mapping](docs/implementation.md), [an toàn](docs/safety.md), [báo cáo kiểm thử](docs/test-report.md).
