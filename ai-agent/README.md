# MedicalCare Agent Service

Lớp API và HTTP client Core nằm tại `src/medical_ai/care_agent`; toàn bộ điều phối agent nằm trong
`src/medical_ai/agents`. Service dùng lại nghiệp vụ Core tại `D:\Project\MedicalCare`.
Không tạo lại database nghiệp vụ. Supervisor hỗ trợ LLM tool calling qua hội thoại với ba nhóm
Booking, Health Check, Clinical Assistant; quyền, nghiệp vụ và ghi dữ liệu vẫn do Core kiểm tra.
RAG/KG dùng runtime AI hiện có qua `AssistantEvidenceService` của Core.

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
LLM truy vấn bác sĩ/lịch trống thật, hỏi thông tin còn thiếu và dùng ngữ cảnh để hiểu lựa chọn giờ.
Backend chỉ chấp nhận đặt/đổi lịch qua planner nếu khớp một kết quả `check_availability` đã quan sát.
Sau xác nhận, Core kiểm tra lại lịch và trả biên nhận trước khi UI hiển thị kết quả.

## Đặt lịch và gọi tool qua chat

Đặt `CARE_LLM_BASE_URL` (đầy đủ `/v1`), `CARE_LLM_MODEL`, `CARE_LLM_API_KEY` trong môi trường
chạy care-agent, rồi khởi động lại service. Có thể dùng gateway OpenAI-compatible đã được phê duyệt.
Không đặt khóa trong biến `NEXT_PUBLIC_*`. Provider nhận nội dung hội thoại và kết quả tool đã được
phân quyền, có thể chứa thông tin sức khỏe; chọn endpoint phù hợp với chính sách dữ liệu của triển khai.
Token đăng nhập Core không được gửi tới provider.

Trong `/ai-assistant`, người dùng có thể mô tả nhu cầu, trả lời câu hỏi sàng lọc, chọn bác sĩ/ngày/giờ
bằng tin nhắn, rồi bấm **Xác nhận thực hiện** ngay trong chat. Không cần thao tác qua bảng tool.
Ngày tương đối được giải theo giờ Việt Nam. LLM cần hỏi lại nếu lựa chọn chưa rõ; lịch trống không
được cố định hoặc giả lập. Nếu không có chuyên khoa được quản trị duyệt, không tự khẳng định chuyên khoa.

Planner và vòng lặp gọi tool ở `src/medical_ai/agents/supervisor/planner.py`; `graph/workflow.py`
điều phối hội thoại và xác nhận. Adapter LiteLLM/OpenAI ở `agents/infrastructure/openai_planner.py`.
Mỗi lượt tối đa 6 lần gọi model, ngân sách 45 giây trước
khi bắt đầu bước mới; một request Core đang chạy có thể cần thêm tối đa 20 giây. Không retry ghi dữ liệu.
Tool đọc có thể tự chạy; mọi tool trong `WRITES` đều dừng ở bản chờ xác nhận phía server.
Tool lâm sàng chỉ được cung cấp cho bác sĩ/admin khi bật cờ lâm sàng, và Core kiểm tra lại quyền.
Những nhóm medication/followup/administration chưa có contract nghiệp vụ riêng không được tạo tool giả.

### Profile LiteLLM / Qwen 3.8 trên máy này

Alias đã có ở gateway là `groq/qwen/qwen3.8-27b`. Chuẩn bị profile staging bằng
`python ai-agent/staging/prepare_chat.py`; script tái sử dụng virtual key hiện có và chỉ ghi vào
`.cache/care-staging/chat.env` (git ignored), không in key. Không thay model của luồng RAG khác.
Compose staging nhận thêm `--env-file .cache/care-staging/chat.env`; script
`integration/litellm/start_staging.ps1` tự dùng profile này khi file tồn tại.
Care Agent truy cập LiteLLM qua TLS gateway staging với CA được xác minh.
Route hiện tại có hạn mức 7.000 input token/phút. Schema được rút gọn và router chỉ gửi tool liên quan;
lịch trống/trạng thái được trả trực tiếp từ Core. HTTP 429 báo rõ hạn mức, không âm thầm đổi model.
`CARE_LLM_REASONING_EFFORT=low` được dùng cho Qwen; tham khảo
[hướng dẫn Qwen của Groq](https://console.groq.com/docs/model/qwen/qwen3.8-27b).
Một lỗi sinh tool có thể được yêu cầu model sửa trong ngân sách sáu lượt, trước khi có tool nào của bước đó chạy.
Đây không phải retry thao tác ghi. Probe thật dùng `python ai-agent/staging/chat_e2e.py`, có nhịp 12 giây
giữa các tin nhắn để phù hợp quota (có thể thay bằng `--turn-delay`). Kết quả chỉ chứa fixture giả,
lưu tại `.cache/care-staging/chat-e2e.json`.

## Giới hạn cần biết

- Nếu thiếu cấu hình LLM, giữ router quy tắc cũ và hướng dẫn dùng bảng tool; không giả lập câu trả lời LLM.
- 26 tool chuyển tiếp API thật của Core; lâm sàng tắt mặc định và chưa được kiểm định lâm sàng.
- Screening chỉ chuyển cấp cứu hoặc yêu cầu bổ sung/bác sĩ đánh giá; không suy ra ROUTINE/SELF_CARE từ thiếu red flags.
- SQLite mã hóa ancillary state, TTL tối đa 24 giờ, lịch sử tối đa 20 kết quả và 10 lượt hội thoại/tool hoàn chỉnh;
  lưu nội dung chat để hiểu ngữ cảnh, không lưu token.
  Kết quả có thể chứa PHI và được mã hóa. Bảo vệ key, file permissions, encrypted volume và backup là trách nhiệm triển khai.
- TTL purge chạy khi có HTTP request. Khi dừng service, cần job bảo trì/retention backup riêng; không cam kết xóa vật lý an toàn.
- Một worker, một instance. Rate limit trong process sau xác thực; gateway/ingress cần quota trước xác thực và giới hạn body.
- Đặt lịch chuyển confirmation ID thành idempotency key cho Core. Confirm một lần và dedupe cùng hành động trong cùng hội thoại;
  timeout trả outcome unknown, không retry. Core chịu trách nhiệm unique slot/transaction.
- RAG, KG và credential MEDICAL_AI_* phải được cấu hình và có dữ liệu được duyệt; chưa gọi provider/DB thật trong đợt kiểm thử này.
- Streaming không thêm vì FE hiện tại dùng request/response; không phát sự kiện token giả.
- Human review vẫn dùng consent/anti-self-review và state machine Core hiện có; chưa thêm REVISION_REQUIRED vào contract Core.

Xem [khảo sát và mapping](docs/implementation.md), [an toàn](docs/safety.md), [báo cáo kiểm thử](docs/test-report.md).

Cấu trúc và mapping sau khi gộp: [Agents architecture](../docs/agents-architecture.md).
