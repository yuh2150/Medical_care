# Staging FE → RAG/LiteLLM — nghiệm thu 12/12/2026

Đã build lại FE/Core/Care và khởi động stack staging, RAG ingestion-only, Airflow và monitoring. Không triển khai production, không push code hoặc thay repo variables/secrets GitHub.

## Mở demo

1. Mở [FE staging](http://127.0.0.1:3330/ai-assistant), đăng nhập bằng tài khoản fixture staging.
2. Trong panel **Demo hỏi đáp tài liệu giả định**, chọn câu hỏi về quầy hỗ trợ/thư viện và bấm **Hỏi tài liệu demo**.
3. Kết quả có citation tới `fictional-help-desk.txt` hoặc `fictional-library.txt`. Giờ tương ứng là 09:00 và 18:00; không phải thông tin vận hành thực tế của bệnh viện.

Credential đăng nhập nằm trong `.cache/care-staging/browser-session.json` hoặc fixture/runtime env đã git-ignore. Không đưa mật khẩu hoặc Virtual Key vào report/frontend.

Luồng đã kiểm chứng: Chrome → Next.js rewrite → JWT-authenticated Core `/api/v1/assistant/demo/rag/chat` → TLS gateway với CA được xác minh → private RAG companion → PostgreSQL/MinIO/Qdrant staging thật → LiteLLM → BGE-M3 Ollama local và Groq GPT-OSS-20B. RAG companion là process Python trên host, không phải Full AI container. FE/Core/Care và các store/monitor chạy Docker.

## Phân tách clinical và dữ liệu

- Core chỉ mở demo khi cùng có `RAG_DEMO_ENABLED=true`, `STAGING_ISOLATED=true`, `DEPLOYMENT_ENVIRONMENT=staging`. Mặc định disabled; nhóm tool clinical cũ vẫn tắt.
- Chỉ hai câu hỏi FAQ cố định được nhận. Arbitrary prompt, tenant/document overrides và request chưa đăng nhập bị chặn. Browser không nhận service key/Virtual Key và không gọi cổng 4001/11434.
- Companion `127.0.0.1:18802` có service authentication, không có upload/train/clinical/approve routes. Nó dùng chính canonical RAG, parser Docling, adapter gateway và governance cho **synthetic fixture**, không tự duyệt tài liệu y khoa.
- Riêng companion dùng synthetic-only local runtime để seed hai FAQ giả. PostgreSQL database `rag_litellm_demo`, bucket `rag-litellm-demo`, collection `litellm_demo_gateway_v1`, tenant `litellm-synthetic-demo`. Không trộn vector Ollama với collection SentenceTransformers cũ.
- RAG thật trên 18800 vẫn `ingestion_only`, `restricted/blocked`: **5 tài liệu draft và 39 vector không thay đổi**. Demo có **2 tài liệu/2 vector 1024 chiều**. Không có thao tác approve/promote corpus thật.
- Training, Care/Core clinical và model release flags vẫn tắt. Mọi DAG paused; số training DAG run bằng 0.

## Kết quả

- HTTP FE/Core/Care/Mongo regression: **25 ca pass**.
- Chrome RAG/LiteLLM E2E: **6 ca pass**, gồm login, hai câu trả lời/citation thực, unauth/clinical/tenant denial và không gọi gateway trực tiếp từ browser.
- Core: **75 unit pass**, typecheck/lint pass (một warning `MinLength` có sẵn). FE: **44 test**, typecheck/lint/build pass.
- Adapter + synthetic-boundary Python: **20 test pass**, Ruff pass. Chưa chạy lại full AI suite/GitHub CI cho các thay đổi staging mới; kết quả full Linux 548/10 ở runbook trước là của lần tích hợp adapter.
- Prometheus có target `litellm-rag-demo` UP và counter `medicalcare_litellm_demo_requests_total{status="answered"}` thực. API ingestion và Airflow targets UP; Grafana database ok.

[Evidence](staging-evidence.json), [ảnh demo](../../.cache/litellm-staging/browser-rag-demo.png).

## Khởi động/kiểm tra lại

Ollama/LiteLLM phải chạy, cùng profile key trong `.cache/litellm-gateway/runtime.env`. Dùng source đã sửa tại `D:\Project\MedicalCare` và reuse credentials staging:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File integration/litellm/start_staging.ps1
.venv/Scripts/python.exe ai-agent/staging/e2e.py
node ../medicalcare-client/scripts/e2e/staging/litellm.cjs
```

Script không reset database/volume/key, không trigger DAG hoặc đăng ký startup task hệ điều hành. Runtime config/key/log/PID chỉ nằm trong `.cache/litellm-staging`. Restart process demo khi thay model/profile; script giữ process đã ready để tránh làm mất kết nối đang dùng.

Monitoring: [Grafana](http://localhost:13301), [Prometheus](http://localhost:19090), [Airflow](http://localhost:18080). Login monitoring theo [runbook RAG staging](../rag_staging/README.md).


Cập nhật Docker 2026-12-14: ingestion và Skin/Knowledge API đã có container riêng;
Core gateway dùng upstream Docker DNS động và audit volume bền. Companion demo
18802/LiteLLM vẫn là profile riêng, không được đồng nhất với KB y khoa đã duyệt.
Xem [runbook Docker hiện tại](../../../DOCKER.md).
