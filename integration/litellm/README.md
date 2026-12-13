# LiteLLM inference cho MedicalCare

**Cập nhật 12/12:** stack đã khởi động lại và nghiệm thu Chrome FE → Core → RAG/LiteLLM bằng FAQ giả. Xem [staging đang chạy, giới hạn và bằng chứng](STAGING.md). Các mục về chưa khởi động stack ở lần tích hợp adapter bên dưới là lịch sử trước đợt nghiệm thu này.

Gateway local: `http://localhost:4001/v1`. Profile đã cấu hình trên máy ở `.cache/litellm-gateway/runtime.env` (git ignored), Virtual Key không nằm trong source hoặc FE. Template không có secret: [gateway.env.example](gateway.env.example).

| Thành phần | Alias gateway | Đường gọi |
|---|---|---|
| Embedding | `bge-m3` | RAG → LiteLLM `/v1/embeddings` → Ollama local |
| LLM | `groq/openai/gpt-oss-20b` | RAG → LiteLLM `/v1/chat/completions` → Groq API |

Đây là alias gateway. Embedding vẫn local, LLM này xử lý qua Groq bên ngoài. Qwen local trả lời được ở probe đầu nhưng sau đó lỗi connection/timeout upstream; profile chọn rõ Groq GPT-OSS-20B đã kiểm thử thay vì cấu hình fallback. Không thay route provider/key/model permission của gateway. Provider LLM khác chỉ cần đổi `RAG_LLM_MODEL` sang alias được Virtual Key cho phép, sau khi xem xét nơi xử lý dữ liệu.

## Kiểm tra kết nối

```powershell
.venv/Scripts/python.exe scripts/check_litellm_gateway.py
# Thêm canonical ingestion/retrieval/generation/citation bằng dữ liệu giả, store memory độc lập:
.venv/Scripts/python.exe scripts/check_litellm_gateway.py --rag-e2e
```

Kết quả không chứa key/prompt được lưu ở `.cache/litellm-gateway/results.json`. Test dùng câu giả; không ingest vào corpus thật hoặc duyệt tài liệu medical. Profile thực vẫn `blocked/restricted`, training/clinical/model release tắt. Chỉ fixture synthetic riêng của bài smoke được phép sinh câu trả lời; không đổi cấu hình API đang triển khai.

## Dùng trong backend

`ApplicationSettings.from_env()` và `build_embeddings()` đã nối cả Full AI container factory và ingestion-only factory tới adapter được chọn. Dùng profile khi khởi động backend, đồng thời cung cấp các cấu hình database, S3/Qdrant và auth phù hợp từ runbook staging:

```powershell
# Ví dụ nạp gateway profile; không phải lệnh khởi động đủ toàn bộ hạ tầng:
$env:PYTHONPATH='src;.'
.venv/Scripts/python.exe -m uvicorn medical_ai.api.main:app --host 127.0.0.1 --port 8000 --env-file .cache/litellm-gateway/runtime.env
```

RAG production/staging thật vẫn không gửi restricted evidence tới LLM. Không tự bật `approved`, synthetic demo trong staging hoặc clinical để làm cho demo trả lời. Care Supervisor hiện vẫn định tuyến theo luật; thay adapter RAG không tự biến nó thành LLM planner.

`RAG_EMBEDDING_PROVIDER=local` giữ luồng SentenceTransformers cũ. `litellm` dùng cùng adapter/model cho document và query, xác thực Bearer, timeout 60s, batch tối đa 32, kiểm tra index/dimension/non-finite/zero vector và chuẩn hóa L2. Không gửi `encoding_format` vì route Ollama hiện từ chối tham số đó. Lỗi upstream được lọc, không fallback sang model khác.

Không trộn vector Ollama gateway với corpus SentenceTransformers cũ. Collection mới đã được chọn trong profile; khi chuyển corpus thật cần re-index có kiểm soát và metadata/ingestion state riêng hoặc kế hoạch migration rõ ràng. Chỉ đổi collection trong khi giữ receipt dedup cũ không tự tạo lại vector. Batch thực trước đó, approval và collection cũ không bị sửa.

## Phụ thuộc local

LiteLLM/PostgreSQL đang chạy bằng Docker; BGE-M3 chạy bằng Ollama trên Windows. LiteLLM đã cấu hình `http://host.docker.internal:11434`; app host dùng `localhost:4001`. Nếu chuyển app vào container phải cấu hình URL theo Docker network, `localhost` trong container không phải host.

Ollama phải chạy và dùng đúng model store. Máy này có BGE-M3 ở `C:\Users\Admin\.ollama\models`; biến `OLLAMA_MODELS` toàn máy từng trỏ sang thư mục khác trống. Chỉ đặt biến cho process, không thay registry/global environment:

```powershell
$env:OLLAMA_HOST='127.0.0.1:11434'
$env:OLLAMA_MODELS='C:\Users\Admin\.ollama\models'
ollama serve
# Trong terminal khác:
ollama list
ollama ps
```

Không có startup task/service mới được đăng ký. Nếu Ollama đã phục vụ đúng model thì giữ process hiện có. Gateway key/model permission không thay đổi.

## Kết quả nghiệm thu 12/12/2026

Live gateway document/query embedding 1024 chiều, LLM và canonical RAG synthetic/citation/policy-block pass. 16 adapter tests pass; full Linux CI image offline: **548 pass, 10 skip**. Ruff/compile và Actionlint/Helm offline pass. Full host suite bị dừng ở collection, kết quả full suite dùng image Linux. Không chạy lại GitHub CI cho thay đổi lần này và chưa push code mới. [Evidence không chứa secret](evidence.json).

Backend đã có factory/config cho gateway; không khởi động lại toàn bộ RAG/FE/BE staging hoặc migrate corpus thật trong lần tích hợp này.

Tài liệu giao thức: [LiteLLM client setup](https://docs.litellm.ai/docs/proxy/user_keys), [embedding endpoint](https://docs.litellm.ai/docs/embedding/supported_embedding).
