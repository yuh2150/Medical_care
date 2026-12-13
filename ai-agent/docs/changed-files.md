# Danh sách file bàn giao

## AI workspace: D:\Project\MedicalCare\medicalcare-ai

Các đường dẫn hiện tại sau khi thống nhất cấu trúc agent:

- `src/medical_ai/care_agent/__init__.py`
- `src/medical_ai/agents/domain/chat.py`: typed request/response và 26 tool names.
- `src/medical_ai/care_agent/backend.py`: fixed Core API client, verified profile, sanitized errors/receipt checks.
- `src/medical_ai/agents/memory/`: encrypted TTL state, session/patient context và atomic confirmation claim.
- `src/medical_ai/agents/supervisor/`, `graph/workflow.py`: router, planner và confirmation workflow.
- `src/medical_ai/agents/specialized/`: Booking, Health Check, Clinical Assistant specialists.
- `src/medical_ai/agents/tools/`, `policies/`, `services/`: catalog, quyền/xác nhận/cấp cứu và port gọi Core.
- `src/medical_ai/agents/infrastructure/openai_planner.py`: LiteLLM/OpenAI-compatible adapter.
- `src/medical_ai/care_agent/api.py`: FastAPI service factory, auth, quota, endpoints.
- `tests/care_agent/test_care_agent.py`: service, security, contract, persistence và concurrency tests.
- `tests/care_agent/test_migration_contract.py`: giữ OpenAPI và state chờ xác nhận trước refactor.
- `docs/agents-architecture.md`: cây thư mục, ranh giới phụ thuộc và mapping sau khi gộp.
- `ai-agent/.env.example`, `.gitignore`, `requirements.txt`, `Dockerfile`, `Dockerfile.dockerignore`, `compose.yml`.
- `ai-agent/README.md`, `export_openapi.py`.
- `ai-agent/docs/implementation.md`, `safety.md`, `changed-files.md`, `test-report.md`, `openapi.json`, `pytest-results.xml`.
- Bộ script cài đặt một lần, payload TS/TSX và backup `.before` đã được xóa sau khi xác nhận không còn được sử dụng. Source đang chạy được duy trì trực tiếp trong Core và FE bên dưới.

## Existing Core: D:\Project\MedicalCare\medicalcare-core

- **Mới:** `src/modules/assistant/assistant-agent.controller.ts`.
- **Mới:** `src/modules/assistant/assistant-agent.controller.spec.ts`.
- **Sửa tối thiểu:** `src/modules/assistant/assistant.module.ts`: import/register controller.

Không sửa entity/schema/DTO/service/repository nghiệp vụ, không thêm migration/index.

## Existing FE: D:\Project\MedicalCare\medicalcare-client

- **Mới:** `src/components/pages/CareAgentPanel.tsx`.
- **Sửa:** `src/components/pages/AIAssistantPage.tsx`: import và render panel.
- **Sửa:** `src/components/pages/AssistantToolsPanel.tsx`: chuyển thực thi tool qua gateway, nút xác nhận server action,
  export/tái sử dụng renderer và nhãn hiển thị, ẩn ID điều phối.
- **Sửa:** `test/assistant-tools.test.tsx`: contract gateway và kiểm thử xác nhận hai bước.

Build artifacts trong `dist`/`.next`, cache kiểm thử và image Docker verification là đầu ra kiểm chứng, không phải source bàn giao.
Các thay đổi FE/BE đã tồn tại trước lượt làm việc được giữ nguyên; danh sách trên chỉ ghi những file sửa trong lượt này.
