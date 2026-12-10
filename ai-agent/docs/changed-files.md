# Danh sách file bàn giao

## AI workspace: D:\HOCTAP8\Medical_care

Tất cả file dưới đây là mới; không sửa source AI có sẵn:

- `src/medical_ai/care_agent/__init__.py`
- `src/medical_ai/care_agent/schemas.py`: typed request/response và 26 tool names.
- `src/medical_ai/care_agent/backend.py`: fixed Core API client, verified profile, sanitized errors/receipt checks.
- `src/medical_ai/care_agent/store.py`: encrypted TTL state và atomic confirmation claim.
- `src/medical_ai/care_agent/service.py`: supervisor, shared tool registry, confirmation workflow.
- `src/medical_ai/care_agent/agents.py`: Booking, Health Check, Clinical Assistant specialists.
- `src/medical_ai/care_agent/api.py`: FastAPI service factory, auth, quota, endpoints.
- `tests/care_agent/test_care_agent.py`: service, security, contract, persistence và concurrency tests.
- `ai-agent/.env.example`, `.gitignore`, `requirements.txt`, `Dockerfile`, `Dockerfile.dockerignore`, `compose.yml`.
- `ai-agent/README.md`, `export_openapi.py`.
- `ai-agent/docs/implementation.md`, `safety.md`, `changed-files.md`, `test-report.md`, `openapi.json`, `pytest-results.xml`.
- `integration/care-agent/`: guarded one-time integration scripts, initial TS/TSX payloads và README; `.before` backups ignored by Git.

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
