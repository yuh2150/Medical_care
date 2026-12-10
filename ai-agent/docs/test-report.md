# Báo cáo kiểm chứng thực tế — 09/12/2026

## AI service và runtime regression

Lệnh cuối đã chạy thành công:

```powershell
$env:PYTHONPATH='src'
.venv/Scripts/python.exe -m pytest tests/care_agent tests/bookings tests/agents tests/rag/test_medical_safety.py tests/rag/test_clinical_governance.py tests/safety -q --tb=short --basetemp=.cache/care-agent-tests-10 --junitxml=ai-agent/docs/pytest-results.xml
```

**181 passed, 3 warnings, 12.73 giây.** Trong đó có 52 trường hợp thuộc service mới.
Báo cáo machine-readable: [pytest-results.xml](pytest-results.xml).
Warning thuộc Starlette/AnyIO deprecation, LangGraph serializer default và Qdrant local payload index.
Không đánh dấu những test khác trong repository là đã chạy.

Coverage gồm routing/capabilities, forwarding đủ 26 tool, role gate, typed arguments, booking confirmation,
slot recheck, duplicate action/replay, cancel/reschedule ownership lookup, emergency priority/blocked confirmation,
Core safety preflight, missing red-flag answers, unknown allergies, session isolation/deletion, encrypted persistence,
TTL purge/restart, atomic race single winner, quotas, prompt-injection permission boundary, receipt validation,
timeout/Backend failure and sanitized errors. Existing selected regressions cover LangGraph supervision,
RAG/citations, medical safety, human review and patient booking boundaries.

Upstream calls trong service tests dùng HTTPX MockTransport; fixture data chỉ nằm trong testing.
Selected existing agent tests use test adapters/local Qdrant. Không gọi LLM/provider/production patient DB thật.

`ruff check` và `ruff format --check` cho source/test mới đều đạt; `compileall` đã chạy thành công khi khởi tạo.
Không cấu hình/thực hiện mypy hoặc pyright trong repository này; không coi compileall là static typecheck.
FastAPI/Pydantic contracts được kiểm tra bằng test và xuất OpenAPI offline.

## Existing Backend

Tại `D:\Project\MedicalCare\medicalcare-core`:

| Check | Kết quả thực tế |
|---|---|
| `npm run typecheck` | Passed |
| `npm run lint` | Passed, 0 errors; 1 warning có sẵn: unused MinLength trong auth/dto/login.dto.ts |
| `npm test -- --runInBand` | 18 suites, 71 tests passed |
| `npm run build` | Passed |
| `npm run test:e2e` | 2 suites, 32 tests passed; MongoMemoryReplSet tạm |

Gateway tests verify missing config, configured target/credential forwarding, no redirects/no write retries and
TLS requirement in production. Existing E2E covers real services/repositories against isolated temporary MongoDB,
appointment transactions, patient consent/revocation and clinical review authorization. Expected error logs in negative
tests (database failure, duplicate registration, refresh replay) did not indicate failing tests.

## Existing Frontend

Tại `D:\Project\MedicalCare\medicalcare-client`:

| Check | Kết quả thực tế |
|---|---|
| `npm run typecheck` | Passed |
| `npm run lint` | Passed |
| `npm test` | 11 files, 44 tests passed |
| `npm run build` | Passed; Next.js compiled và generated 33 static pages |

Updated assistant tests verify unanswered flags, API failures and a second explicit click sending only the server's
immutable confirmation ID. Next.js reported loading its existing `.env.local` during build; no secret values were printed
or modified. No browser manual acceptance test was performed.

## Docker

`docker build -f ai-agent/Dockerfile -t medicalcare-care-agent:verification .` thành công.
Image cuối: `sha256:59c24cb6ae121c36f30b3cc513d2aaa42ceea69fdad7f92422efe1b00cbb929d`.
Dockerfile-specific ignore allowlist excluded `.env`, data/artifacts and unrelated repositories from build context.

Final smoke test ran as the non-root image user with `--network none`, no host data mount and `--rm`:
FastAPI construction/health succeeded, clinical features defaulted off and unauthenticated chat returned 401.
Container test emitted a Starlette testclient/httpx deprecation warning. No production service was started or deployed.

## Các vấn đề phát hiện và đã sửa

- Sandbox Windows không tạo được TestClient socketpair; các test được chạy lại ngoài sandbox qua approval tự động,
  với fake upstream và temporary data only. Initial hangs were stopped.
- Form tests cũ gọi route trực tiếp; đã cập nhật theo gateway contract và thêm test xác nhận hai bước.
- Formatter/lint và import Actor trong test mới đã được sửa trước lần kiểm chứng cuối.
- Pydantic Literal True nhận cả số 1; đã thêm validator để chỉ nhận JSON boolean true và test negative cases.
- Local AI guard không bao phủ hết Core intake: đã tái sử dụng Core check_red_flags trước routing, kèm chia đoạn
  chồng lấn cho tin nhắn dài để giữ giới hạn DTO Core mà không bỏ qua phần cuối.

## Chưa được xác minh

Không có live FE → Core → orchestration → Core → LLM end-to-end với cấu hình production.
Chưa chạy load/performance assessment, distributed deployment, external notification delivery, medical expert evaluation
hoặc security certification. Không tự áp dụng database index/migration, đổi `.env`, restart application containers hay deploy.
Các mục còn thiếu và lý do được liệt kê trong [implementation.md](implementation.md) và [README](../README.md).
