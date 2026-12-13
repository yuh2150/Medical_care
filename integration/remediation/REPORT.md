# Kết quả khắc phục P0/P1 — cập nhật 11/12/2026

Đã nối FE → Core → Care AI Service và kiểm thử trên **staging cục bộ cô lập**, tại http://127.0.0.1:3330/ai-assistant. Không có thông tin truy cập staging từ xa trong phiên làm việc nên kết quả này không được coi là nghiệm thu môi trường staging dùng chung.

Cập nhật mới: batch RAG thật và monitor API/Airflow đã được nghiệm thu riêng trên staging cục bộ; xem mục cuối và [runbook RAG đang hoạt động](../rag_staging/README.md). Kết quả 10/12 bên dưới là lịch sử các vòng trước, được bổ sung bởi kiểm thử 11/12.

AI nằm ở `D:\HOCTAP8\Medical_care`; FE/BE được sửa trực tiếp ở `D:\Project\MedicalCare`. Đã push các commit review theo chấp thuận của người dùng; cả ba CI GitHub xanh (chi tiết mục cuối). Không train model, không đổi checkpoint hoặc medical approval, không bật clinical, không deploy production.

## Trạng thái theo báo cáo audit

| Mức | Vấn đề | Kết quả và giới hạn |
|---|---|---|
| P0 | AI chưa nối deployment FE/BE | **Đã sửa và kiểm thử staging**: image Core/FE mới, Care image riêng, Next rewrite, gateway JWT, TLS xác thực CA ở cả Node/httpx, Mongo replica set/database riêng. Production không được cập nhật. |
| P0 | Skin/OOD fail, tài liệu y khoa pending, KG chưa duyệt | **Giữ chặn release**. Core và AI cùng tắt clinical; direct call kể cả admin bị từ chối. Không hạ threshold, không tự duyệt dữ liệu. Đây vẫn là điều kiện chưa đạt, không ghi nhận đã sửa chất lượng model. |
| P1 | FE chat/audio contract lỗi | **Đã sửa**: assistant page/widget dùng contract Care được hỗ trợ; bỏ controls và rewrites legacy; tìm bác sĩ tự nhiên trả dữ liệu Core. Tab clinical phụ thuộc catalog server. |
| P1 | `/train`, helper và `/predict` giả | **Đã retire**: legacy 410, internal train 503, không tạo receipt giả. Reload/switch/promote model mặc định 503 cho đến khi có workflow release được duyệt. |
| P1 | Booking chưa durable idempotency | **Đã sửa tại Core**: receipt có unique sparse index, gắn actor/payload, commit cùng transaction reserve slot; cùng key trả cùng lịch, khác payload 409. Qua kiểm thử đồng thời. **Giới hạn:** Care SQLite/quota vẫn single-instance, chưa đủ điều kiện scale nhiều replica. |
| P1 | Relation precision/linking chưa đủ | **Giữ research lane/emission blocked**. Không train lại hay thay approval để mở tính năng. Cần đánh giá và kiểm duyệt độc lập trước clinical release. |
| P1 | Hai bộ threshold khác nhau | **Đã sửa**: factory evaluation đọc trực tiếp acceptance JSON hiện có; report gate ghi SHA256 threshold. YAML được đồng bộ và có regression test. AUC thiếu không được bỏ qua; latency 122,1ms bị fail, 122ms giữ đúng giới hạn 122ms hiện có. Không chạy lại model evaluation/calibration. |
| P1 | MLflow aliases/serving identity chưa thống nhất | **Chặn mutation mặc định**, không tự tạo champion alias cho model fail gate. Việc đồng nhất lifecycle/approved serving identity vẫn cần model đã đạt và được duyệt; chưa ghi nhận đã hoàn tất. |
| P1 | Backup import hỏng, chưa restore | **Đã sửa và diễn tập thật** PostgreSQL/MinIO/Qdrant trên store tmpfs riêng, dữ liệu giả. Exact keys, metadata, vector config, checksum/path validation; restore yêu cầu target trống và môi trường recovery rõ ràng. Chưa phải DR toàn hệ thống; xem runbook. |
| P1 | CI thiếu, CD không phụ thuộc CI, Care chưa build | **Đã thêm và kiểm tra cục bộ**: CI hai APP; reusable CI có job Airflow và delivery contracts. Actionlint/ShellCheck, Helm staging/prod lint/render và negative missing-secret test pass. CD kiểm tra input trước publication, cần opt-in riêng, environment/credential riêng, atomic rollout và readiness bắt buộc. Chưa push/chạy workflow GitHub hoặc cấu hình protection rules từ xa; chưa chứng minh toàn bộ build Full AI image Linux nặng. |
| P1 | Grafana conflict, Airflow Python lệch | **Đã sửa và kiểm thử**: Grafana loopback 3301; image Airflow 2.11.2/Python 3.12 ghim digest, dependency riêng, pip check pass. Webserver/scheduler/PG staging healthy; scheduler chạy duy nhất DAG validation thành công rồi pause lại. Cả 4 DAG manual/paused, 8 entrypoint training/ingestion bị chặn trước nghiệp vụ. Không train. |
| P1 | README dùng đường dẫn/entrypoint không tồn tại | **Đã sửa**: canonical `infrastructure/compose`, Care/API entrypoints và hướng dẫn staging; bỏ lệnh Streamlit không có và startup training khỏi quick start. |

## Kiểm thử kết nối staging

- **25 ca HTTP E2E pass** qua Next, Core, TLS, AI và Mongo thật, không mock upstream. Bao gồm auth, clinical gate cả hai phía, tìm bác sĩ, ownership/conversation isolation, staging không reserve slot, confirm/replay, idempotency bền vững, restart AI giữ state, hai request đồng thời, reschedule/cancel và emergency preemption.
- **5 ca Chrome E2E pass**: login UI thật, tìm bác sĩ tự nhiên, preview, xác nhận booking tạo receipt thật, không legacy calls/clinical controls/JavaScript errors/HTTP 5xx trong luồng được kiểm tra.
- Nguồn: [API evidence](evidence/e2e-results.json), [browser evidence](evidence/browser-results.json), [ảnh staging tổng hợp](../../.cache/care-staging/browser-staging.png).

## Kiểm thử hồi quy

- AI: **135 test pass** (`tests/unit`, `tests/care_agent`, medical safety/governance) và **4 test release-threshold pass** bổ sung; tổng 139. Ruff theo phạm vi CI pass; compile và diff whitespace pass. Runner Windows trong sandbox bị treo ở socketpair của asyncio; đã chạy lại ngoài sandbox và pass, không sửa code để né kiểm thử.
- Core: **72 unit + 32 E2E pass**; typecheck, build image pass; lint không lỗi, còn 1 warning `MinLength` chưa dùng trong login DTO có sẵn.
- FE: **44 test pass**; typecheck, lint và Next image build pass.

## Kiểm thử recovery

- **6 kiểm tra pass** trên PostgreSQL 16, MinIO và Qdrant 1.13.6 thật: SQL rows, hai key `a/b` và `a__b` không đè nhau, object metadata, named vectors/DOT distance, document identity xuyên store, từ chối restore lên target đã có dữ liệu.
- [Recovery evidence](evidence/recovery-results.json). Container diễn tập tmpfs đã được dọn. Client Qdrant 1.19.1 có cảnh báo lệch phiên bản với server cache 1.13.6; các operation diễn tập pass, chưa chứng minh mọi topology/version.
- Giới hạn và lệnh tái hiện: [STAGING_RUNBOOK.md](../../ai-agent/STAGING_RUNBOOK.md). Backup cần dừng writers; restore xuyên store không có distributed transaction. Chưa bao gồm DR của Mongo/Care keys-state/Neo4j/OpenSearch/MLflow.

Các mục chờ medical approval, model đạt gate, shared-state scaling và remote CI/environment protection vẫn chưa hoàn tất. Airflow orchestration Python 3.12 đã được kiểm chứng; execution của workload training có duyệt vẫn cần runtime ứng dụng riêng, không thuộc lần nghiệm thu này. Không có thay đổi production nào được phát hành.

## Kiểm thử bổ sung — Airflow/CI/CD và hướng dẫn KB

- **525 test AI pass, 10 skip** theo full suite (các integration yêu cầu Postgres/checkpointer/Helm CLI riêng bị skip; Helm đã được kiểm tra độc lập bằng container). Có 23 test mới cho execution guards, tenant/path upload và release preflight/policy. Không có model training hay inference checkpoint trong các kiểm tra mới.
- Core chạy lại typecheck/lint, **72 unit + 32 E2E pass**; FE chạy lại typecheck/lint và **44 test pass**. Core vẫn còn một warning `MinLength` chưa dùng có sẵn. Actionlint workflow cả hai APP pass.
- [Airflow evidence](evidence/airflow-results.json): 4 DAG parse/serialize, 8 execution boundaries bị chặn, web/scheduler/PostgreSQL healthy, runtime smoke chạy qua scheduler thật, mọi DAG paused sau kiểm tra, không có non-validation DAG run.
- [Delivery evidence](evidence/delivery-results.json): workflow Actionlint/ShellCheck pass; Helm staging/prod lint/render pass; cấu hình không có runtime secret bị từ chối. Không gửi cluster request. `uv lock --check`, Ruff, compile pass.
- CI Airflow Docker build và lệnh smoke offline đã được thực thi thật trên Linux container. Hosted GitHub Actions chưa được chạy vì thay đổi chưa push. Full AI image có tập dependency GPU/CUDA rất lớn; lần này chỉ chạy BuildKit Dockerfile check (pass), chưa thực hiện cài dependency/build toàn bộ image đó trên Linux, không ghi nhận tất cả job hosted CI đã xanh. Care image build pass; các image Core/FE staging đã build ở vòng tích hợp. [Kết quả hồi quy](evidence/regression-results.json).
- CD yêu cầu `ENABLE_STAGING_DEPLOY`/`ENABLE_PRODUCTION_DEPLOY`, các environment tương ứng, secret `STAGING_KUBE_CONFIG`/`PRODUCTION_KUBE_CONFIG`, và readiness URL `STAGING_SMOKE_TEST_URL`/`PRODUCTION_SMOKE_TEST_URL`. Preflight fail trước khi publication/deploy nếu thiếu hoặc sai cấu hình. Chưa thay repository variables/secrets/protection settings từ xa.
- [Airflow runbook](../../airflow/README.md) và [danh mục agent + upload KB/RAG](../../ai-agent/AGENTS_AND_KNOWLEDGE_GUIDE.md) đã bổ sung. Upload dùng Full AI API `/v1/rag/upload`, chưa có upload UI trên staging Care. Clinical assistant, model release và KG serving chưa được mở thêm.

## Batch RAG thật và monitoring — 11/12/2026

- **5 tài liệu thật có provenance/quyền sử dụng → 39 chunk PostgreSQL → 39 vector BGE-M3 (1024 chiều)**; Docling parser và local pretrained embedding thực. Scheduler Airflow chạy cả 7 task thành công qua canonical HTTP upload, gateway TLS có xác minh CA, S3/MinIO/Qdrant/PostgreSQL staging riêng; không mock upstream.
- Hash 5 raw object khớp manifest upload, 5 normalized object tồn tại; chunk ID khớp vector ID. Cả 5 document `draft/restricted`, không retrievable theo governance. Upload trùng dedup không tăng document/vector; 401/403 cho unauth/wrong tenant. Ingestion-only deployment không expose chat/train/predict/approve/promote.
- Prometheus scrape API/Airflow UP; counter upload/chunk/dedup và duration thực. StatsD có heartbeat và 6 worker task successes; task EmptyOperator thứ 7 hoàn tất bằng scheduler fast-path, không được cộng giả vào worker counter. Loki nhận file log API/task Airflow từ mount read-only; Tempo có trace upload; Grafana dashboard 7 panel được kiểm chứng bằng Chrome và data queries thực.
- Sửa DNS metadata Airflow sang alias riêng để tránh xung đột `postgres` trên mạng RAG; sửa Loki volume ownership và WAL path. Canonical upload dùng worker thread, giúp health/metrics tiếp tục đáp ứng khi parsing/embedding.
- Sau batch: mọi DAG paused, training=false, ingestion=false, uploader token gỡ khỏi scheduler và không có training DAG run. Checkpoint/model weight, approval corpus gốc và clinical flags không thay đổi. API ingestion-only vẫn chạy, yêu cầu auth; batch mới cần opt-in riêng.
- Full regression mới: **532 pass, 10 skip**; Ruff/compile pass. Không có hosted CI hoặc deploy production mới. [Evidence mới](evidence/rag-batch-monitoring-results.json), [runbook/URL/login file](../rag_staging/README.md), [ảnh dashboard](../../.cache/rag-staging/grafana-staging.png).
- Đây là API canonical ingestion-only chạy bằng Python environment trên host, được TLS gateway container bảo vệ, không phải chứng nhận Full AI/GPU monolith image. Chưa có Alertmanager/notification routing, HA/DR production hoặc serving clinical được duyệt. Qdrant client/server hiện có warning lệch minor version; topology và các operation batch đã pass, chưa chứng nhận mọi phiên bản.

## Full AI image và CI/CD — 11/12/2026

Full API CPU image đã build thật (3,06 GB, non-root), boot/auth/metrics/release-hold pass; readiness 503 khi thiếu approved model. Linux CI cùng lệnh workflow: **532 pass, 10 skip**; audited checkpoint/dataset checks riêng: **15 pass**. Actionlint/Helm pass, không gửi cluster request. Không train hoặc bật clinical. Xem [chi tiết, lệnh chạy và phạm vi kiểm thử](FULL_AI_CI.md). Các kết luận cũ chưa build Full AI image ở mục lịch sử đã được thay thế bởi kết quả này.

GitHub-hosted CI **chưa chạy**: auto-review từ chối push source lên ba repo public khi chưa có chấp thuận công khai payload. Chỉ chuẩn bị commit local; chưa push/merge/publish/deploy. Các gate model/data/clinical và HA/DR vẫn chưa hoàn tất.

## Nghiệm thu GitHub Actions — 11/12/2026

Sau khi được người dùng chấp thuận rõ ràng, đã push đúng ba nhánh review public và theo dõi tới khi **cả ba workflow success**. Không cần sửa lỗi CI sau push:

- [AI CI](https://github.com/yuh2150/Medical_care/actions/runs/48743807050), commit `8a40dd5`: delivery contracts, Airflow runtime/smoke, Full AI Linux image/lint/import/532 pass + 10 skip/runtime boot smoke/Care image build pass.
- [Core CI](https://github.com/yuh2150/medicalcare-core/actions/runs/48743822205), commit `c2179d6`: typecheck/lint, 72 unit + 32 E2E, build pass.
- [Client CI](https://github.com/yuh2150/medicalcare-client/actions/runs/48743827182), commit `303916b`: typecheck/lint, 44 test, build pass.

[Hosted evidence](evidence/github-ci-results.json), [Full AI smoke artifact](evidence/github-full-ai-smoke-results.json), [chi tiết](FULL_AI_CI.md). Giới hạn trước đó về thiếu chấp thuận push/hosted CI đã được giải quyết. Không merge, không train, không bật clinical/model release, không publish image hoặc deploy production. Các gate model/data/clinical và HA/DR vẫn còn. Báo cáo/bằng chứng mới sau CI lưu cục bộ; chưa push thêm commit tài liệu.
