# RAG batch thật và monitoring staging — 11/12/2026

Đã chạy một batch qua **scheduler Airflow thật → TLS → canonical RAG upload → Docling → BGE-M3 → PostgreSQL/S3/Qdrant**. Không mock upstream, không dùng embedding giả, không train/fine-tune model và không gọi approval/promotion/generation.

## Kết quả đã nghiệm thu

- 5 tài liệu thật trong corpus có quyền sử dụng được kiểm chứng: MedlinePlus diabetes, asthma, hypertension, tuberculosis và NCI prevention. Bản gốc corpus/manifest hiện có được giữ nguyên; bản upload có attribution/source URL và hash riêng, ghi trong `.cache/rag-staging/batch.json`.
- 7 task của `ingest_data` success; **39 chunk PostgreSQL = 39 point Qdrant**, mỗi vector 1024 chiều từ BGE-M3 local pretrained. Docling xử lý nội dung thật; S3 có 5 bản raw và 5 bản normalized, hash raw khớp manifest upload.
- Cả 5 document là `draft/restricted`, không retrievable theo governance. Không sửa approval của corpus cũ, không phát hành kết quả lâm sàng.
- Upload lại trả `deduplicated`, không sinh thêm document/vector. Request thiếu token trả 401, sai tenant trả 403. Deployment ingestion-only không có route chat, model prediction, train hoặc approve/promote.
- Prometheus scrape API qua TLS xác thực CA và scrape StatsD exporter thành công. Có counter upload/index/dedup, chunk count, histogram thời gian; Airflow heartbeat và task success/duration thực.
- Loki nhận **file log API** và **file task log `ingest_data`** từ volume được mount read-only; không phụ thuộc đường dẫn nội bộ Docker Desktop. Tempo nhận trace upload thực. Grafana dashboard 7 panel được provision, đăng nhập và query dữ liệu qua Chrome thành công.
- Sau batch: mọi DAG paused, ingestion=false, training=false, token upload bị gỡ khỏi scheduler, số DAG run training bằng 0. API vẫn chạy để quan sát và phục vụ upload có xác thực; batch mới cần thao tác opt-in riêng.

[Evidence dữ liệu/monitor](../remediation/evidence/rag-batch-monitoring-results.json), [ảnh dashboard](../../.cache/rag-staging/grafana-staging.png). Các con số counter là tích lũy trong lifetime của process/exporter; dedup probe có thể tăng khi chạy lại verifier. EmptyOperator hoàn tất trong scheduler fast-path: Airflow có 7 task success nhưng native worker success counter là 6 Python task.

## Mở giao diện đang chạy

| Dịch vụ | URL |
|---|---|
| Airflow | http://127.0.0.1:18080 |
| Grafana dashboard | http://127.0.0.1:13301/d/rag-airflow-staging |
| Prometheus targets | http://127.0.0.1:19090/targets |
| Loki readiness | http://127.0.0.1:13100/ready |
| Tempo readiness | http://127.0.0.1:13200/ready |
| RAG HTTPS readiness | https://localhost:18443/health/ready |

Airflow: user `staging-admin`, mật khẩu ở field `AIRFLOW_ADMIN_PASSWORD` trong `.cache/airflow-staging/runtime.env`. Grafana: user `staging-admin`, mật khẩu ở `GRAFANA_PASSWORD` trong `.cache/rag-staging/runtime.env`. Đây là credential staging ngẫu nhiên, không phải `admin/admin`. Không chép file env/token vào báo cáo/git. HTTPS dùng CA riêng `.cache/rag-staging/tls/ca.pem`; không tắt TLS verification.

Trong Grafana: dashboard **Staging → RAG and Airflow staging**; Explore chọn datasource `RAG staging Loki` hoặc `RAG staging Tempo` để truy vấn log/trace. Log query: `{job="rag-api"}` và `{job="airflow-task"}`. Trace search theo `service.name=rag-staging-api` và `http.route=/v1/rag/upload`.

## Khởi động lại sau khi Docker/máy tính dừng

```powershell
cd D:\Project\MedicalCare\medicalcare-ai
./integration/rag_staging/start.ps1
```

Script chỉ khởi động project `medicalcare-rag-staging`, Airflow staging và API ingestion ở loopback, không trigger DAG. Nó reuse credential/volume/model/corpus đã tạo. Lần đầu cần image Airflow đã build theo `airflow/README.md`, môi trường Python hiện có và local model `artifacts/models/bge-m3`.

Cập nhật 2026-12-14: API ingestion chạy bằng image Full AI CPU trong Compose,
factory vẫn là `medical_ai.bootstrap.rag_ingestion:create_app` và chỉ mở route ingestion.
Gateway gọi `ingestion-api:8000` qua Docker DNS động; không cần daemon Python trên host.
Model mount read-only, audit có named volume riêng. Profile `skin-research` mở thêm
`ai-api:8001` ở host port 18808, giữ nguyên clinical/model release holds.
Xem [runbook Docker chung](../../../DOCKER.md) và báo cáo mới; các số liệu ngày
11/12 phía trên là bằng chứng lịch sử, không bị ghi đè.

## Chạy batch tiếp theo một cách có kiểm soát

Batch đang chuẩn bị chỉ chứa 5 tài liệu trên. Không thay/copy nội dung mới vào thư mục này mà vẫn dùng manifest cũ; muốn corpus khác phải lập manifest/provenance và tenant/phạm vi tương ứng. Chạy lại nguyên batch sẽ dedup, không train hoặc tự approve.

```powershell
.venv/Scripts/python.exe -m integration.rag_staging.refresh_token
docker compose --env-file .cache/airflow-staging/runtime.env --env-file .cache/rag-staging/airflow.env -f airflow/docker-compose.yaml -f airflow/ingestion.override.yaml -f integration/rag_staging/airflow.override.yaml --profile airflow up -d --wait postgres airflow-webserver airflow-scheduler
.venv/Scripts/python.exe -m integration.rag_staging.run_batch
```

Token uploader local có hạn 12 giờ, tenant-bound, chỉ role service/scope upload/read; không có review/clinical approval scope. `refresh_token` chỉ chấp nhận issuer và origin staging riêng này. CA có hạn 30 ngày; gia hạn CA/key là thao tác vận hành riêng, không tự xoay key đang dùng.

Sau khi run hoàn tất, khóa ingestion và gỡ token khỏi scheduler:

```powershell
docker compose --env-file .cache/airflow-staging/runtime.env -f airflow/docker-compose.yaml -f integration/rag_staging/airflow.override.yaml --profile airflow up -d --wait postgres airflow-webserver airflow-scheduler
.venv/Scripts/python.exe -m integration.rag_staging.verify
.venv/Scripts/python.exe -m integration.rag_staging.finalize
```

Verifier đối soát raw/normalized/hash/chunk/vector/governance, gửi dedup/negative-auth probes và query các backend monitor thật. Nó không chạy DAG, không approve tài liệu, không chạy model skin. Kết quả API processing latency và stage log không chứa body tài liệu hoặc token. Không chạy `airflow/staging_check.py` khi đang mở ingestion: verifier cũ yêu cầu gate ingestion=false và mode smoke riêng.

## Các sửa đổi kỹ thuật và giới hạn

- Upload canonical chạy parser/embedding trong worker thread, giúp event loop tiếp tục phục vụ health/metrics trong lúc ingest. Observer tùy chọn thêm telemetry dùng chung cho cả Full AI API nếu được wire vào container; ingestion-only factory đã wire observer này.
- Metadata Airflow dùng alias riêng `airflow-metadata` để không bị DNS `postgres` của RAG stack trỏ nhầm khi nối network.
- Loki có WAL/compactor path trong volume staging và init ownership đúng UID; runtime Loki không cần chạy root. Log shipper chỉ đọc hai nguồn log staging được chỉ định.
- Full regression: **532 pass, 10 skip**. Các test mới xác nhận threadpool, counter/chunk dedup và startup từ chối bật training/clinical/model-release. Ruff/compile và kiểm tra browser dashboard pass.
- Qdrant client 1.19.1 cảnh báo lệch cached server 1.13.6; mọi thao tác ingest/scroll/count/dedup và hash/ID reconciliation đã pass trong topology này, chưa chứng nhận mọi version/topology.
- Chưa triển khai Alertmanager hay gửi email/SMS/Slack cảnh báo. Prometheus đã load rule về scrape/API-ingest errors; đây là rule quan sát, không có hành động retrain/approve. Monitoring này không thay nghiệm thu HA, DR toàn hệ thống hoặc production.
- Không có hosted GitHub Actions/deploy production mới. Full AI monolith image, clinical/model approval và shared-state scaling vẫn là hạng mục riêng. Model checkpoint và corpus approvals không bị thay đổi.
