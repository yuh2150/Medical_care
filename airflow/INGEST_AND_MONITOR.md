# Chạy ingest_data và theo dõi — giữ training/clinical chưa duyệt tắt

> Cập nhật 11/12/2026: đã có deployment staging riêng và batch thật 5 tài liệu/39 chunk-vector, cùng metrics/logs/traces được kiểm chứng. Dùng [runbook đang hoạt động](../integration/rag_staging/README.md) cho endpoint, credential file và lệnh thực tế. Các phần dưới là hướng dẫn cấu hình tổng quát; stack monitor đang nghiệm thu dùng cổng Grafana 13301/Prometheus 19090, không phải stack generic 3301/9090.

## Điều kiện hiện tại

Airflow đã có runtime Python 3.12, scheduler LocalExecutor và metadata PostgreSQL riêng. Base Compose vẫn tắt cả training và ingestion. Override mới chỉ bật ingestion trong scheduler; training giữ `false`, DAG training vẫn paused/manual.

**Cần có Full AI API/RAG đang hoạt động qua HTTPS**, cùng PostgreSQL/schema, S3/MinIO, Qdrant và parser/embedding runtime đã cấu hình. Cổng FE 3330 và gateway Care 15443 không phục vụ `/v1/rag/upload`. Hướng dẫn này không triển khai Full AI API hoặc tạo token giả. Chưa có origin/token thật thì chỉ có thể chuẩn bị cấu hình, chưa chạy upload thành công.

Trên Full AI API giữ `RAG_SYNTHETIC_DEMO_MODE=false`, `RAG_KNOWLEDGE_CLASSIFICATION=restricted`, `RAG_OUTBOUND_LLM_POLICY=blocked`, `AI08_SYNTHETIC_DEMO_ENABLED=false`, `MODEL_RELEASE_OPERATIONS_ENABLED=false`. Care/Core giữ clinical gate false. Không bật graph serving hoặc gọi approve/promote. Với cấu hình bình thường, tài liệu thực bắt đầu `draft`; ingest/index thành công không đồng nghĩa được dùng làm evidence lâm sàng.

## 1. Chuẩn bị tài liệu và kết nối

Đặt PDF/DOCX/TXT UTF-8 vào một thư mục, ví dụ `D:\Knowledge\documents`. Tối đa 100 file/batch, 20MiB/file; PDF tối đa 100 trang. Chỉ dùng tài liệu được phép sử dụng; hồ sơ bệnh nhân cần workflow quyền riêng tư riêng. File phải đọc được bởi Docker Desktop.

Tại workspace, tạo thư mục CA nếu chưa có và sao chép template **chỉ khi chưa có file cấu hình**:

```powershell
cd D:\HOCTAP8\Medical_care
New-Item -ItemType Directory -Force .cache/airflow-staging/rag-tls | Out-Null
if (!(Test-Path .cache/airflow-staging/ingestion.env)) {
  Copy-Item airflow/ingestion.env.example .cache/airflow-staging/ingestion.env
}
notepad .cache/airflow-staging/ingestion.env
```

Điền `RAG_API_ORIGIN`, `RAG_INGEST_TOKEN`, `INGEST_DOCUMENTS_DIR`, `RAG_TLS_DIR`. Token do issuer của AI API cấp, role `service` hoặc `admin`, scope `internal:write`, đúng tenant. JWT đăng nhập Core không mặc nhiên có hiệu lực ở AI API. Không đưa token vào DAG params, XCom, ảnh chụp hoặc git.

Origin phải là HTTPS và truy cập được từ container scheduler. Nếu API nằm trên Windows host, `localhost` trong container không trỏ về Windows: cần hostname được định tuyến đúng (ví dụ `host.docker.internal`) **và hostname đó phải có trong chứng chỉ**. Với CA nội bộ, copy public CA vào `RAG_TLS_DIR`, đặt `RAG_API_CA_FILE=/run/rag-tls/ca.pem`. Không tắt xác minh TLS. Nếu API ở container khác, cần DNS/network hoặc cổng HTTPS đã publish; override không tự nối vào network của API.

## 2. Khởi động Airflow với ingestion override

Các secret Airflow base phải được tạo trước bằng `airflow/prepare.py` theo [runbook](README.md). Khai báo một mảng lệnh để dùng nhất quán trong PowerShell:

```powershell
$af = @(
  'compose',
  '--env-file', '.cache/airflow-staging/runtime.env',
  '--env-file', '.cache/airflow-staging/ingestion.env',
  '-f', 'airflow/docker-compose.yaml',
  '-f', 'airflow/ingestion.override.yaml',
  '--profile', 'airflow'
)
docker @af config --quiet
docker @af up -d --wait postgres airflow-webserver airflow-scheduler
docker @af ps
```

`config --quiet` kiểm tra cấu hình mà không in token. Thư mục bind phải tồn tại; Compose không tự tạo thư mục source rỗng. Nếu chưa có image, chạy `docker build -f airflow/Dockerfile -t medicalcare-airflow:py312 .` trước.

Kiểm tra flag không in credential:

```powershell
docker @af exec -T airflow-scheduler python -c "import os; print('training=',os.environ['MEDICALCARE_TRAINING_ENABLED']); print('ingestion=',os.environ['MEDICALCARE_RAG_INGESTION_ENABLED'])"
```

Kỳ vọng `training=false`, `ingestion=true`. Giữ hai DAG `medicalcare_training_pipeline` và `medicalcare_training_orchestrator_wrapper` paused. Không chạy `staging_check.py` trong mode ingestion: verifier đó cố ý yêu cầu ingestion=false.

## 3. Trigger đúng một batch trong UI

1. Mở http://127.0.0.1:18080. User `staging-admin`, mật khẩu lấy từ file runtime.env cục bộ; không dùng mật khẩu mặc định.
2. Mở DAG **`ingest_data`**, unpause riêng DAG này. Không bật DAG training.
3. Chọn **Trigger DAG** và nhập Configuration; thay tenant bằng tenant của token:

```json
{
  "tenant_id": "hospital-a",
  "dataset_folder": "/opt/airflow/data",
  "dataset_name": "documents"
}
```

`dataset_folder` là đường dẫn trong container, không phải `D:\...`. Override mount thư mục Windows đã chọn vào `/opt/airflow/data/documents`. DAG không có schedule tự động; `max_active_runs=1`.

Luồng: `resolve_config` → `resolve_source_documents` → `parse_and_chunk_documents` → `embed_and_index_chunks` → `persist_ingestion_metadata` → `emit_metrics_summary` → `ingestion_done`. Task parse chỉ chuyển danh sách file; parse/OCR/embedding/index thực sự diễn ra trong canonical API khi upload. Embedding là inference bằng model có sẵn, không train/fine-tune.

## 4. Xem tiến độ và kết quả

- **Airflow Grid/Graph**: xem trạng thái từng task, thời lượng, retry. Mở task → **Logs** để chẩn đoán lỗi. File task log nằm trong named log volume của Airflow.
- **XCom của `embed_and_index_chunks`**: document IDs và trạng thái `prepared`/`indexed`/`deduplicated`. Không có token/body tài liệu trong receipt.
- **XCom của `persist_ingestion_metadata`**: `total_documents`, `documents`, `clinical_approval_performed=false`, status `uploaded_requires_governance_review`. Kiểm tra total lớn hơn 0 và bằng batch mong đợi; batch không có file phù hợp có thể kết thúc mà không upload gì.
- DAG xanh chỉ chứng minh upload/index đã trả receipt thành công. Nó không phê duyệt nguồn, không chứng minh nội dung đúng và không bật clinical retrieval.

CLI bổ sung:

```powershell
docker @af exec -T airflow-webserver airflow dags list-runs -d ingest_data
docker @af logs --tail 100 airflow-scheduler
```

Lỗi thường gặp: `disabled` → scheduler chưa dùng override; 401/403 → token/role/scope/tenant; lỗi TLS/DNS → hostname/CA/network; file không thấy → mount/path; 413/422 → size/format/PDF; 5xx → API/store/parser/embedding. Response lỗi HTTP được runner che body để tránh rò credential: đối chiếu log API được phân quyền. Retry dùng dedup canonical API; batch lỗi giữa chừng không rollback các file đã upload.

## 5. Kết thúc batch và đóng ingestion

Sau khi run hoàn tất, pause riêng DAG:

```powershell
docker @af exec -T airflow-webserver airflow dags pause ingest_data
```

Để gỡ token/data mount khỏi scheduler và khóa ingestion lại, chạy lại **base Compose, không có override**:

```powershell
docker compose --env-file .cache/airflow-staging/runtime.env -f airflow/docker-compose.yaml --profile airflow up -d --wait airflow-scheduler
```

Chỉ thực hiện sau khi task upload đã dừng/kết thúc. Không cần xóa DB/volume. Training vẫn false suốt quy trình. Review tài liệu là workflow độc lập; không gọi approve/promote chỉ để làm DAG xanh.

## 6. Các monitor

Stack hiện có tại `infrastructure/compose/observability.yaml`. Khởi động bằng project riêng để không trộn với Airflow/Core:

```powershell
docker compose -p medicalcare-observability-staging -f infrastructure/compose/observability.yaml up -d
```

| Monitor | URL | Dùng để làm gì |
|---|---|---|
| Airflow | http://127.0.0.1:18080 | DAG/task state, logs, retry, duration và XCom receipt. |
| Grafana | http://127.0.0.1:3301 | Dashboard từ Prometheus, tìm log Loki và trace Tempo nếu đã thu dữ liệu. Cấu hình local hiện dùng `admin`/`admin`. |
| Prometheus | http://127.0.0.1:9090/targets | Kiểm tra scrape target UP/DOWN, HTTP request/error/latency của AI API. |
| Loki | http://127.0.0.1:3100/ready | Backend log; truy vấn qua Grafana Explore. |
| Tempo | http://127.0.0.1:3200/ready | Backend trace; truy vấn qua Grafana Explore. |
| Pushgateway | http://127.0.0.1:9091 | Chỉ có số liệu nếu job chủ động push. DAG hiện chưa push metrics ở đây. |

**Không mặc nhiên có đủ dữ liệu ngay khi container chạy:**

- Prometheus hiện trỏ `host.docker.internal:8000` và `medicalcare-fastapi:8000`. Phải sửa `infrastructure/observability/prometheus.yml` theo Full AI API thực tế và khả năng truy cập từ container. Target HTTPS phải có `scheme: https`, hostname/port đúng, CA tương ứng khi cần; certificate path phải được mount vào Prometheus. Không chèn `RAG_INGEST_TOKEN` vào scrape config: dùng quyền metrics riêng nếu endpoint yêu cầu auth. Bật `METRICS_ENABLED=true` ở API, sau đó kiểm tra Targets là UP.
- Ví dụ block cho public HTTPS, thay hostname bằng endpoint thật:

```yaml
  - job_name: rag-api
    scheme: https
    metrics_path: /metrics
    static_configs:
      - targets: ["rag.example.invalid:443"]
```

- Sau sửa config: `docker compose -p medicalcare-observability-staging -f infrastructure/compose/observability.yaml restart prometheus`.
- Trong Prometheus/Grafana Explore, có thể xem request upload bằng `sum(rate({__name__=~".*_http_requests_total",path="/v1/rag/upload"}[5m]))`; xem lỗi với `status=~"4..|5.."` trên metric đó. Cần có request và ít nhất vài lần scrape mới thấy rate.
- `emit_metrics_summary` hiện chỉ trả dict vào XCom; chưa phát counter số file/chunk hoặc phần trăm batch lên Prometheus. Bộ metric RAG retrieval không thay cho metric ingestion. Dùng Airflow/XCom để xác nhận số tài liệu; không coi Grafana trống là batch thành công/thất bại.
- Airflow chưa cấu hình StatsD/OpenTelemetry exporter nên không tự xuất DAG metrics vào Grafana. Log task Airflow cũng chưa tự được ship sang Loki. Promtail hiện đọc đường dẫn Docker Linux `/var/lib/docker/containers/*/*.log`; trên Docker Desktop không đảm bảo đọc được log engine. Dùng UI task logs trước khi có pipeline log riêng được kiểm chứng.
- Trace chỉ xuất hiện khi Full AI API bật `OTEL_TRACING_ENABLED=true` và gửi tới receiver có thể truy cập. Stack hiện publish cổng gRPC 4317 của Tempo và HTTP 4318 của collector; chọn endpoint khớp protocol/exporter, không dùng DNS service ở một network khác. Khởi động Tempo không tự tạo trace.
- Alert rules hiện là quan sát metric, không có hành động tự retrain hoặc approve tài liệu.

Monitor Compose hiện publish một số cổng trên mọi interface; cấu hình này dành cho máy phát triển cục bộ. Chưa nghiệm thu một hệ thống monitor production hoặc log tập trung hoàn chỉnh. Không dùng lệnh này để cập nhật production.
