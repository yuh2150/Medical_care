# FastAPI Serving API

Muc tieu: mo doc la nho ro API dung lam gi.

## Auth

- Public API dung X-API-Key hoac JWT Bearer neu env set.
- Internal API dung X-Internal-API-Key hoac JWT Bearer neu env set.
- Neu khong set API_KEY/JWT_SECRET/INTERNAL_API_KEY thi auth pass-through.

## Public endpoints (prefix /v1)

### POST /v1/predict
Upload 1 image va nhan ket qua ngay.

Request (multipart form):

```bash
curl -X POST http://localhost:8000/v1/predict \
  -H "X-API-Key: <key>" \
  -F "file=@sample.jpg"
```

Response (example):

```json
{
  "input_uri": "s3://medicalcare/predict/123/sample.jpg",
  "predictions": {"pred_label": "nv", "prob_nv": 0.92},
  "duration_ms": 45.3
}
```

### POST /v1/jobs
Tao batch job, Celery worker xu ly async.

```bash
curl -X POST http://localhost:8000/v1/jobs \
  -H "X-API-Key: <key>" \
  -F "file=@sample.jpg"
```

Response:

```json
{
  "job_id": "<uuid>",
  "status": "queued",
  "input_uri": "s3://medicalcare/inference/<job_id>/sample.jpg",
  "created_at": "2024-01-01T00:00:00Z"
}
```

### GET /v1/jobs/{job_id}

```bash
curl http://localhost:8000/v1/jobs/<job_id> -H "X-API-Key: <key>"
```

Response:

```json
{
  "job_id": "<uuid>",
  "status": "completed",
  "updated_at": "2024-01-01T00:10:00Z",
  "error_message": null
}
```

### GET /v1/jobs/{job_id}/result

```bash
curl http://localhost:8000/v1/jobs/<job_id>/result -H "X-API-Key: <key>"
```

Response:

```json
{
  "job_id": "<uuid>",
  "status": "completed",
  "predictions": {"pred_label": "nv", "prob_nv": 0.92},
  "report_uri": "",
  "updated_at": "2024-01-01T00:10:00Z"
}
```

## Health/ops endpoints

- GET /health
- GET /health/live
- GET /health/ready
- GET /metrics

/health/ready se load MLflow model de kiem tra readiness.

## Internal endpoints (prefix /internal)

### POST /internal/models/reload
Reload model cache, co the set MODEL_URI hoac MODEL_NAME + MODEL_ALIAS.

```bash
curl -X POST http://localhost:8000/internal/models/reload \
  -H "X-Internal-API-Key: <key>" \
  -H "Content-Type: application/json" \
  -d '{"model_name": "ham10000-vit", "model_alias": "champion"}'
```

### POST /internal/models/promote
Gan alias va (optional) stage transition.

```bash
curl -X POST http://localhost:8000/internal/models/promote \
  -H "X-Internal-API-Key: <key>" \
  -H "Content-Type: application/json" \
  -d '{"model_name": "ham10000-vit", "model_version": "12", "alias": "champion", "stage": "Production"}'
```

### POST /internal/models/switch
Override model uri/alias tam thoi.

### POST /internal/train
Trigger training job (placeholder workflow).

### GET /internal/debug/model
Debug current model status.

## Model loading theo alias

- Uu tien MODEL_URI neu duoc set.
- Neu khong, dung MODEL_NAME + MODEL_ALIAS (mac dinh champion).
- Internal endpoints co the override trong runtime (switch/reload).

## Batch flow tom tat

1. /v1/jobs upload file -> S3
2. Tao row trong Postgres (inference_jobs)
3. Celery worker load MLflow model, predict, update job
4. Ket qua doc qua /v1/jobs/{job_id}/result
