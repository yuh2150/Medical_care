# Observability

Muc tieu: nho ro metrics/logs/traces va cach doc dashboard.

## Metrics hien co

Namespace = SERVICE_NAME (dau - duoc thay bang _).

HTTP:
- <ns>_http_requests_total
- <ns>_http_request_latency_seconds
- <ns>_http_request_errors_total

Inference:
- <ns>_ml_inference_seconds
- <ns>_ml_inference_total

Prediction:
- <ns>_ml_prediction_total
- <ns>_ml_prediction_confidence

Model performance:
- <ns>_ml_model_accuracy
- <ns>_ml_model_f1
- <ns>_ml_model_recall
- <ns>_ml_model_topk_accuracy

Queue:
- <ns>_ml_queue_length

Drift:
- <ns>_ml_data_drift_share
- <ns>_ml_data_drift_passed
- <ns>_ml_prediction_drift_score
- <ns>_ml_prediction_drift_passed

## Logs di dau

- JSON logs to stdout (structlog + OTEL correlation).
- promtail push docker logs -> Loki.
- audit log (internal actions): logs/audit.log.

## Traces di dau

- OTEL -> otel-collector -> Tempo.
- FastAPI va Celery duoc instrument.

## Dashboards

Grafana provisioning: infra/observability/grafana/dashboards/medicalcare-ml-system.json

Sections goi y:
- HTTP health (RPS, error rate, latency)
- Inference performance (p95 latency, success rate)
- Model quality (accuracy/f1/recall)
- Drift (data + prediction)
- Queue length (Celery)

## Alerts

Tu infra/observability/alert_rules.yml:

- HttpLatencyP95High: p95 HTTP > 1s trong 5m
- InferenceLatencyP95High: p95 inference > 0.5s trong 5m
- HttpErrorRateHigh: error rate > 5% trong 10m
- DataDriftHigh: drift share > 0.3 trong 10m
- PredictionDriftHigh: drift score > 0.2 trong 10m

## Y nghia metrics (tom tat)

- HTTP: theo doi suc khoe API va thuong goi.
- Inference: do latency + ti le success.
- Prediction: phan bo label + confidence.
- Drift: theo doi bien dong data/prediction theo thoi gian.
