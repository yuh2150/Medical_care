"""Bounded, content-free ingestion telemetry; no source/tenant/token labels."""
from prometheus_client import Counter, Histogram

from medical_ai.platform.observability.logging_config import get_logger


class PrometheusRagIngestionObserver:
    requests = Counter('medical_ai_rag_ingestion_requests_total', 'Validated upload outcomes', ['outcome'])
    chunks = Counter('medical_ai_rag_ingestion_chunks_total', 'New chunks indexed by ingestion')
    duration = Histogram('medical_ai_rag_ingestion_seconds', 'Validated upload processing time',
                         buckets=(0.1, 1, 5, 10, 30, 60, 120, 300))

    def record(self, *, outcome: str, seconds: float, chunks: int = 0):
        if outcome not in {'indexed', 'prepared', 'deduplicated', 'invalid', 'conflict', 'error'}:
            outcome = 'error'
        self.requests.labels(outcome=outcome).inc()
        self.duration.observe(seconds)
        if chunks:
            self.chunks.inc(chunks)
        get_logger(__name__).info('rag_upload_completed', outcome=outcome, chunks=chunks,
                                  duration_seconds=round(seconds, 3))
