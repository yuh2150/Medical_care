"""Low-cardinality RAG retrieval metrics; no tenant, query or document labels."""

from prometheus_client import Counter, Histogram


class PrometheusRagRetrievalObserver:
    _latency = Histogram("medical_ai_rag_retrieval_seconds", "RAG retrieval duration",
                         ["mode", "status"], buckets=(0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10))
    _filtered = Counter("medical_ai_rag_filtered_candidates_total", "Filtered RAG candidates", ["reason"])
    _issues = Counter("medical_ai_rag_index_issues_total", "RAG index consistency issues", ["kind"])
    _stage_latency = Histogram("medical_ai_rag_stage_seconds", "RAG stage duration",
                               ["stage", "status"], buckets=(0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1, 5, 10, 30))
    _stage_errors = Counter("medical_ai_rag_stage_errors_total", "RAG stage failures", ["stage", "kind"])

    def observe(self, *, mode: str, status: str, seconds: float) -> None:
        self._latency.labels(mode=mode, status=status).observe(seconds)

    def filtered(self, *, reason: str, count: int = 1) -> None:
        self._filtered.labels(reason=reason).inc(count)

    def issue(self, *, kind: str, count: int = 1) -> None:
        self._issues.labels(kind=kind).inc(count)

    def stage(self, *, name: str, status: str, seconds: float) -> None:
        self._stage_latency.labels(stage=name, status=status).observe(seconds)
        if status != "ok":
            self._stage_errors.labels(stage=name, kind=status).inc()
