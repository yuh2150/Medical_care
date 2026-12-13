"""Deterministic DEV-only RAG microbenchmark; no PHI or remote services."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time

from medical_ai.rag.application.retrieval import HybridRetriever
from medical_ai.rag.domain.models import RetrievalCandidate
from medical_ai.rag.evaluation.local_runtime import build_service
from medical_ai.rag.infrastructure.retrieval.qdrant_index import QdrantDenseRetriever


class SyntheticSparse:
    def __init__(self, candidates: list[RetrievalCandidate]):
        self.candidates = candidates

    async def search(self, *, query, filters, limit):
        return self.candidates[:limit]


def _measure(action, *, warmup: int, iterations: int) -> dict[str, float]:
    for _ in range(warmup):
        action()
    values = []
    for _ in range(iterations):
        start = time.perf_counter_ns()
        action()
        values.append((time.perf_counter_ns() - start) / 1_000_000)
    values.sort()
    return {"p50_ms": round(statistics.median(values), 3),
            "p95_ms": round(values[int((len(values) - 1) * 0.95)], 3),
            "mean_ms": round(statistics.mean(values), 3)}


def run(*, documents: int, iterations: int, warmup: int) -> dict:
    service = build_service()
    chunks = []
    for number in range(documents):
        document = service.ingest(tenant_id="synthetic-clinic", source_name=f"guide-{number}.txt",
            content=(f"Synthetic dermatology melanoma treatment guide {number}. "
                     "Evidence for a controlled retrieval performance test only.").encode()).document
        chunks.extend(service._repository.list_document_chunks(tenant_id="synthetic-clinic",
                                                                document_id=document.document_id))
    query = {"tenant_id": "synthetic-clinic", "question": "melanoma treatment guidance", "top_k": 5,
             "principal_ids": ("synthetic-user",), "roles": ("clinician",)}
    dense = _measure(lambda: service.answer(**query), warmup=warmup, iterations=iterations)
    sparse = [RetrievalCandidate(chunk_id=chunk.chunk_id, document_id=chunk.document_id,
        tenant_id=chunk.tenant_id, content=chunk.text, metadata=chunk.metadata, bm25_rank=rank)
        for rank, chunk in enumerate(chunks, start=1)]
    service._retriever = HybridRetriever(dense=QdrantDenseRetriever(index=service._index,
        embeddings=service._embeddings), sparse=SyntheticSparse(sparse), mode="hybrid")
    hybrid = _measure(lambda: service.answer(**query), warmup=warmup, iterations=iterations)
    return {"environment": "DEV SQLite + local Qdrant + synthetic sparse + dummy LLM",
            "python": platform.python_version(), "documents": documents, "iterations": iterations,
            "warmup": warmup, "dense": dense, "hybrid": hybrid}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--documents", type=int, default=16)
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=5)
    arguments = parser.parse_args()
    if not 1 <= arguments.documents <= 100 or not 1 <= arguments.iterations <= 1000 or not 0 <= arguments.warmup <= 100:
        raise SystemExit("Benchmark bounds exceeded")
    print(json.dumps(run(documents=arguments.documents, iterations=arguments.iterations,
                         warmup=arguments.warmup), sort_keys=True))


if __name__ == "__main__":
    main()
