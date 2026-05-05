from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from src.airflow_tasks.logging_utils import get_task_logger
from src.agents.rags.application.models import (
    IndexResponse,
    IngestionRequest,
    IngestionResult,
    ParseChunkResponse,
    PersistSummaryResponse,
    ResolveSourceResponse,
)
from src.agents.rags.domain.exceptions import RagIngestionError
from src.agents.rags.domain.interfaces import (
    DatasetSourcePort,
    DocumentChunkerPort,
    EmbeddingProviderPort,
    IngestionMetadataRepositoryPort,
    VectorStorePort,
)
from src.agents.rags.domain.models import IngestionSummary, utcnow


class RagIngestionUseCase:
    """Application use case coordinating RAG ingestion flow."""

    def __init__(
        self,
        dataset_source: DatasetSourcePort,
        chunker: DocumentChunkerPort,
        embeddings: EmbeddingProviderPort,
        vector_store: VectorStorePort,
        metadata_repository: IngestionMetadataRepositoryPort,
    ) -> None:
        self._dataset_source = dataset_source
        self._chunker = chunker
        self._embeddings = embeddings
        self._vector_store = vector_store
        self._metadata_repository = metadata_repository
        self._logger = get_task_logger(__name__)

    def resolve_source(self, request: IngestionRequest) -> ResolveSourceResponse:
        file_paths = self._dataset_source.resolve(
            dataset_name=request.dataset_name,
            target_folder=request.dataset_subfolder,
        )
        self._logger.info(
            "rag_source_resolved dataset=%s files=%d tenant=%s",
            request.dataset_name,
            len(file_paths),
            request.tenant_id,
        )
        return ResolveSourceResponse(source_files=file_paths)

    def parse_and_chunk(self, request: IngestionRequest, source_files: list[str]) -> ParseChunkResponse:
        chunks = self._chunker.chunk_documents(file_paths=source_files, batch_size=request.batch_size)
        cache_dir = Path("artifacts/rag_ingestion/chunks")
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{request.run_key}.json"

        serializable_chunks = [asdict(chunk) for chunk in chunks]
        cache_path.write_text(json.dumps(serializable_chunks, ensure_ascii=True), encoding="utf-8")

        self._logger.info(
            "rag_documents_chunked dataset=%s documents=%d chunks=%d run_key=%s",
            request.dataset_name,
            len(source_files),
            len(chunks),
            request.run_key,
        )
        return ParseChunkResponse(
            total_documents=len(source_files),
            total_chunks=len(chunks),
            chunks_cache_path=str(cache_path),
        )

    def embed_and_index(self, request: IngestionRequest, chunks_cache_path: str) -> IndexResponse:
        if not request.overwrite and self._metadata_repository.is_completed(request.run_key):
            self._logger.info(
                "rag_run_already_completed run_key=%s collection=%s",
                request.run_key,
                request.collection_name,
            )
            return IndexResponse(indexed_chunks=0)

        chunks_payload = json.loads(Path(chunks_cache_path).read_text(encoding="utf-8"))
        from src.agents.rags.domain.models import DocumentChunk  # local import to keep module init lightweight

        chunks = [DocumentChunk(**row) for row in chunks_payload]
        texts = [chunk.content for chunk in chunks]

        self._vector_store.ensure_collection(request.collection_name)
        embeddings = self._embeddings.embed_texts(texts)
        indexed = self._vector_store.upsert_chunks(
            collection_name=request.collection_name,
            chunks=chunks,
            embeddings=embeddings,
        )

        self._logger.info(
            "rag_chunks_indexed collection=%s indexed=%d tenant=%s",
            request.collection_name,
            indexed,
            request.tenant_id,
        )
        return IndexResponse(indexed_chunks=indexed)

    def persist_summary(
        self,
        request: IngestionRequest,
        total_documents: int,
        total_chunks: int,
        indexed_chunks: int,
        started_at,
    ) -> PersistSummaryResponse:
        finished_at = utcnow()
        summary = IngestionSummary(
            run_id=request.run_key,
            status="completed",
            collection_name=request.collection_name,
            tenant_id=request.tenant_id,
            total_documents=total_documents,
            total_chunks=total_chunks,
            indexed_chunks=indexed_chunks,
            started_at_utc=started_at,
            finished_at_utc=finished_at,
        )
        path = self._metadata_repository.save_summary(request.run_key, asdict(summary))
        return PersistSummaryResponse(summary_path=path)

    def run(self, request: IngestionRequest) -> IngestionResult:
        started_at = utcnow()
        try:
            source = self.resolve_source(request)
            parsed = self.parse_and_chunk(request=request, source_files=source.source_files)
            indexed = self.embed_and_index(request=request, chunks_cache_path=parsed.chunks_cache_path)
            persisted = self.persist_summary(
                request=request,
                total_documents=parsed.total_documents,
                total_chunks=parsed.total_chunks,
                indexed_chunks=indexed.indexed_chunks,
                started_at=started_at,
            )
        except RagIngestionError:
            raise
        except Exception as exc:
            raise RagIngestionError("Unexpected ingestion failure") from exc

        return IngestionResult(
            status="completed",
            run_id=request.run_key,
            collection_name=request.collection_name,
            tenant_id=request.tenant_id,
            total_documents=parsed.total_documents,
            total_chunks=parsed.total_chunks,
            indexed_chunks=indexed.indexed_chunks,
            summary_path=persisted.summary_path,
        )
