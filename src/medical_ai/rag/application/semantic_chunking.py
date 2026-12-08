"""Embedding-based boundary selection retaining exact source offsets and identities."""

from __future__ import annotations

import re
from hashlib import sha256

import numpy as np

from medical_ai.rag.domain.models import ChunkRecord, chunk_id_for


class SemanticChunker:
    version = "bge-semantic-spans-v1"

    def __init__(
        self,
        embeddings,
        *,
        max_characters: int = 1200,
        similarity_threshold: float = 0.55,
        minimum_characters: int = 350,
    ):
        if not 100 <= max_characters <= 4000 or not -1 <= similarity_threshold <= 1:
            raise ValueError("Semantic chunk bounds invalid")
        self.embeddings, self.maximum, self.threshold = embeddings, max_characters, similarity_threshold
        if not 1 <= minimum_characters <= max_characters:
            raise ValueError("Minimum chunk size invalid")
        self.minimum = minimum_characters
        self.version = (
            "bge-semantic-v2-"
            + sha256(
                f"{embeddings.model_name}:{max_characters}:{minimum_characters}:{similarity_threshold}".encode()
            ).hexdigest()[:16]
        )

    def chunk(self, *, document_id: str, tenant_id: str, text: str) -> list[ChunkRecord]:
        spans = []
        for match in re.finditer(r"\S[\s\S]*?(?:[.!?](?=\s)|\n\s*\n|$)", text):
            start, end = match.span()
            while start < end:
                stop = min(start + self.maximum, end)
                if text[start:stop].strip():
                    spans.append((start, stop))
                start = stop
        if not spans:
            return []
        vectors = np.asarray(self.embeddings.embed_documents([text[a:b] for a, b in spans]), dtype=float)
        if vectors.ndim != 2 or len(vectors) != len(spans) or not np.isfinite(vectors).all():
            raise ValueError("Semantic boundary embeddings invalid")
        norms = np.linalg.norm(vectors, axis=1)
        if (norms == 0).any():
            raise ValueError("Zero semantic boundary embedding")
        vectors /= norms[:, None]
        groups, start, end = [], *spans[0]
        for i, (next_start, next_end) in enumerate(spans[1:], 1):
            similarity = float(vectors[i - 1] @ vectors[i])
            if next_end - start > self.maximum or (end - start >= self.minimum and similarity < self.threshold):
                groups.append((start, end))
                start = next_start
            end = next_end
        groups.append((start, end))
        records = []
        for start, end in groups:
            value = text[start:end]
            left = len(value) - len(value.lstrip())
            start += left
            end = start + len(value.strip())
            records.append(
                ChunkRecord(
                    chunk_id=chunk_id_for(
                        document_id=document_id, start_offset=start, end_offset=end, chunker_version=self.version
                    ),
                    document_id=document_id,
                    tenant_id=tenant_id,
                    text=text[start:end],
                    start_offset=start,
                    end_offset=end,
                    metadata={"chunker_version": self.version},
                )
            )
        return records
