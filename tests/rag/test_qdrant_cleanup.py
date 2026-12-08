from __future__ import annotations

from uuid import uuid4

import pytest
from qdrant_client import QdrantClient

from medical_ai.rag.domain.models import ChunkRecord, VectorRecord
from medical_ai.rag.infrastructure.retrieval.qdrant_index import QdrantVectorIndex


def test_document_cleanup_is_tenant_scoped_and_idempotent():
    client = QdrantClient(":memory:")
    index = QdrantVectorIndex(url="unused", collection_name="cleanup-test", client=client)
    document = str(uuid4())
    chunks = [
        ChunkRecord(
            chunk_id=str(uuid4()),
            document_id=document,
            tenant_id=tenant,
            text="Real adapter test fixture",
            start_offset=0,
            end_offset=25,
        )
        for tenant in ("a", "b")
    ]
    index.upsert(records=[VectorRecord(chunk=chunk, vector=[1.0, 0.0]) for chunk in chunks])
    index.delete_document(tenant_id="other", document_id=document)
    assert len(index.list_document_chunk_ids(tenant_id="a", document_id=document)) == 1
    index.delete_document(tenant_id="a", document_id=document)
    index.delete_document(tenant_id="a", document_id=document)
    assert index.list_document_chunk_ids(tenant_id="a", document_id=document) == []
    assert len(index.list_document_chunk_ids(tenant_id="b", document_id=document)) == 1
    client.close()


@pytest.mark.parametrize("tenant,document", [(" ", str(uuid4())), ("a", "../invalid")])
def test_document_cleanup_rejects_unbounded_targets(tenant, document):
    with pytest.raises(ValueError):
        QdrantVectorIndex(url="unused", collection_name="test").delete_document(tenant_id=tenant, document_id=document)
