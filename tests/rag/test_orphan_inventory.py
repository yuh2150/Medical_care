from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace
from uuid import uuid4

import pytest
from qdrant_client.http import models as qmodels

from medical_ai.rag.application.lifecycle import LifecycleActor
from medical_ai.rag.application.orphan_inventory import RagOrphanInventory
from medical_ai.rag.infrastructure.retrieval.opensearch_index import OpenSearchBm25Retriever
from tests.rag.test_canonical_runtime import build_service

CONTENT = b"Dermatology melanoma treatment guidance with specialist review and documented evidence."


def _actor(tenant="clinic-a"):
    return LifecycleActor("admin-1", tenant, True)


def _inventory(service):
    return RagOrphanInventory(service, cursor_secret=b"test-secret")


def test_qdrant_tenant_scan_finds_point_without_ingestion_state_and_resumes():
    service = build_service()
    service.ingest(tenant_id="clinic-a", source_name="a.txt", content=CONTENT)
    other = service.ingest(tenant_id="clinic-b", source_name="b.txt", content=CONTENT).document
    orphan_id = str(uuid4())
    service._index._get_client().upsert(collection_name="rag-test", points=[qmodels.PointStruct(
        id=orphan_id, vector=[1.0, 1.0, 1.0], payload={"tenant_id": "clinic-a",
            "chunk_id": orphan_id, "document_id": str(uuid4()), "metadata": {"pipeline_version": "x"}},
    )])
    flow = _inventory(service)
    seen = []
    cursor = None
    while True:
        page = flow.scan_page(actor=_actor(), tenant_id="clinic-a", surface="qdrant", cursor=cursor, limit=1)
        assert page["read_only"] is True
        seen.extend(page["outcomes"])
        cursor = page["checkpoint"]
        if cursor is None:
            break
    assert any(item["status"] == "orphan_candidate" and item["chunk_id"] is None for item in seen)
    assert all(item["document_id"] != other.document_id for item in seen)
    first = flow.scan_page(actor=_actor(), tenant_id="clinic-a", surface="qdrant", limit=1)
    with pytest.raises(ValueError, match="cursor"):
        flow.scan_page(actor=_actor(), tenant_id="clinic-a", surface="qdrant",
                       cursor=first["checkpoint"] + "x", limit=1)
    with pytest.raises(ValueError, match="cursor"):
        flow.scan_page(actor=_actor("clinic-b"), tenant_id="clinic-b", surface="qdrant",
                       cursor=first["checkpoint"], limit=1)
    with pytest.raises(PermissionError):
        flow.scan_page(actor=_actor("clinic-b"), tenant_id="clinic-a", surface="qdrant")


def test_index_record_with_legacy_db_chunk_is_not_declared_owned_orphan():
    from tests.rag.test_lifecycle import _legacy_fixture

    service = build_service()
    legacy = _legacy_fixture(service)
    outcomes = _inventory(service).scan_page(actor=_actor(), tenant_id="clinic-a", surface="qdrant")["outcomes"]
    assert any(item["document_id"] == legacy.document_id
               and item["status"] == "missing_ingestion_state" for item in outcomes)


def test_forged_tenant_payload_does_not_reveal_other_tenant_reference():
    service = build_service()
    other = service.ingest(tenant_id="clinic-b", source_name="secret.txt", content=CONTENT).document
    chunk = service._repository.list_document_chunks(tenant_id="clinic-b", document_id=other.document_id)[0]
    service._index._get_client().set_payload(collection_name="rag-test", points=[chunk.chunk_id],
                                              payload={"tenant_id": "clinic-a"})
    outcomes = _inventory(service).scan_page(actor=_actor(), tenant_id="clinic-a", surface="qdrant")["outcomes"]
    assert outcomes == [{"status": "orphan_candidate", "document_id": None, "chunk_id": None}]
    assert other.document_id not in str(outcomes) and chunk.chunk_id not in str(outcomes)


def test_s3_inventory_is_bounded_and_never_exposes_keys_or_content(monkeypatch):
    service = build_service()
    documents = [service.ingest(tenant_id="clinic-a", source_name=f"{number}.txt",
        content=CONTENT + str(number).encode()).document for number in range(3)]
    other = service.ingest(tenant_id="clinic-b", source_name="secret.txt", content=CONTENT).document
    storage = service._storage
    other_uri = other.raw_uri
    storage.items[f"s3://medicalcare/rag/raw/{documents[0].document_id}/unexpected"] = b"sensitive"

    def keys(*, document_id, limit=1000):
        prefix = f"s3://medicalcare/rag/raw/{document_id}/"
        values = [uri.split("/", 3)[-1] for uri in storage.items if uri.startswith(prefix)]
        return values[:limit], len(values) > limit

    monkeypatch.setattr(storage, "inventory_raw_keys", keys, raising=False)
    monkeypatch.setattr(storage, "sha256_raw_bounded",
                        lambda uri: sha256(storage.items[uri]).hexdigest(), raising=False)
    flow = _inventory(service)
    outcomes, cursor = [], None
    while True:
        page = flow.scan_page(actor=_actor(), tenant_id="clinic-a", surface="s3", cursor=cursor, limit=1)
        outcomes.extend(page["outcomes"])
        cursor = page["checkpoint"]
        if cursor is None:
            break
    assert len(outcomes) == 3
    assert other.document_id not in {item["document_id"] for item in outcomes}
    assert sum(item["unverified_extra_raw_keys"] for item in outcomes) == 1
    assert other_uri not in str(outcomes) and "sensitive" not in str(outcomes)
    storage.items[documents[0].raw_uri] = b"tampered"
    report = flow.scan_page(actor=_actor(), tenant_id="clinic-a", surface="s3", limit=3)
    assert "sha_mismatch" in {item["status"] for item in report["outcomes"]}
    with pytest.raises(PermissionError):
        flow.scan_page(actor=_actor("clinic-b"), tenant_id="clinic-a", surface="s3")


def test_opensearch_inventory_search_after_and_reference_verification():
    class Response:
        def __init__(self, hits):
            self.hits = hits

        def raise_for_status(self):
            pass

        def json(self):
            return {"hits": {"hits": self.hits}}

    class Session:
        def __init__(self, records):
            self.records = records
            self.requests = []

        def post(self, _url, *, json, timeout):
            self.requests.append(json)
            if _url.endswith("/_count"):
                return SimpleCountResponse()
            after = json.get("search_after", [""])[0]
            rows = [item for item in self.records if item["sort"][0] > after]
            return Response(rows[:json["size"]])

    class SimpleCountResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"count": 0}

    service = build_service()
    document = service.ingest(tenant_id="clinic-a", source_name="a.txt", content=CONTENT).document
    chunk = service._repository.list_document_chunks(tenant_id="clinic-a", document_id=document.document_id)[0]
    orphan = str(uuid4())
    records = [{"_id": value, "sort": [value], "_source": {"chunk_id": value,
        "document_id": document.document_id, "tenant_id": "clinic-a",
        "pipeline_version": service._pipeline_version}} for value in sorted([chunk.chunk_id, orphan])]
    session = Session(records)
    service._sparse_index = OpenSearchBm25Retriever(url="http://unused", index_name="rag", session=session)
    flow = _inventory(service)
    first = flow.scan_page(actor=_actor(), tenant_id="clinic-a", surface="opensearch", limit=1)
    second = flow.scan_page(actor=_actor(), tenant_id="clinic-a", surface="opensearch",
                            cursor=first["checkpoint"], limit=1)
    assert {item["status"] for item in first["outcomes"] + second["outcomes"]} == {"referenced", "orphan_candidate"}
    assert second["checkpoint"] is None
    assert first["unknown_unkeyed_count"] == 0
    assert all(req["query"]["bool"]["filter"][0] == {"term": {"tenant_id": "clinic-a"}}
               for req in session.requests)
    assert "content" not in str(session.requests)


def test_backend_failure_is_fail_closed_and_does_not_mutate(monkeypatch):
    service = build_service()
    service.ingest(tenant_id="clinic-a", source_name="a.txt", content=CONTENT)
    before = service._repository.get_source(tenant_id="clinic-a", source_name="a.txt")
    monkeypatch.setattr(service._index, "inventory_page", lambda **_: (_ for _ in ()).throw(ConnectionError("down")))
    with pytest.raises(ConnectionError):
        _inventory(service).scan_page(actor=_actor(), tenant_id="clinic-a", surface="qdrant")
    assert service._repository.get_source(tenant_id="clinic-a", source_name="a.txt") == before


def test_s3_adapter_limits_verified_document_namespace_and_stream_hash():
    from medical_ai.platform.storage.s3_object_store import S3ObjectStore

    class Body(BytesIO):
        pass

    class ReadOnlyClient:
        def __init__(self):
            self.calls = []

        def list_objects_v2(self, **kwargs):
            self.calls.append(("list", kwargs))
            return {"Contents": [{"Key": kwargs["Prefix"] + "guide.txt"}], "IsTruncated": False}

        def get_object(self, **kwargs):
            self.calls.append(("get", kwargs))
            return {"Body": Body(CONTENT), "ContentLength": len(CONTENT)}

    store = object.__new__(S3ObjectStore)
    store._settings = SimpleNamespace(s3_bucket="medicalcare")
    store._client = ReadOnlyClient()
    document_id = str(uuid4())
    keys, truncated = store.list_rag_document_keys(document_id=document_id)
    uri = f"s3://medicalcare/rag/raw/{document_id}/guide.txt"
    assert keys == [f"rag/raw/{document_id}/guide.txt"] and not truncated
    assert store.sha256_uri_bounded(uri) == sha256(CONTENT).hexdigest()
    assert store.sha256_uri_bounded(uri, max_bytes=1) is None
    assert store._client.calls[0][1]["Prefix"] == f"rag/raw/{document_id}/"
    assert {name for name, _ in store._client.calls} == {"list", "get"}
    with pytest.raises(ValueError):
        store.list_rag_document_keys(document_id="../other-tenant")
    with pytest.raises(ValueError):
        store.sha256_uri_bounded("s3://other-bucket/rag/raw/guide.txt")
