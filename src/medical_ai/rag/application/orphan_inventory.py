"""Tenant-scoped, read-only inventory of RAG indexes and known document objects."""

from __future__ import annotations

import base64
import binascii
import hmac
import json

from medical_ai.rag.application.lifecycle import LifecycleActor


class RagOrphanInventory:
    def __init__(self, service, *, cursor_secret: bytes):
        if not cursor_secret:
            raise ValueError("Cursor signing secret is required")
        self.repository = service._repository
        self.storage = service._storage
        self.dense = service._index
        self.sparse = service._sparse_index
        self._secret = cursor_secret

    def _encode(self, tenant: str, surface: str, position, high: str = "") -> str:
        payload = json.dumps({"v": 1, "tenant": tenant, "surface": surface,
                              "position": position, "high": high},
                             sort_keys=True, separators=(",", ":")).encode()
        return base64.urlsafe_b64encode(payload + hmac.digest(self._secret, payload, "sha256")).decode().rstrip("=")

    def _decode(self, cursor: str, tenant: str, surface: str) -> tuple[object, str]:
        try:
            if len(cursor) > 4096:
                raise ValueError
            data = base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4))
            payload, signature = data[:-32], data[-32:]
            if len(data) < 33 or not hmac.compare_digest(hmac.digest(self._secret, payload, "sha256"), signature):
                raise ValueError
            value = json.loads(payload)
            position, high = value["position"], value["high"]
            if (value.get("v") != 1 or value.get("tenant") != tenant or value.get("surface") != surface
                    or not isinstance(high, str)
                    or (surface == "s3" and (not isinstance(position, str) or position > high))
                    or (surface == "qdrant" and not isinstance(position, str))
                    or (surface == "opensearch" and not isinstance(position, list))):
                raise ValueError
            return position, high
        except (ValueError, TypeError, KeyError, UnicodeDecodeError, binascii.Error) as exc:
            raise ValueError("Invalid inventory cursor") from exc

    def scan_page(self, *, actor: LifecycleActor, tenant_id: str, surface: str,
                  cursor: str | None = None, limit: int = 50) -> dict:
        if not actor.can_manage or actor.tenant_id != tenant_id or not actor.subject:
            raise PermissionError("RAG inventory access denied")
        if surface not in {"qdrant", "opensearch", "s3"} or not 1 <= limit <= 100:
            raise ValueError("Invalid inventory surface or page size")
        if surface == "opensearch" and self.sparse is None:
            raise ValueError("OpenSearch is not configured")
        position, high = self._decode(cursor, tenant_id, surface) if cursor else (None, "")
        if surface == "s3":
            if cursor is None:
                high = self.repository.document_high_water(tenant_id=tenant_id)
            outcomes, next_position = self._scan_s3(tenant_id, position or "", high, limit)
        else:
            adapter = self.dense if surface == "qdrant" else self.sparse
            unkeyed = adapter.count_unkeyed_inventory_records(tenant_id=tenant_id) \
                if surface == "opensearch" and cursor is None else None
            records, next_position = adapter.inventory_page(tenant_id=tenant_id, offset=position, limit=limit) \
                if surface == "qdrant" else adapter.inventory_page(tenant_id=tenant_id, after=position, limit=limit)
            outcomes = self._classify_index(tenant_id, records)
        counts = {kind: sum(item["status"] == kind for item in outcomes)
                  for kind in {item["status"] for item in outcomes}}
        return {"tenant_id": tenant_id, "surface": surface, "read_only": True,
                "outcomes": outcomes, "counts": counts,
                "unknown_unkeyed_count": unkeyed if surface == "opensearch" else None,
                "checkpoint": self._encode(tenant_id, surface, next_position, high) if next_position is not None else None,
                "semantics": "high_water_keyset" if surface == "s3" else "at_least_once_moving_index"}

    def _classify_index(self, tenant_id: str, records: list[dict]) -> list[dict]:
        ids = [item["chunk_id"] for item in records if isinstance(item.get("chunk_id"), str)]
        refs = self.repository.inspect_chunk_references(tenant_id=tenant_id, chunk_ids=ids)
        outcomes = []
        for item in records:
            chunk_id = item.get("chunk_id")
            ref = refs.get(chunk_id) if isinstance(chunk_id, str) else None
            if ref is None:
                status = "orphan_candidate" if chunk_id else "unknown"
            elif (item.get("tenant_id") != tenant_id or ref["chunk_tenant"] != tenant_id
                  or ref["document_tenant"] != tenant_id or item.get("record_id") != chunk_id
                  or item.get("document_id") != ref["document_id"]):
                status = "ownership_mismatch"
            elif ref["ingest_status"] is None:
                status = "missing_ingestion_state"
            elif (ref["ingest_tenant"] != tenant_id or ref["pipeline_version"] != item.get("pipeline_version")
                  or ref["pipeline_version"] != ref["chunk_pipeline_version"]):
                status = "version_mismatch"
            elif ref["ingest_status"] != "indexed":
                status = "nonindexed_state"
            else:
                status = "referenced"
            # Never disclose an unverified index ID or payload-derived document ID.
            outcomes.append({"status": status, "document_id": ref["document_id"] if ref else None,
                             "chunk_id": chunk_id if ref and status == "referenced" else None})
        return outcomes

    def _scan_s3(self, tenant_id: str, after: str, high: str, limit: int) -> tuple[list[dict], str | None]:
        if not high:
            return [], None
        documents = self.repository.list_documents_page(tenant_id=tenant_id, after_id=after,
            high_water=high, limit=limit + 1)
        page, more = documents[:limit], len(documents) > limit
        outcomes = []
        for document in page:
            expected_raw = self.storage.raw_uri_for(document_id=document.document_id,
                                                    source_name=document.source_name)
            expected_normalized = self.storage.normalized_uri_for(document_id=document.document_id)
            state = self.repository.get_ingest(document_id=document.document_id)
            if (document.raw_uri != expected_raw or document.normalized_uri != expected_normalized
                    or (state is not None and state.tenant_id != tenant_id)):
                status, extra = "ownership_mismatch", 0
            else:
                try:
                    keys, truncated = self.storage.inventory_raw_keys(document_id=document.document_id)
                    raw_key = expected_raw.split("/", 3)[-1]
                    extra = sum(key != raw_key for key in keys)
                    if not self.storage.exists(expected_raw) or not self.storage.exists(expected_normalized):
                        status = "missing_object"
                    else:
                        digest = self.storage.sha256_raw_bounded(expected_raw)
                        status = ("sha_unverified" if digest is None else "sha_mismatch" if digest != document.source_hash
                                  else "missing_ingestion_state" if state is None else "referenced")
                    if truncated and status == "referenced":
                        status = "unknown_truncated"
                except ValueError:
                    status, extra = "unknown_unscannable", 0
            outcomes.append({"document_id": document.document_id, "status": status,
                             "unverified_extra_raw_keys": extra})
        return outcomes, page[-1].document_id if more else None
