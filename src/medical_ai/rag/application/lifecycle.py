"""Explicit RAG lifecycle controls and bounded, read-only inspection."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
from dataclasses import dataclass

from medical_ai.rag.domain.models import document_id_for


@dataclass(frozen=True)
class LifecycleActor:
    subject: str
    tenant_id: str
    can_manage: bool


class RagLifecycle:
    def __init__(self, service, *, cursor_secret: bytes):
        if not cursor_secret:
            raise ValueError("Cursor signing secret is required")
        self.service = service
        self.repository = service._repository
        self.storage = service._storage
        self.index = service._index
        self.sparse = service._sparse_index
        self._secret = cursor_secret

    @staticmethod
    def _authorize(actor: LifecycleActor, tenant_id: str) -> None:
        if not actor.can_manage or actor.tenant_id != tenant_id or not actor.subject:
            raise PermissionError("RAG lifecycle access denied")

    def _encode(self, *, tenant_id: str, after: str, high_water: str) -> str:
        payload = json.dumps({"v": 1, "tenant": tenant_id, "after": after,
                              "high": high_water}, sort_keys=True, separators=(",", ":")).encode()
        signature = hmac.digest(self._secret, payload, "sha256")
        return base64.urlsafe_b64encode(payload + signature).decode().rstrip("=")

    def _decode(self, cursor: str, tenant_id: str) -> tuple[str, str]:
        try:
            data = base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4))
            payload, signature = data[:-32], data[-32:]
            if len(data) < 33 or not hmac.compare_digest(hmac.digest(self._secret, payload, "sha256"), signature):
                raise ValueError
            decoded = json.loads(payload)
            if (decoded.get("v") != 1 or decoded.get("tenant") != tenant_id
                    or not isinstance(decoded.get("after"), str)
                    or not isinstance(decoded.get("high"), str)
                    or decoded["after"] > decoded["high"]):
                raise ValueError
            return decoded["after"], decoded["high"]
        except (ValueError, TypeError, KeyError, UnicodeDecodeError, binascii.Error) as exc:
            raise ValueError("Invalid reconciliation cursor") from exc

    def scan_page(self, *, actor: LifecycleActor, tenant_id: str,
                  cursor: str | None = None, limit: int = 100) -> dict:
        self._authorize(actor, tenant_id)
        if not 1 <= limit <= 200:
            raise ValueError("Scan limit must be between 1 and 200")
        after, high = self._decode(cursor, tenant_id) if cursor else (
            "", self.repository.ingest_high_water(tenant_id=tenant_id),
        )
        states = self.repository.list_ingest_page(tenant_id=tenant_id, after_id=after,
                                                   high_water=high, limit=limit + 1) if high else []
        page, more = states[:limit], len(states) > limit
        outcomes = [self._inspect_state(tenant_id, state) for state in page]
        next_cursor = self._encode(tenant_id=tenant_id, after=page[-1].document_id,
                                   high_water=high) if more else None
        return {"tenant_id": tenant_id, "dry_run": True, "outcomes": outcomes,
                "checkpoint": next_cursor, "scanned": len(outcomes),
                "issues": sum(bool(item["issues"]) for item in outcomes),
                "semantics": "keyset_high_water_at_least_once"}

    def _inspect_state(self, tenant_id: str, state) -> dict:
        issues: list[str] = []
        document = self.repository.get_document(document_id=state.document_id)
        if state.status != "indexed":
            issues.append(f"state_{state.status}")
        if state.pipeline_version != self.service._pipeline_version:
            issues.append("version_mismatch")
        if document is None:
            issues.append("missing_metadata")
        elif document.tenant_id != tenant_id or document.source_hash != state.source_hash:
            issues.append("ownership_mismatch" if document.tenant_id != tenant_id else "metadata_mismatch")
        elif not document.governance.is_retrievable():
            issues.append("governance_mismatch")
        expected_raw = self.storage.raw_uri_for(document_id=state.document_id,
                                                source_name=state.source_name)
        expected_normalized = self.storage.normalized_uri_for(document_id=state.document_id)
        if document is not None and (document.raw_uri != expected_raw
                                     or document.normalized_uri != expected_normalized):
            issues.append("ownership_mismatch")
        if state.raw_uri != expected_raw or state.normalized_uri != expected_normalized:
            issues.append("ownership_mismatch")
        for label, uri, expected in (("raw", state.raw_uri, expected_raw),
                                     ("normalized", state.normalized_uri, expected_normalized)):
            if not uri or uri != expected or not self.storage.exists(uri):
                issues.append(f"missing_{label}_object")
        if (state.raw_uri == expected_raw and self.storage.exists(state.raw_uri)
                and hashlib.sha256(self.storage.get_raw(state.raw_uri)).hexdigest() != state.source_hash):
            issues.append("sha_mismatch")
        chunks = self.repository.list_document_chunks(tenant_id=tenant_id, document_id=state.document_id)
        db_ids = {item.chunk_id for item in chunks}
        dense_page = self.index.list_document_chunk_ids(tenant_id=tenant_id, document_id=state.document_id)
        dense = set(dense_page)
        if len(dense_page) != len(dense):
            issues.append("duplicate_qdrant_chunk")
        if db_ids - dense:
            issues.append("missing_vector")
        if dense - db_ids:
            issues.append("orphan_qdrant_point")
        if self.sparse is not None:
            sparse_page = self.sparse.list_document_chunk_ids(tenant_id=tenant_id, document_id=state.document_id)
            sparse = set(sparse_page)
            if len(sparse_page) != len(sparse):
                issues.append("duplicate_opensearch_chunk")
            if db_ids - sparse:
                issues.append("missing_opensearch_document")
            if sparse - db_ids:
                issues.append("orphan_opensearch_document")
        if state.expected_chunks is not None and len(chunks) != state.expected_chunks:
            issues.append("metadata_mismatch")
        source = self.repository.get_source(tenant_id=tenant_id, source_name=state.source_name)
        retired = self.repository.is_retired(tenant_id=tenant_id, document_id=state.document_id)
        lifecycle_status = ("retired" if retired else
                            "prepared" if source and source[0] != state.document_id
                            and state.promotion_mode == "staged" else
                            "inactive" if source and source[0] != state.document_id else "active")
        return {"document_id": state.document_id, "issues": sorted(set(issues)),
                "status": "requires_manual_review" if issues else lifecycle_status}

    def legacy_inventory_page(self, *, actor: LifecycleActor, tenant_id: str,
                              after_id: str = "", limit: int = 100) -> dict:
        self._authorize(actor, tenant_id)
        if not 1 <= limit <= 200:
            raise ValueError("Inventory limit must be between 1 and 200")
        documents = self.repository.list_legacy_page(tenant_id=tenant_id, after_id=after_id,
                                                      limit=limit + 1)
        page, more = documents[:limit], len(documents) > limit
        return {"tenant_id": tenant_id, "documents": [
            {"document_id": item.document_id, "status": "unverified"} for item in page
        ], "checkpoint": page[-1].document_id if more else None}

    def plan_legacy_backfill(self, *, actor: LifecycleActor, tenant_id: str,
                             document_id: str, declared_current_id: str) -> dict:
        self._authorize(actor, tenant_id)
        issues = []
        document = self.repository.get_document(document_id=document_id)
        if document is None or document.tenant_id != tenant_id:
            return {"document_id": document_id, "status": "blocked", "issues": ["ownership_mismatch"]}
        if self.repository.get_ingest(document_id=document_id):
            return {"document_id": document_id, "status": "already_backfilled", "issues": []}
        if declared_current_id != document_id:
            issues.append("current_version_unverified")
        if self.repository.count_source_documents(tenant_id=tenant_id, source_name=document.source_name) != 1:
            issues.append("multiple_source_versions")
        source = self.repository.get_source(tenant_id=tenant_id, source_name=document.source_name)
        if source is not None and source[0] not in (None, document_id):
            issues.append("current_version_conflict")
        if document.raw_uri != self.storage.raw_uri_for(document_id=document_id, source_name=document.source_name):
            issues.append("ownership_mismatch")
        if document.normalized_uri != self.storage.normalized_uri_for(document_id=document_id):
            issues.append("metadata_mismatch")
        if issues and any(issue in {"ownership_mismatch", "metadata_mismatch"} for issue in issues):
            return {"document_id": document_id, "status": "requires_manual_review",
                    "issues": sorted(set(issues)), "plan_token": None}
        if not self.storage.exists(document.raw_uri):
            issues.append("missing_raw_object")
        else:
            raw = self.storage.get_raw(document.raw_uri)
            if hashlib.sha256(raw).hexdigest() != document.source_hash:
                issues.append("sha_mismatch")
            if document_id_for(tenant_id=tenant_id, source_name=document.source_name, content=raw) != document_id:
                issues.append("document_identity_mismatch")
        if not self.storage.exists(document.normalized_uri):
            issues.append("missing_normalized_object")
        if not document.governance.is_retrievable():
            issues.append("governance_mismatch")
        chunks = self.repository.list_document_chunks(tenant_id=tenant_id, document_id=document_id)
        ids = {item.chunk_id for item in chunks}
        if not ids or any(
            item.metadata.get("pipeline_version") != self.service._pipeline_version
            or item.metadata.get("parser_version") != document.parser_version
            or item.metadata.get("embedding_version") != document.embedding_model
            or item.metadata.get("chunker_version") != document.chunker_version
            or item.metadata.get("source_name") != document.source_name
            for item in chunks
        ):
            issues.append("metadata_mismatch")
        dense = set(self.index.list_document_chunk_ids(tenant_id=tenant_id, document_id=document_id))
        if ids != dense:
            issues.append("dense_index_mismatch")
        if self.sparse is not None:
            sparse = set(self.sparse.list_document_chunk_ids(tenant_id=tenant_id, document_id=document_id))
            if ids != sparse:
                issues.append("sparse_index_mismatch")
        status = "ready" if not issues else "requires_manual_review"
        token = hmac.new(self._secret,
            f"backfill:{tenant_id}:{document_id}:{declared_current_id}:{self.service._pipeline_version}".encode(),
            "sha256").hexdigest() if status == "ready" else None
        return {"document_id": document_id, "status": status,
                "issues": sorted(set(issues)), "plan_token": token}

    def backfill_legacy(self, *, actor: LifecycleActor, tenant_id: str,
                        document_id: str, declared_current_id: str, plan_token: str) -> dict:
        plan = self.plan_legacy_backfill(actor=actor, tenant_id=tenant_id,
                                         document_id=document_id, declared_current_id=declared_current_id)
        if plan["status"] != "ready":
            return plan
        if not hmac.compare_digest(plan["plan_token"], plan_token):
            raise PermissionError("Backfill plan token is invalid")
        outcome = self.repository.backfill_verified(tenant_id=tenant_id, document_id=document_id,
            pipeline_version=self.service._pipeline_version, actor_id=actor.subject)
        return {"document_id": document_id, "status": outcome, "issues": [] if outcome == "backfilled" else [outcome]}
