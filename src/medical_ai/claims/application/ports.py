from __future__ import annotations

from typing import Protocol

from medical_ai.rag.domain.models import VerifiedEvidenceChunk


class ClaimEvidenceRetrieverPort(Protocol):
    def retrieve(
        self,
        *,
        tenant_id: str,
        claim: str,
        principal_ids: tuple[str, ...],
        roles: tuple[str, ...],
        limit: int,
    ) -> list[VerifiedEvidenceChunk]: ...

    def revalidate(
        self,
        *,
        tenant_id: str,
        evidence: list[VerifiedEvidenceChunk],
        principal_ids: tuple[str, ...],
        roles: tuple[str, ...],
    ) -> bool: ...
