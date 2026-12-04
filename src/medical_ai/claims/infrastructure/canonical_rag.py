from __future__ import annotations

from medical_ai.rag.application.services import CanonicalRagService
from medical_ai.rag.domain.models import VerifiedEvidenceChunk


class CanonicalClaimEvidenceRetriever:
    def __init__(self, service: CanonicalRagService) -> None:
        self._service = service

    def retrieve(self, *, tenant_id: str, claim: str, principal_ids: tuple[str, ...],
                 roles: tuple[str, ...], limit: int) -> list[VerifiedEvidenceChunk]:
        return self._service.retrieve_evidence(
            tenant_id=tenant_id, claim=claim, principal_ids=principal_ids,
            roles=roles, top_k=limit,
        )

    def revalidate(self, *, tenant_id: str, evidence: list[VerifiedEvidenceChunk],
                   principal_ids: tuple[str, ...], roles: tuple[str, ...]) -> bool:
        return self._service.revalidate_evidence(
            tenant_id=tenant_id, evidence=evidence,
            principal_ids=principal_ids, roles=roles,
        )
