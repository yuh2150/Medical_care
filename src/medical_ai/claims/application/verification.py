from __future__ import annotations

import re
from hashlib import sha256
from uuid import uuid4

from medical_ai.claims.application.extraction import DeterministicClaimExtractor
from medical_ai.claims.application.ports import ClaimEvidenceRetrieverPort
from medical_ai.claims.domain.models import (
    ClinicalClaim,
    EvidenceSpan,
    SupportDecision,
    VerificationProvenance,
    VerificationResult,
)
from medical_ai.rag.domain.models import VerifiedEvidenceChunk

_SPACE = re.compile(r"\s+")
_TRUSTED_ANNOTATION_SOURCES = frozenset({"synthetic_benchmark", "clinician_reviewed"})


def _normalize(value: str) -> str:
    return _SPACE.sub(" ", value).strip().casefold().rstrip(". !?")


class ClaimVerificationService:
    """Fail-closed verification against explicitly reviewed evidence annotations."""

    def __init__(self, *, retriever: ClaimEvidenceRetrieverPort,
                 extractor: DeterministicClaimExtractor | None = None) -> None:
        self._retriever = retriever
        self._extractor = extractor or DeterministicClaimExtractor()

    def verify(
        self,
        *,
        tenant_id: str,
        text: str,
        principal_ids: tuple[str, ...] = (),
        roles: tuple[str, ...] = (),
        max_claims: int = 8,
        evidence_limit: int = 5,
        source_reference: str | None = None,
    ) -> VerificationResult:
        request_id = str(uuid4())
        claims = self._extractor.extract(
            text, source_reference=source_reference, max_claims=max_claims,
        )
        all_evidence: dict[str, EvidenceSpan] = {}
        decisions: list[SupportDecision] = []
        review_required = False
        for claim in claims:
            decision, evidence, retrieved = self._verify_claim(
                claim=claim, tenant_id=tenant_id, principal_ids=principal_ids,
                roles=roles, evidence_limit=evidence_limit,
            )
            if retrieved and not self._retriever.revalidate(
                tenant_id=tenant_id, evidence=retrieved,
                principal_ids=principal_ids, roles=roles,
            ):
                decision = SupportDecision(
                    claim_id=claim.claim_id,
                    verdict="INSUFFICIENT_EVIDENCE",
                    explanation="Evidence governance or revision changed during verification.",
                    uncertainty="HIGH",
                    verification_method="canonical_revision_revalidation_v1",
                    requires_review=True,
                )
                evidence = []
            for item in evidence:
                all_evidence[item.evidence_id] = item
            decisions.append(decision)
            review_required = review_required or decision.requires_review
        return VerificationResult(
            claims=claims,
            decisions=decisions,
            evidence=list(all_evidence.values()),
            status="REVIEW_REQUIRED" if review_required else "COMPLETED",
            requires_review=review_required,
            request_id=request_id,
            provenance=VerificationProvenance(),
        )

    def _verify_claim(
        self, *, claim: ClinicalClaim, tenant_id: str, principal_ids: tuple[str, ...],
        roles: tuple[str, ...], evidence_limit: int,
    ) -> tuple[SupportDecision, list[EvidenceSpan], list[VerifiedEvidenceChunk]]:
        if claim.extraction_status == "OUT_OF_SCOPE":
            return SupportDecision(
                claim_id=claim.claim_id, verdict="OUT_OF_SCOPE", evidence_ids=[],
                explanation="The bounded extractor found no supported medical-domain entity.",
                uncertainty="NOT_ESTIMATED", verification_method="deterministic_scope_v1",
            ), [], []
        if claim.extraction_status == "REVIEW_REQUIRED":
            return SupportDecision(
                claim_id=claim.claim_id, verdict="INSUFFICIENT_EVIDENCE", evidence_ids=[],
                explanation="The proposition is not atomic and requires human decomposition.",
                uncertainty="HIGH", verification_method="bounded_atomicity_gate_v1",
                requires_review=True,
            ), [], []
        retrieved = self._retriever.retrieve(
            tenant_id=tenant_id, claim=claim.normalized_proposition,
            principal_ids=principal_ids, roles=roles, limit=evidence_limit,
        )
        evidence = self._trusted_spans(claim, retrieved)
        supported = [item for item in evidence if item.annotated_verdict == "SUPPORTED"]
        refuted = [item for item in evidence if item.annotated_verdict == "REFUTED"]
        if supported and refuted:
            verdict, explanation, uncertainty, review = (
                "CONFLICTING", "Trusted evidence annotations conflict.", "HIGH", True,
            )
        elif supported:
            verdict, explanation, uncertainty, review = (
                "SUPPORTED", "Trusted reviewed evidence explicitly supports the proposition.", "LOW", False,
            )
        elif refuted:
            verdict, explanation, uncertainty, review = (
                "REFUTED", "Trusted reviewed evidence explicitly refutes the proposition.", "LOW", False,
            )
        else:
            verdict, explanation, uncertainty, review = (
                "INSUFFICIENT_EVIDENCE",
                "No matching clinician-reviewed or synthetic benchmark annotation was found.",
                "HIGH", True,
            )
        return SupportDecision(
            claim_id=claim.claim_id, verdict=verdict,
            evidence_ids=[item.evidence_id for item in evidence],
            explanation=explanation, uncertainty=uncertainty,
            verification_method="reviewed_annotation_entailment_v1",
            requires_review=review,
        ), evidence, retrieved

    @staticmethod
    def _trusted_spans(
        claim: ClinicalClaim, retrieved: list[VerifiedEvidenceChunk],
    ) -> list[EvidenceSpan]:
        result: list[EvidenceSpan] = []
        normalized_claim = _normalize(claim.normalized_proposition)
        for item in retrieved:
            annotations = item.chunk.metadata.get("claim_annotations", [])
            if not isinstance(annotations, list):
                continue
            for annotation in annotations[:20]:
                if not isinstance(annotation, dict):
                    continue
                source = annotation.get("annotation_source")
                verdict = annotation.get("verdict")
                proposition = annotation.get("claim")
                span = annotation.get("span")
                version = annotation.get("annotation_version")
                if (
                    source not in _TRUSTED_ANNOTATION_SOURCES
                    or verdict not in {"SUPPORTED", "REFUTED"}
                    or not isinstance(proposition, str)
                    or _normalize(proposition) != normalized_claim
                    or not isinstance(span, str)
                    or not span
                    or span not in item.chunk.text
                    or not isinstance(version, str)
                    or not version.strip()
                    or item.classification not in {"synthetic", "approved"}
                    or item.approval_status != "approved"
                ):
                    continue
                local_start = item.chunk.text.index(span)
                start = item.chunk.start_offset + local_start
                evidence_id = sha256(
                    f"{item.chunk.chunk_id}:{start}:{verdict}:{version}".encode()
                ).hexdigest()[:24]
                result.append(EvidenceSpan(
                    evidence_id=evidence_id,
                    document_id=item.chunk.document_id,
                    document_version=item.document_version,
                    chunk_id=item.chunk.chunk_id,
                    span_text=span,
                    span_digest=sha256(span.encode()).hexdigest(),
                    start_offset=start,
                    end_offset=start + len(span),
                    governance_revision=item.governance_revision,
                    classification=item.classification,
                    approval_status="approved",
                    source_name=item.source_name,
                    source_uri=item.source_uri,
                    annotation_source=source,
                    annotation_version=version,
                    annotated_verdict=verdict,
                ))
        return result
