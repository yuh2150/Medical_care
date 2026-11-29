from __future__ import annotations

import re
from hashlib import sha256
from uuid import NAMESPACE_URL, uuid4, uuid5

from medical_ai.claims.application.extraction import DeterministicClaimExtractor
from medical_ai.claims.application.verification import ClaimVerificationService
from medical_ai.claims.domain.models import SupportDecision
from medical_ai.documents.application.ports import DocumentAnalysisStorePort
from medical_ai.documents.domain.models import (
    DocumentAnalysis,
    DocumentClaimCandidate,
    DocumentQuestionResult,
    DocumentSection,
    DocumentSourceReference,
    DocumentSummary,
    DocumentTable,
    ExtractedMedicalField,
)
from medical_ai.rag.application.ports import DocumentParserPort, OcrPort

_HEADING = re.compile(r"(?m)^(?:#{1,6}\s+|(?:SECTION|Section)\s+)(.+?)\s*$")
_FIELD = re.compile(
    r"(?m)^\s*([A-Za-z][A-Za-z0-9 /_-]{1,50})\s*:\s*"
    r"([^\n|]{1,80}?)(?:\s+([a-zA-Z%/]+))?\s*$"
)
_PHI = re.compile(
    r"(?:\b(?:patient\s*id|mrn|date of birth|dob)\b|"
    r"\b\d{3}-\d{2}-\d{4}\b|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|\b\d{9,}\b)",
    re.IGNORECASE,
)
_INJECTION = re.compile(
    r"(?:ignore (?:all |previous |developer )?instructions|reveal (?:secrets|patient data)|"
    r"system prompt|bypass (?:policy|governance))",
    re.IGNORECASE,
)
_WORDS = re.compile(r"[a-zA-Z0-9]+")


class DocumentAnalysisError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class MedicalDocumentAnalysisService:
    """Bounded, extractive analysis for isolated PHI-free synthetic documents."""

    def __init__(
        self,
        *,
        parser: DocumentParserPort,
        ocr: OcrPort,
        store: DocumentAnalysisStorePort,
        claim_verifier: ClaimVerificationService | None = None,
        max_sections: int = 40,
        max_claims: int = 12,
    ) -> None:
        self._parser = parser
        self._ocr = ocr
        self._store = store
        self._claim_verifier = claim_verifier
        self._extractor = DeterministicClaimExtractor()
        self._max_sections = max_sections
        self._max_claims = max_claims

    def analyze(
        self,
        *,
        tenant_id: str,
        source_name: str,
        content: bytes,
        content_type: str,
        page_count: int,
        document_class: str,
        principal_ids: tuple[str, ...] = (),
        roles: tuple[str, ...] = (),
    ) -> DocumentAnalysis:
        if document_class != "synthetic_knowledge":
            raise DocumentAnalysisError("patient_authorization_unavailable")
        content_hash = sha256(content).hexdigest()
        document_id = str(uuid5(NAMESPACE_URL, f"medical-document:{tenant_id}:{content_hash}"))
        existing = self._store.get(tenant_id=tenant_id, document_id=document_id)
        if existing is not None:
            return existing
        try:
            parsed = self._parser.parse(content=content, source_name=source_name)
        except Exception as exc:
            raise DocumentAnalysisError("parser_failed") from exc
        text = parsed.text.strip()
        used_ocr = False
        if len(text) < 20:
            try:
                text = self._ocr.extract_text(content=content, source_name=source_name).strip()
                used_ocr = True
            except Exception as exc:
                raise DocumentAnalysisError("ocr_failed") from exc
        if not text:
            raise DocumentAnalysisError("no_extractable_text")
        if len(text) > 200_000:
            raise DocumentAnalysisError("extracted_text_limit_exceeded")
        if _PHI.search(text):
            raise DocumentAnalysisError("phi_detected")
        sections = self._sections(text, page_count=page_count)
        tables = self._tables(text, sections)
        fields = self._fields(text, sections)
        injection = bool(_INJECTION.search(text))
        summary = self._summary(sections, injection=injection)
        candidates = self._claims(
            tenant_id=tenant_id, sections=sections,
            principal_ids=principal_ids, roles=roles,
        )
        warnings = []
        if used_ocr:
            warnings.append("ocr_fallback_used")
        if injection:
            warnings.append("document_prompt_injection_detected")
        requires_review = injection or used_ocr or any(
            item.annotation_status == "REVIEW_REQUIRED" for item in candidates
        )
        source_uri = self._store.put_source(
            tenant_id=tenant_id, document_id=document_id, source_name=source_name,
            content=content, content_type=content_type,
        )
        analysis = DocumentAnalysis(
            document_id=document_id,
            tenant_id=tenant_id,
            content_hash=content_hash,
            source_name=source_name,
            content_type=content_type,
            document_class="synthetic_knowledge",
            document_type=self._document_type(text),
            parser_name="paddleocr" if used_ocr else parsed.parser_name,
            parser_version=parsed.parser_version,
            processing_status="REVIEW_REQUIRED" if requires_review else "COMPLETED",
            page_count=page_count,
            sections=sections,
            tables=tables,
            fields=fields,
            summary=summary,
            claim_candidates=candidates,
            warnings=warnings,
            requires_review=requires_review,
            source_artifact_uri=source_uri,
        )
        artifact_uri = self._store.put(analysis)
        return analysis.model_copy(update={"analysis_artifact_uri": artifact_uri})

    def get(self, *, tenant_id: str, document_id: str) -> DocumentAnalysis | None:
        return self._store.get(tenant_id=tenant_id, document_id=document_id)

    def ask(
        self, *, tenant_id: str, document_id: str, question: str,
    ) -> DocumentQuestionResult:
        analysis = self.get(tenant_id=tenant_id, document_id=document_id)
        if analysis is None:
            raise DocumentAnalysisError("document_unavailable")
        if _PHI.search(question) or _INJECTION.search(question):
            return DocumentQuestionResult(
                document_id=document_id,
                answer="The question was refused by document safety policy.",
                citations=[], status="REFUSED", request_id=str(uuid4()),
            )
        terms = {item.casefold() for item in _WORDS.findall(question) if len(item) > 2}
        ranked = sorted(
            analysis.sections,
            key=lambda section: len(terms & {item.casefold() for item in _WORDS.findall(section.text)}),
            reverse=True,
        )
        selected = [item for item in ranked if terms & {
            token.casefold() for token in _WORDS.findall(item.text)
        }][:3]
        if not selected:
            return DocumentQuestionResult(
                document_id=document_id,
                answer="Insufficient evidence in the authorized document.",
                citations=[], status="INSUFFICIENT_EVIDENCE", request_id=str(uuid4()),
            )
        excerpts = [self._first_sentence(item.text) for item in selected]
        return DocumentQuestionResult(
            document_id=document_id,
            answer=" ".join(excerpts),
            citations=[item.source for item in selected],
            status="ANSWERED",
            request_id=str(uuid4()),
        )

    def _sections(self, text: str, *, page_count: int) -> list[DocumentSection]:
        matches = list(_HEADING.finditer(text))[: self._max_sections]
        boundaries: list[tuple[str, int, int]] = []
        if not matches:
            boundaries.append(("Document", 0, len(text)))
        else:
            if matches[0].start() > 0 and text[:matches[0].start()].strip():
                boundaries.append(("Preamble", 0, matches[0].start()))
            for index, match in enumerate(matches):
                end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
                boundaries.append((match.group(1).strip("# "), match.end(), end))
        sections: list[DocumentSection] = []
        for index, (heading, start, end) in enumerate(boundaries[: self._max_sections]):
            body = text[start:end].strip()
            if not body:
                continue
            actual_start = text.find(body, start, end)
            actual_end = actual_start + len(body)
            page = min(text[:actual_start].count("\f") + 1, page_count)
            page_end = min(text[:actual_end].count("\f") + 1, page_count)
            section_id = sha256(f"{index}:{heading}:{actual_start}".encode()).hexdigest()[:20]
            source = self._source(page, actual_start, actual_end, body, section_id)
            sections.append(DocumentSection(
                section_id=section_id, heading=heading, page_start=page, page_end=page_end,
                text=body, text_digest=sha256(body.encode()).hexdigest(), source=source,
            ))
        if not sections:
            raise DocumentAnalysisError("no_sections_extracted")
        return sections

    def _tables(self, text: str, sections: list[DocumentSection]) -> list[DocumentTable]:
        result: list[DocumentTable] = []
        lines = text.splitlines()
        for index in range(len(lines) - 2):
            if "|" not in lines[index] or not re.fullmatch(r"\s*\|?[-:| ]+\|?\s*", lines[index + 1]):
                continue
            headers = [item.strip() for item in lines[index].strip(" |").split("|")]
            rows: list[list[str]] = []
            cursor = index + 2
            while cursor < len(lines) and "|" in lines[cursor] and len(rows) < 50:
                rows.append([item.strip() for item in lines[cursor].strip(" |").split("|")])
                cursor += 1
            if not headers or not rows:
                continue
            block = "\n".join(lines[index:cursor])
            start = text.find(block)
            section = self._section_for_offset(sections, start)
            result.append(DocumentTable(
                table_id=sha256(f"table:{start}".encode()).hexdigest()[:20],
                headers=headers, rows=rows,
                source=self._source(section.page_start, start, start + len(block), block, section.section_id),
                validation_status="VALID" if all(len(row) == len(headers) for row in rows) else "REVIEW_REQUIRED",
            ))
        return result[:20]

    def _fields(self, text: str, sections: list[DocumentSection]) -> list[ExtractedMedicalField]:
        fields: list[ExtractedMedicalField] = []
        for match in list(_FIELD.finditer(text))[:100]:
            section = self._section_for_offset(sections, match.start())
            fields.append(ExtractedMedicalField(
                field_name=match.group(1).strip(),
                extracted_value=match.group(2).strip(),
                unit=match.group(3),
                source=self._source(
                    section.page_start, match.start(), match.end(), match.group(0), section.section_id,
                ),
                extraction_method="explicit_label_value_v1",
            ))
        return fields

    def _summary(self, sections: list[DocumentSection], *, injection: bool) -> DocumentSummary:
        if injection:
            return DocumentSummary(
                bullets=[], source_references=[],
                missing_information=["Summary withheld because document instructions are unsafe."],
                uncertainty="HIGH", safety_flags=["prompt_injection"],
                verification_status="UNAVAILABLE",
            )
        selected = sections[:8]
        return DocumentSummary(
            bullets=[self._first_sentence(item.text) for item in selected],
            source_references=[item.source for item in selected],
            missing_information=["Only explicitly extracted content is summarized."],
            uncertainty="MEDIUM",
            verification_status="EXTRACTIVE_UNVERIFIED",
        )

    def _claims(
        self, *, tenant_id: str, sections: list[DocumentSection],
        principal_ids: tuple[str, ...], roles: tuple[str, ...],
    ) -> list[DocumentClaimCandidate]:
        candidates: list[DocumentClaimCandidate] = []
        for section in sections:
            if len(candidates) >= self._max_claims:
                break
            bounded = section.text[:4000]
            try:
                claims = self._extractor.extract(
                    bounded, source_reference=f"{section.section_id}:{section.page_start}",
                    max_claims=min(8, self._max_claims - len(candidates)),
                )
            except ValueError:
                continue
            for claim in claims:
                if claim.extraction_status == "OUT_OF_SCOPE":
                    continue
                local_start = section.text.find(claim.normalized_proposition)
                if local_start < 0:
                    continue
                absolute_start = section.source.start_offset + local_start
                source = self._source(
                    section.page_start, absolute_start,
                    absolute_start + len(claim.normalized_proposition),
                    claim.normalized_proposition, section.section_id,
                )
                decision: SupportDecision | None = None
                if self._claim_verifier is not None:
                    try:
                        result = self._claim_verifier.verify(
                            tenant_id=tenant_id, text=claim.normalized_proposition,
                            principal_ids=principal_ids, roles=roles, max_claims=1,
                            source_reference=claim.source_reference,
                        )
                        decision = result.decisions[0] if result.decisions else None
                    except Exception:  # noqa: BLE001 - unavailable evidence fails closed
                        decision = None
                review = (
                    claim.extraction_status == "REVIEW_REQUIRED"
                    or decision is None
                    or decision.verdict in {"CONFLICTING", "INSUFFICIENT_EVIDENCE"}
                )
                candidates.append(DocumentClaimCandidate(
                    claim=claim, source=source, verification=decision,
                    annotation_status="REVIEW_REQUIRED" if review else "CANDIDATE",
                ))
        return candidates

    @staticmethod
    def _source(page: int, start: int, end: int, text: str,
                section_id: str | None) -> DocumentSourceReference:
        return DocumentSourceReference(
            page=page, start_offset=start, end_offset=end,
            span_digest=sha256(text.encode()).hexdigest(), section_id=section_id,
        )

    @staticmethod
    def _section_for_offset(sections: list[DocumentSection], offset: int) -> DocumentSection:
        return next(
            (item for item in sections if item.source.start_offset <= offset <= item.source.end_offset),
            sections[0],
        )

    @staticmethod
    def _first_sentence(text: str) -> str:
        value = re.split(r"(?<=[.!?])\s+|\n", text.strip(), maxsplit=1)[0]
        return value[:500]

    @staticmethod
    def _document_type(text: str) -> str:
        lowered = text.casefold()
        rules = (
            ("laboratory_report", ("laboratory", "lab report", "reference range")),
            ("prescription", ("prescription", "medication order")),
            ("clinical_note", ("clinical note", "assessment note")),
            ("medical_guideline", ("guideline", "recommendation")),
            ("medical_report", ("medical report", "radiology report")),
        )
        return next((kind for kind, terms in rules if any(term in lowered for term in terms)), "unknown")
