"""Publisher rights and clinical approval are independent knowledge boundaries."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass
from hashlib import sha256


@dataclass(frozen=True, slots=True)
class KnowledgeSource:
    source_id: str
    url: str
    publisher: str
    language: str
    specialty: str
    license_id: str
    license_url: str
    attribution: str
    parser: str = "html"
    content_selector: str = "main"
    noncommercial_only: bool = False
    rights_verified: bool = False
    reliability_basis: str = "publisher_identity_only; not clinical review"

    def permits_ingestion(self, *, research_only: bool) -> bool:
        return (
            self.rights_verified
            and self.license_id not in {"UNKNOWN", "PENDING_PERMISSION"}
            and (research_only or not self.noncommercial_only)
        )


def clean_knowledge_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text.replace("\x00", ""))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return "\n\n".join(re.sub(r"[ \t]+", " ", part).strip() for part in re.split(r"\n\s*\n", text) if part.strip())


def knowledge_metadata(
    source: KnowledgeSource, *, raw_sha256: str, text: str, retrieved_at: str, previous_sha256: str | None = None
) -> dict:
    digest = sha256(text.encode("utf-8")).hexdigest()
    return {
        **asdict(source),
        "raw_sha256": raw_sha256,
        "text_sha256": digest,
        "retrieved_at": retrieved_at,
        "version": digest,
        "supersedes_sha256": previous_sha256,
        "classification": "restricted",
        "approval_status": "draft",
        "clinical_review_status": "PENDING_REVIEW",
        "clinical_reliability_score": None,
        "rights_approval_is_not_clinical_approval": True,
    }
