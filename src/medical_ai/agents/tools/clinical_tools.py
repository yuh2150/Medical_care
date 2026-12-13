"""Allowed Core tool arguments; execution uses the authenticated Core gateway."""

CLINICAL_FIELDS = {
    "summarize_clinical_case": {"patientId"},
    "draft_clinical_note": {"patientId"},
    "verify_medical_claim": {"query"},
    "medical_rag_search": {"query"},
    "suggest_differential_diagnosis": {"query"},
    "query_knowledge_graph": {"query"},
    "search_clinical_guidelines": {"query"},
    "request_human_review": {"draftId", "reviewerId"},
}
