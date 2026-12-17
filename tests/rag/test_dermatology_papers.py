import pytest

from medical_ai.rag.domain.knowledge import KnowledgeSource
from medical_ai.rag.infrastructure.sources import parse_source


def source():
    return KnowledgeSource(
        "paper-unit",
        "https://www.ebi.ac.uk/example",
        "PMC",
        "en",
        "dermatology",
        "CC-BY-PER-ARTICLE",
        "https://pmc.ncbi.nlm.nih.gov/tools/developers/",
        "unit authors",
        parser="pmc_xml",
    )


def test_explicit_cureus_cc_by_license_and_identifiers_are_preserved():
    raw = b"""<article article-type="review-article"><front><article-meta><article-id pub-id-type="doi">10.0000/unit</article-id>
    <article-id pub-id-type="pmc">PMC0000000</article-id><title-group><article-title>Unit review</article-title></title-group>
    <permissions><license><license-p>Creative Commons Attribution License CC-BY 4.0., which permits unrestricted use,
    provided the original author and source are credited.</license-p></license></permissions></article-meta></front>
    <body><sec><p>Unit synthetic paragraph with no clinical advice. This fixture represents publisher text solely to test
    extraction, attribution and the independent rights and clinical review boundaries. It contains no real treatment
    recommendation and must never be promoted as medical evidence.</p></sec></body></article>"""
    text, metadata = parse_source(source(), raw)
    assert metadata["doi"] == "10.0000/unit" and metadata["pmcid"] == "PMC0000000"
    assert metadata["clinical_review_status"] == "PENDING_REVIEW" and metadata["title"] == "Unit review"
    assert "synthetic paragraph" in text
    for forbidden in [raw.replace(b"CC-BY 4.0", b"CC-BY-NC 4.0"), raw.replace(b"review-article", b"retraction")]:
        with pytest.raises((PermissionError, ValueError)):
            parse_source(source(), forbidden)
