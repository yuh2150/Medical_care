import pytest
from pydantic import ValidationError

from integration.litellm.demo_api import QUESTIONS, DemoQuestion, create_app


@pytest.mark.parametrize("body", [
    {"question": "Diagnose a patient"},
    {"question": QUESTIONS[0], "tenant_id": "other"},
    {"question": QUESTIONS[0], "document_ids": ["unapproved"]},
])
def test_public_demo_cannot_accept_arbitrary_prompt_or_corpus(body):
    with pytest.raises(ValidationError):
        DemoQuestion.model_validate(body)


def test_companion_rejects_default_stores_before_initialization(monkeypatch):
    for key in ("DATABASE_URL", "APP_DATABASE_URL", "FASTAPI_DATABASE_URL", "RAG_SYNTHETIC_DEMO_MODE",
                "RAG_EMBEDDING_PROVIDER", "RAG_OUTBOUND_LLM_POLICY", "RAG_KNOWLEDGE_CLASSIFICATION"):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(RuntimeError, match="dedicated synthetic stores"):
        create_app()
