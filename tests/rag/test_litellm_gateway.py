from types import SimpleNamespace

import httpx
import pytest
from openai import OpenAIError

from medical_ai.bootstrap.embeddings import build_embeddings
from medical_ai.core.settings import ApplicationSettings
from medical_ai.rag.infrastructure.embeddings.bge_m3 import BgeM3Embedding
from medical_ai.rag.infrastructure.embeddings.openai import OpenAiCompatibleEmbedding
from medical_ai.rag.infrastructure.llm.openai import OpenAiCompatibleLlm
from medical_ai.rag.infrastructure.openai_config import openai_base_url


def adapter(response):
    instance = OpenAiCompatibleEmbedding(model="bge-m3", api_key="unit-only", base_url="http://localhost:4001",
                                         dimensions=2)
    calls = []

    def create(path, *, json):
        assert path == "embeddings"
        calls.append(json)
        if isinstance(response, Exception):
            raise response
        return SimpleNamespace(raise_for_status=lambda: None,
                               json=lambda: {"data": [vars(item) for item in response]})

    instance._client = SimpleNamespace(post=create)
    return instance, calls


def test_embedding_reorders_batch_normalizes_and_uses_same_model_for_queries():
    instance, calls = adapter([SimpleNamespace(index=1, embedding=[0.0, 2.0]),
                               SimpleNamespace(index=0, embedding=[3.0, 4.0])])
    assert instance.embed_documents(["first", "second"]) == [[0.6, 0.8], [0.0, 1.0]]
    instance._client.post = lambda *_, **__: SimpleNamespace(
        raise_for_status=lambda: None, json=lambda: {"data": [{"index": 0, "embedding": [3.0, 4.0]}]})
    assert instance.embed_query("query") == [0.6, 0.8]
    assert calls[0]["model"] == "bge-m3"
    assert instance.model_name == "litellm/bge-m3"
    assert instance._base_url == "http://localhost:4001/v1"


@pytest.mark.parametrize("items", [
    [], [SimpleNamespace(index=1, embedding=[1.0, 0.0])],
    [SimpleNamespace(index=0, embedding=[1.0])],
    [SimpleNamespace(index=0, embedding=[float("nan"), 0.0])],
    [SimpleNamespace(index=0, embedding=[0.0, 0.0])],
])
def test_embedding_rejects_corrupt_gateway_vectors(items):
    instance, _ = adapter(items)
    with pytest.raises(RuntimeError, match="Embedding gateway returned"):
        instance.embed_documents(["synthetic"])


def test_gateway_failure_is_redacted_and_does_not_fallback():
    instance, calls = adapter(httpx.HTTPError("unit-secret and sensitive request body"))
    with pytest.raises(RuntimeError) as error:
        instance.embed_query("synthetic")
    assert "unit-secret" not in str(error.value)
    assert "sensitive" not in str(error.value)
    assert len(calls) == 1
    assert instance.embed_documents([]) == []
    assert len(calls) == 1


def test_batch_limit_preserves_all_inputs():
    instance, calls = adapter([])

    def create(path, *, json):
        calls.append(json)
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {
            "data": [{"index": i, "embedding": [1.0, 0.0]} for i, _ in enumerate(json["input"])]})

    instance._client.post = create
    assert len(instance.embed_documents(["synthetic"] * 65)) == 65
    assert [len(c["input"]) for c in calls] == [32, 32, 1]


@pytest.mark.parametrize("url", ["http://localhost:4001", "http://localhost:4001/v1/"])
def test_gateway_base_url_has_exactly_one_v1(url):
    assert openai_base_url(url) == "http://localhost:4001/v1"


@pytest.mark.parametrize("url", ["ftp://host", "http://user:password@host", "http://host?key=secret", "http://host#secret"])
def test_url_cannot_carry_credentials(url):
    with pytest.raises(ValueError):
        openai_base_url(url)


def test_local_default_and_gateway_factory_preserve_governance(monkeypatch):
    for key in ("RAG_EMBEDDING_PROVIDER", "RAG_EMBEDDING_MODEL_PATH"):
        monkeypatch.delenv(key, raising=False)
    settings = ApplicationSettings.from_env()
    assert isinstance(build_embeddings(settings), BgeM3Embedding)
    monkeypatch.setenv("RAG_EMBEDDING_PROVIDER", "litellm")
    monkeypatch.setenv("LITELLM_BASE_URL", "http://localhost:4001/v1")
    monkeypatch.setenv("LITELLM_API_KEY", "unit-only")
    monkeypatch.delenv("QDRANT_COLLECTION", raising=False)
    with pytest.raises(ValueError, match="separate QDRANT_COLLECTION"):
        ApplicationSettings.from_env()
    monkeypatch.setenv("QDRANT_COLLECTION", "unit-gateway-v1")
    settings = ApplicationSettings.from_env()
    assert isinstance(build_embeddings(settings), OpenAiCompatibleEmbedding)
    assert settings.rag_outbound_llm_policy == "blocked"
    assert settings.rag_knowledge_classification == "restricted"
    assert not settings.rag_synthetic_demo_mode


def test_llm_gateway_failure_is_redacted(monkeypatch):
    import langchain_openai

    def fail(**kwargs):
        assert kwargs["base_url"] == "http://localhost:4001/v1"
        assert kwargs["max_retries"] == 0
        raise OpenAIError("unit-secret and prompt body")

    monkeypatch.setattr(langchain_openai, "ChatOpenAI", fail)
    instance = OpenAiCompatibleLlm(model="qwen4-local", api_key="unit-secret", base_url="http://localhost:4001")
    with pytest.raises(RuntimeError, match="LLM gateway request failed") as error:
        instance.complete(prompt="synthetic")
    assert "unit-secret" not in str(error.value)
