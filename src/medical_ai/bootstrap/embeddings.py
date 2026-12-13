from medical_ai.core.settings import ApplicationSettings
from medical_ai.rag.application.ports import EmbeddingPort
from medical_ai.rag.infrastructure.embeddings.bge_m3 import BgeM3Embedding
from medical_ai.rag.infrastructure.embeddings.openai import OpenAiCompatibleEmbedding


def build_embeddings(settings: ApplicationSettings) -> EmbeddingPort:
    if settings.rag_embedding_provider == "litellm":
        return OpenAiCompatibleEmbedding(
            model=settings.rag_embedding_model, api_key=settings.rag_embedding_api_key or "",
            base_url=settings.rag_embedding_base_url or "", dimensions=settings.rag_embedding_dimensions,
        )
    return BgeM3Embedding(model_name=settings.rag_embedding_model_path or "BAAI/bge-m3")
