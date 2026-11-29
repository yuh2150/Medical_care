import os
from pathlib import Path
from typing import Any

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).parent.parent


class RagSettings(BaseSettings):
    # Server configuration
    host: str = Field(default="0.0.0.0", validation_alias=AliasChoices("RAG_HOST", "HOST"))
    port: int = Field(default=8000, validation_alias=AliasChoices("RAG_PORT", "PORT"))
    api_v1_str: str = Field(default="/v1", validation_alias=AliasChoices("RAG_API_V1_STR", "API_V1_STR"))
    debug: bool = Field(default=True, validation_alias=AliasChoices("RAG_DEBUG", "DEBUG"))
    environment: str = Field(default="development", validation_alias=AliasChoices("RAG_ENVIRONMENT", "ENVIRONMENT"))

    # LiteLLM / LLM configuration
    litellm_base_url: str = Field(
        default="http://localhost:4000",
        validation_alias=AliasChoices("RAG_LITELLM_BASE_URL", "LITELLM_BASE_URL"),
    )
    litellm_api_key: str = Field(
        default="sk-llmops",
        validation_alias=AliasChoices("RAG_LITELLM_API_KEY", "LITELLM_API_KEY"),
    )
    litellm_model: str = Field(
        default_factory=lambda: os.getenv("LITELLM_MODEL", "groq"),
        validation_alias=AliasChoices("RAG_LITELLM_MODEL", "LITELLM_MODEL"),
    )
    llm_temperature: float = Field(
        default=0.7,
        validation_alias=AliasChoices("RAG_LLM_TEMPERATURE", "LLM_TEMPERATURE"),
    )
    llm_max_tokens: int = Field(
        default=2048,
        validation_alias=AliasChoices("RAG_LLM_MAX_TOKENS", "LLM_MAX_TOKENS"),
    )
    llm_streaming: bool = Field(
        default=False,
        validation_alias=AliasChoices("RAG_LLM_STREAMING", "LLM_STREAMING"),
    )

    # RAG runtime configuration
    dataset_name: str = Field(
        default_factory=lambda: os.getenv("DATASET_NAME", "environment_battery"),
        validation_alias=AliasChoices("RAG_DATASET_NAME", "DATASET_NAME"),
    )
    chroma_persist_dir: str = Field(
        default_factory=lambda: str(PROJECT_ROOT / "infrastructure" / "storage" / "chromadb"),
        validation_alias=AliasChoices("RAG_CHROMA_PERSIST_DIR", "CHROMA_PERSIST_DIR"),
    )

    # Performance and cache
    cache_ttl: int = Field(default=3600, validation_alias=AliasChoices("RAG_CACHE_TTL", "CACHE_TTL"))
    max_response_length: int = Field(
        default=2048,
        validation_alias=AliasChoices("RAG_MAX_RESPONSE_LENGTH", "MAX_RESPONSE_LENGTH"),
    )
    redis_uri: str = Field(default="localhost:6378", validation_alias=AliasChoices("RAG_REDIS_URI", "REDIS_URI"))

    # Langfuse
    langfuse_secret_key: str | None = Field(
        default_factory=lambda: os.getenv("LANGFUSE_SECRET_KEY"),
        validation_alias=AliasChoices("RAG_LANGFUSE_SECRET_KEY", "LANGFUSE_SECRET_KEY"),
    )
    langfuse_public_key: str | None = Field(
        default_factory=lambda: os.getenv("LANGFUSE_PUBLIC_KEY"),
        validation_alias=AliasChoices("RAG_LANGFUSE_PUBLIC_KEY", "LANGFUSE_PUBLIC_KEY"),
    )
    langfuse_host: str | None = Field(
        default_factory=lambda: os.getenv("LANGFUSE_HOST"),
        validation_alias=AliasChoices("RAG_LANGFUSE_HOST", "LANGFUSE_HOST"),
    )

    # Guardrails
    guardrails_restapi_path: str = Field(
        default="guardrails/config_restapi",
        validation_alias=AliasChoices("RAG_GUARDRAILS_RESTAPI_PATH", "GUARDRAILS_RESTAPI_PATH"),
    )
    guardrails_sse_path: str = Field(
        default="guardrails/config_sse",
        validation_alias=AliasChoices("RAG_GUARDRAILS_SSE_PATH", "GUARDRAILS_SSE_PATH"),
    )

    # Storage credentials
    minio_endpoint: str | None = Field(
        default=None,
        validation_alias=AliasChoices("RAG_MINIO_ENDPOINT", "MINIO_ENDPOINT", "S3_ENDPOINT_URL"),
        description="MinIO endpoint, e.g. localhost:9000",
    )
    minio_access_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("RAG_MINIO_ACCESS_KEY", "MINIO_ACCESS_KEY", "S3_ACCESS_KEY"),
        description="MinIO access key",
    )
    minio_secret_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("RAG_MINIO_SECRET_KEY", "MINIO_SECRET_KEY", "S3_SECRET_KEY"),
        description="MinIO secret key",
    )
    minio_secure: bool = Field(default=False)

    embedding_model_name: str = Field(
        default="sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
    )

    @property
    def chroma_collection_name(self) -> str:
        return f"rag-pipeline-{self.dataset_name}"

    @property
    def llm_config(self) -> dict[str, Any]:
        return {
            "temperature": self.llm_temperature,
            "streaming": self.llm_streaming,
            "max_tokens": self.llm_max_tokens,
            "base_url": self.litellm_base_url,
            "api_key": self.litellm_api_key,
            "model": self.litellm_model,
            "model_kwargs": {"stream_options": {"include_usage": True}},
        }

    # Backward-compatible aliases for existing uppercase usage.
    @property
    def HOST(self) -> str:
        return self.host

    @property
    def PORT(self) -> int:
        return self.port

    @property
    def API_V1_STR(self) -> str:
        return self.api_v1_str

    @property
    def DEBUG(self) -> bool:
        return self.debug

    @property
    def ENVIRONMENT(self) -> str:
        return self.environment

    @property
    def CHROMA_COLLECTION_NAME(self) -> str:
        return self.chroma_collection_name

    @property
    def CHROMA_PERSIST_DIR(self) -> str:
        return self.chroma_persist_dir

    @property
    def REDIS_URI(self) -> str:
        return self.redis_uri

    @property
    def GUARDRAILS_RESTAPI_PATH(self) -> str:
        return self.guardrails_restapi_path

    @property
    def GUARDRAILS_SSE_PATH(self) -> str:
        return self.guardrails_sse_path

    @field_validator("minio_endpoint", "minio_access_key", "minio_secret_key")
    @classmethod
    def _strip_and_validate_non_empty(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        if not normalized:
            raise ValueError("must not be blank")
        return normalized

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )


SETTINGS = RagSettings()

APP_CONFIGS: dict[str, Any] = {
    "title": "RAG Ops - Production Architecture",
    "description": "Architecture RAG system with multi-LLM provider support via LiteLLM",
    "version": "1.0.0",
    "debug": SETTINGS.DEBUG,
}