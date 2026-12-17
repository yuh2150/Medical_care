from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

from medical_ai.core.env import bool_env_first, env_first
from medical_ai.core.errors import ConfigError


@dataclass(frozen=True)
class ApplicationSettings:
    """Canonical runtime settings consumed by bootstrap and platform adapters."""

    environment: str
    service_name: str
    database_url: str
    s3_endpoint_url: str | None
    s3_access_key: str | None
    s3_secret_key: str | None
    s3_region: str
    s3_bucket: str
    celery_broker_url: str
    celery_backend_url: str
    celery_queue: str
    database_init_on_startup: bool
    qdrant_url: str
    qdrant_collection: str
    rag_retrieval_mode: str
    rag_bm25_enabled: bool
    rag_opensearch_url: str | None
    rag_opensearch_index: str
    rag_dense_top_k: int
    rag_bm25_top_k: int
    rag_fusion_top_k: int
    rag_rrf_k: int
    rag_reranker_enabled: bool
    rag_reranker_model: str
    rag_final_top_k: int
    rag_chunk_size: int
    rag_chunk_overlap: int
    rag_llm_model: str
    rag_llm_api_key: str | None
    rag_llm_base_url: str | None
    rag_outbound_llm_policy: str
    rag_knowledge_classification: str
    rag_outbound_provider: str
    rag_outbound_allowed_providers: str
    rag_outbound_allowed_tenants: str
    rag_outbound_allowed_purposes: str
    rag_synthetic_demo_mode: bool
    hitl_enabled: bool
    hitl_checkpoint_encryption_key: str | None
    hitl_token_ttl_seconds: int
    hitl_retention_days: int
    ai08_synthetic_demo_enabled: bool
    mlflow_tracking_uri: str | None
    model_uri: str | None
    model_name: str
    model_alias: str | None
    model_preload_on_startup: bool
    skin_model_checkpoint: str = "artifacts/skin22/model/model.pt"
    skin_model_metadata: str = "artifacts/skin22/model/metadata.json"
    skin_calibration_artifact: str = "artifacts/skin22/model/calibration.json"
    skin_ood_threshold_artifact: str = "artifacts/skin22/model/ood.json"
    skin_artifact_retention_days: int = 30
    skin_model_runtime: str = "onnx"
    skin_model_onnx: str | None = "artifacts/skin22/model/model.onnx"
    skin_model_provider: str = "auto"
    s3_server_side_encryption: str | None = None
    s3_kms_key_id: str | None = None
    rag_medical_query_enabled: bool = False
    rag_semantic_chunking_enabled: bool = False
    rag_agentic_enabled: bool = False
    rag_reranker_original_query: bool = False
    rag_reranker_include_title: bool = False
    rag_reranker_weight: float = 1.0
    rag_bm25_title_boost: float = 2.0
    rag_rerank_top_k: int = 40
    rag_context_document_quota: int = 2
    rag_context_token_budget: int = 6000
    kg_enabled: bool = False
    kg_adaptive_enabled: bool = False
    kg_storage_enabled: bool = False
    kg_uri: str = "bolt://127.0.0.1:57687"
    kg_username: str = "neo4j"
    kg_password: str = ""
    kg_snapshot_manifest: str | None = None
    kg_ontology_registry: str = "configs/knowledge_graph/ontology_registry.json"
    rag_embedding_provider: str = "local"
    rag_embedding_model: str = "bge-m3"
    rag_embedding_api_key: str | None = None
    rag_embedding_base_url: str | None = None
    rag_embedding_dimensions: int = 1024
    rag_embedding_model_path: str | None = None

    @classmethod
    def from_env(cls) -> ApplicationSettings:
        environment = (env_first("ENVIRONMENT", default="local") or "local").strip().lower()
        database_url = env_first("FASTAPI_DATABASE_URL", "APP_DATABASE_URL", "DATABASE_URL", "POSTGRES_URL")
        if not database_url:
            if environment in {"prod", "production", "staging"}:
                postgres_password = env_first("POSTGRES_PASSWORD")
                if not postgres_password or postgres_password.lower() in {"postgres", "changeme", "change_me"}:
                    raise RuntimeError(
                        "DATABASE_URL or a non-default POSTGRES_PASSWORD is required in staging/production"
                    )
                host = env_first("POSTGRES_HOST", default="localhost") or "localhost"
                port = env_first("POSTGRES_PORT", default="5432") or "5432"
                user = env_first("POSTGRES_USER", default="postgres") or "postgres"
                database = env_first("POSTGRES_DB", default="medicalcare") or "medicalcare"
                database_url = f"postgresql+psycopg2://{user}:{postgres_password}@{host}:{port}/{database}"
            else:
                host = env_first("POSTGRES_HOST", default="localhost") or "localhost"
                port = env_first("POSTGRES_PORT", default="5432") or "5432"
                user = env_first("POSTGRES_USER", default="postgres") or "postgres"
                password = env_first("POSTGRES_PASSWORD", default="postgres") or "postgres"
                database = env_first("POSTGRES_DB", default="medicalcare") or "medicalcare"
                database_url = f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{database}"

        settings = cls(
            rag_embedding_provider=env_first("RAG_EMBEDDING_PROVIDER", default="local") or "local",
            rag_embedding_model=env_first("RAG_EMBEDDING_MODEL", default="bge-m3") or "bge-m3",
            rag_embedding_api_key=env_first("RAG_EMBEDDING_API_KEY", "LITELLM_API_KEY"),
            rag_embedding_base_url=env_first("RAG_EMBEDDING_BASE_URL", "LITELLM_BASE_URL"),
            rag_embedding_dimensions=int(env_first("RAG_EMBEDDING_DIMENSIONS", default="1024") or "1024"),
            rag_embedding_model_path=env_first("RAG_EMBEDDING_MODEL_PATH"),
            rag_medical_query_enabled=bool_env_first("RAG_MEDICAL_QUERY_ENABLED", default=False),
            rag_semantic_chunking_enabled=bool_env_first("RAG_SEMANTIC_CHUNKING_ENABLED", default=False),
            rag_agentic_enabled=bool_env_first("RAG_AGENTIC_ENABLED", default=False),
            kg_enabled=bool_env_first("KG_ENABLED", default=False),
            kg_adaptive_enabled=bool_env_first("KG_ADAPTIVE_ENABLED", default=False),
            kg_storage_enabled=bool_env_first("KG_STORAGE_ENABLED", default=False),
            kg_uri=env_first("KG_URI", default="bolt://127.0.0.1:57687") or "bolt://127.0.0.1:57687",
            kg_username=env_first("KG_USERNAME", default="neo4j") or "neo4j",
            kg_password=env_first("KG_PASSWORD", default="") or "",
            kg_snapshot_manifest=env_first("KG_SNAPSHOT_MANIFEST"),
            kg_ontology_registry=env_first(
                "KG_ONTOLOGY_REGISTRY", default="configs/knowledge_graph/ontology_registry.json"
            )
            or "configs/knowledge_graph/ontology_registry.json",
            rag_reranker_original_query=bool_env_first("RAG_RERANKER_ORIGINAL_QUERY", default=False),
            rag_reranker_include_title=bool_env_first("RAG_RERANKER_INCLUDE_TITLE", default=False),
            rag_reranker_weight=float(env_first("RAG_RERANKER_WEIGHT", default="1.0") or "1.0"),
            rag_bm25_title_boost=float(env_first("RAG_BM25_TITLE_BOOST", default="2.0") or "2.0"),
            rag_rerank_top_k=int(env_first("RAG_RERANK_TOP_K", default="40") or "40"),
            rag_context_document_quota=int(env_first("RAG_CONTEXT_DOCUMENT_QUOTA", default="2") or "2"),
            rag_context_token_budget=int(env_first("RAG_CONTEXT_TOKEN_BUDGET", default="6000") or "6000"),
            environment=env_first("ENVIRONMENT", "APP_ENV", default="local") or "local",
            service_name=env_first("SERVICE_NAME", default="medical-care-service") or "medical-care-service",
            database_url=database_url,
            s3_endpoint_url=env_first("S3_ENDPOINT_URL", "MINIO_ENDPOINT"),
            s3_access_key=env_first("S3_ACCESS_KEY", "MINIO_ACCESS_KEY", "MINIO_ROOT_USER"),
            s3_secret_key=env_first("S3_SECRET_KEY", "MINIO_SECRET_KEY", "MINIO_ROOT_PASSWORD"),
            s3_region=env_first("S3_REGION", default="us-east-1") or "us-east-1",
            s3_bucket=env_first("S3_BUCKET", "MINIO_BUCKET", default="medicalcare") or "medicalcare",
            celery_broker_url=env_first("CELERY_BROKER_URL", default="redis://localhost:6379/0")
            or "redis://localhost:6379/0",
            celery_backend_url=env_first("CELERY_BACKEND_URL", default="redis://localhost:6379/1")
            or "redis://localhost:6379/1",
            celery_queue=env_first("CELERY_QUEUE", default="celery") or "celery",
            database_init_on_startup=bool_env_first("DATABASE_INIT_ON_STARTUP", default=False),
            qdrant_url=env_first("QDRANT_URL", default="http://localhost:6333") or "http://localhost:6333",
            qdrant_collection=env_first("QDRANT_COLLECTION", default="medical-ai-rag") or "medical-ai-rag",
            rag_retrieval_mode=env_first("RAG_RETRIEVAL_MODE", default="dense") or "dense",
            rag_bm25_enabled=bool_env_first("RAG_BM25_ENABLED", default=False),
            rag_opensearch_url=env_first("OPENSEARCH_URL"),
            rag_opensearch_index=env_first("OPENSEARCH_INDEX", default="medical-ai-rag") or "medical-ai-rag",
            rag_dense_top_k=int(env_first("RAG_DENSE_TOP_K", default="50") or "50"),
            rag_bm25_top_k=int(env_first("RAG_BM25_TOP_K", default="50") or "50"),
            rag_fusion_top_k=int(env_first("RAG_FUSION_TOP_K", default="40") or "40"),
            rag_rrf_k=int(env_first("RAG_RRF_K", default="60") or "60"),
            rag_reranker_enabled=bool_env_first("RAG_RERANKER_ENABLED", default=False),
            rag_reranker_model=env_first("RAG_RERANKER_MODEL", default="BAAI/bge-reranker-v2-m3")
            or "BAAI/bge-reranker-v2-m3",
            rag_final_top_k=int(env_first("RAG_FINAL_TOP_K", default="8") or "8"),
            rag_chunk_size=int(env_first("RAG_CHUNK_SIZE", default="1200") or "1200"),
            rag_chunk_overlap=int(env_first("RAG_CHUNK_OVERLAP", default="160") or "160"),
            rag_llm_model=env_first("RAG_LLM_MODEL", "OPENAI_MODEL", default="gpt-4o-mini") or "gpt-4o-mini",
            rag_llm_api_key=env_first("RAG_LLM_API_KEY", "OPENAI_API_KEY", "LITELLM_API_KEY"),
            rag_llm_base_url=env_first("RAG_LLM_BASE_URL", "OPENAI_BASE_URL", "LITELLM_BASE_URL"),
            rag_outbound_llm_policy=env_first("RAG_OUTBOUND_LLM_POLICY", default="blocked") or "blocked",
            rag_knowledge_classification=env_first("RAG_KNOWLEDGE_CLASSIFICATION", default="restricted")
            or "restricted",
            rag_outbound_provider=env_first("RAG_OUTBOUND_PROVIDER", default="unconfigured") or "unconfigured",
            rag_outbound_allowed_providers=env_first("RAG_OUTBOUND_ALLOWED_PROVIDERS", default="") or "",
            rag_outbound_allowed_tenants=env_first("RAG_OUTBOUND_ALLOWED_TENANTS", default="") or "",
            rag_outbound_allowed_purposes=env_first("RAG_OUTBOUND_ALLOWED_PURPOSES", default="medical_knowledge")
            or "medical_knowledge",
            rag_synthetic_demo_mode=bool_env_first("RAG_SYNTHETIC_DEMO_MODE", default=False),
            hitl_enabled=bool_env_first("HITL_ENABLED", default=False),
            hitl_checkpoint_encryption_key=env_first("HITL_CHECKPOINT_ENCRYPTION_KEY"),
            hitl_token_ttl_seconds=int(env_first("HITL_TOKEN_TTL_SECONDS", default="1800") or "1800"),
            hitl_retention_days=int(env_first("HITL_RETENTION_DAYS", default="30") or "30"),
            ai08_synthetic_demo_enabled=bool_env_first("AI08_SYNTHETIC_DEMO_ENABLED", default=False),
            mlflow_tracking_uri=env_first("MLFLOW_TRACKING_URI"),
            model_uri=env_first("MODEL_URI"),
            model_name=env_first("MODEL_NAME", default="skin22-efficientnet-b0") or "skin22-efficientnet-b0",
            model_alias=env_first("MODEL_ALIAS", default="champion") or "champion",
            model_preload_on_startup=bool_env_first("MODEL_PRELOAD_ON_STARTUP", default=False),
            skin_model_checkpoint=env_first("SKIN_MODEL_CHECKPOINT", default="artifacts/skin22/model/model.pt")
            or "artifacts/skin22/model/model.pt",
            skin_model_metadata=env_first("SKIN_MODEL_METADATA", default="artifacts/skin22/model/metadata.json")
            or "artifacts/skin22/model/metadata.json",
            skin_calibration_artifact=env_first(
                "SKIN_CALIBRATION_ARTIFACT", default="artifacts/skin22/model/calibration.json"
            )
            or "artifacts/skin22/model/calibration.json",
            skin_ood_threshold_artifact=env_first(
                "SKIN_OOD_THRESHOLD_ARTIFACT", default="artifacts/skin22/model/ood.json"
            )
            or "artifacts/skin22/model/ood.json",
            skin_artifact_retention_days=int(env_first("SKIN_ARTIFACT_RETENTION_DAYS", default="30") or "30"),
            skin_model_runtime=env_first("SKIN_MODEL_RUNTIME", default="onnx") or "onnx",
            skin_model_onnx=env_first("SKIN_MODEL_ONNX", default="artifacts/skin22/model/model.onnx"),
            skin_model_provider=env_first("SKIN_MODEL_PROVIDER", default="auto") or "auto",
            s3_server_side_encryption=env_first("S3_SERVER_SIDE_ENCRYPTION"),
            s3_kms_key_id=env_first("S3_KMS_KEY_ID"),
        )
        if settings.rag_retrieval_mode not in {"dense", "hybrid"}:
            raise ValueError("RAG_RETRIEVAL_MODE must be 'dense' or 'hybrid'")
        if settings.skin_model_provider not in {"auto", "local", "mlflow"}:
            raise ValueError("SKIN_MODEL_PROVIDER must be auto, local or mlflow")
        if settings.skin_model_runtime not in {"torch", "onnx"}:
            raise ValueError("SKIN_MODEL_RUNTIME must be torch or onnx")
        if settings.rag_embedding_provider not in {"local", "litellm"}:
            raise ValueError("RAG_EMBEDDING_PROVIDER must be local or litellm")
        if settings.rag_embedding_dimensions < 1:
            raise ValueError("RAG_EMBEDDING_DIMENSIONS must be positive")
        if settings.rag_embedding_provider == "litellm":
            if not settings.rag_embedding_api_key or not settings.rag_embedding_base_url:
                raise ValueError("LiteLLM embeddings require a gateway URL and Virtual Key")
            if not env_first("QDRANT_COLLECTION"):
                raise ValueError("Set a separate QDRANT_COLLECTION for gateway embeddings; re-indexing is required")
        if settings.rag_outbound_llm_policy not in {"blocked", "synthetic", "approved"}:
            raise ValueError("RAG_OUTBOUND_LLM_POLICY must be blocked, synthetic, or approved")
        if settings.rag_knowledge_classification not in {"restricted", "synthetic", "approved"}:
            raise ValueError("RAG_KNOWLEDGE_CLASSIFICATION must be restricted, synthetic, or approved")
        if settings.rag_synthetic_demo_mode and (
            settings.environment.lower() in {"staging", "prod", "production"}
            or settings.rag_knowledge_classification != "synthetic"
            or settings.rag_outbound_llm_policy != "synthetic"
        ):
            raise ValueError("Synthetic demo mode requires a non-production synthetic-only runtime")
        if settings.ai08_synthetic_demo_enabled and settings.environment.lower() in {
            "staging",
            "prod",
            "production",
        }:
            raise ValueError("AI08 synthetic demo mode is forbidden outside local/test environments")
        if settings.hitl_enabled and not settings.database_url.startswith(
            ("postgresql://", "postgres://", "postgresql+psycopg2://")
        ):
            raise ValueError("HITL_ENABLED requires PostgreSQL")
        if settings.skin_artifact_retention_days < 1:
            raise ValueError("SKIN_ARTIFACT_RETENTION_DAYS must be positive")
        if settings.s3_server_side_encryption not in {None, "AES256", "aws:kms"}:
            raise ValueError("S3_SERVER_SIDE_ENCRYPTION must be AES256 or aws:kms")
        if settings.s3_server_side_encryption == "aws:kms" and not settings.s3_kms_key_id:
            raise ValueError("S3_KMS_KEY_ID is required when aws:kms encryption is selected")
        if (
            settings.hitl_enabled
            and settings.environment.lower() in {"staging", "prod", "production"}
            and not settings.hitl_checkpoint_encryption_key
        ):
            raise ValueError("HITL_CHECKPOINT_ENCRYPTION_KEY is required outside local environments")
        if not 60 <= settings.hitl_token_ttl_seconds <= 86400:
            raise ValueError("HITL_TOKEN_TTL_SECONDS must be between 60 and 86400")
        if not 1 <= settings.hitl_retention_days <= 365:
            raise ValueError("HITL_RETENTION_DAYS must be between 1 and 365")
        return settings


class RuntimeSettings(BaseModel):
    """Typed runtime settings loaded from environment variables."""

    app_env: str = Field(default="dev")
    log_level: str = Field(default="INFO")
    artifacts_root: Path = Field(default=Path("artifacts"))
    mlflow_tracking_uri: str | None = Field(default=None)

    artifact_backend: str = Field(default="local")
    metadata_backend: str = Field(default="local")

    minio_enabled: bool = Field(default=False)
    minio_endpoint: str | None = Field(default=None)
    minio_bucket: str | None = Field(default=None)

    postgres_enabled: bool = Field(default=False)
    postgres_url: str | None = Field(default=None)

    def validate_or_raise(self) -> None:
        """Fail fast for backend-specific required runtime settings."""

        artifact_backend = (self.artifact_backend or "local").lower()
        metadata_backend = (self.metadata_backend or "local").lower()

        if artifact_backend in {"minio", "s3"} or self.minio_enabled:
            missing = []
            if not self.minio_endpoint:
                missing.append("S3_ENDPOINT_URL/MINIO_ENDPOINT")
            if not self.minio_bucket:
                missing.append("S3_BUCKET/MINIO_BUCKET")
            if missing:
                raise ConfigError(f"Missing MinIO/S3 runtime settings: {', '.join(missing)}")

        if (metadata_backend in {"postgres", "sql"} or self.postgres_enabled) and not self.postgres_url:
            raise ConfigError("Missing Postgres runtime setting: APP_DATABASE_URL/DATABASE_URL/POSTGRES_URL")

    @classmethod
    def from_env(cls) -> RuntimeSettings:
        return cls(
            app_env=env_first("APP_ENV", default="dev") or "dev",
            log_level=env_first("APP_LOG_LEVEL", "LOG_LEVEL", default="INFO") or "INFO",
            artifacts_root=Path(
                env_first("ARTIFACTS_LOCAL_ROOT", "APP_ARTIFACTS_ROOT", default="artifacts") or "artifacts"
            ),
            mlflow_tracking_uri=env_first("MLFLOW_TRACKING_URI"),
            artifact_backend=env_first("APP_ARTIFACT_BACKEND", default="local") or "local",
            metadata_backend=env_first("APP_METADATA_BACKEND", default="local") or "local",
            minio_enabled=bool_env_first("S3_ENABLED", default=False),
            minio_endpoint=env_first("S3_ENDPOINT_URL", "MINIO_ENDPOINT"),
            minio_bucket=env_first("S3_BUCKET", "MINIO_BUCKET"),
            postgres_enabled=bool_env_first("POSTGRES_ENABLED", default=False),
            postgres_url=env_first("APP_DATABASE_URL", "DATABASE_URL", "POSTGRES_URL"),
        )
