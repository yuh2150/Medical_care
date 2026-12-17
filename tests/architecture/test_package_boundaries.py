from __future__ import annotations

import ast
import importlib
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = REPOSITORY_ROOT / "src"


def _imports_below(path: Path) -> set[str]:
    imports: set[str] = set()
    for source_file in path.rglob("*.py"):
        if "__pycache__" in source_file.parts:
            continue
        tree = ast.parse(source_file.read_text(encoding="utf-8"), filename=str(source_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module)
    return imports


def test_api_does_not_import_ml_trainers_or_evaluators():
    imports = _imports_below(SOURCE_ROOT / "medical_ai" / "api")
    assert not any("model_trainer" in item or "model_evaluator" in item for item in imports)
    assert not any(
        item == name or item.startswith(f"{name}.") for item in imports for name in ("sqlalchemy", "boto3", "mlflow")
    )
    assert not any(item.startswith("services.inference") for item in imports)


def test_worker_does_not_import_api_router():
    imports = _imports_below(SOURCE_ROOT / "medical_ai" / "workers")
    assert not any(item.startswith("medical_ai.api.api") for item in imports)
    assert not any(item.startswith("services.inference") for item in imports)


def test_ml_serving_application_does_not_import_training_internals():
    imports = _imports_below(SOURCE_ROOT / "medical_ai" / "ml" / "application")
    forbidden = ("model_trainer", "model_evaluator", "data_transformation", "airflow", "mlflow")
    assert not any(any(token in item for token in forbidden) for item in imports)


def test_domain_is_framework_and_infrastructure_free():
    imports = _imports_below(SOURCE_ROOT / "medical_ai" / "domain")
    forbidden = ("fastapi", "celery", "sqlalchemy", "mlflow")
    assert not any(item == name or item.startswith(f"{name}.") for item in imports for name in forbidden)


def test_bootstrap_is_the_only_wiring_layer_for_concrete_adapters():
    imports = _imports_below(SOURCE_ROOT / "medical_ai" / "bootstrap")
    assert any(item.startswith("medical_ai.platform") for item in imports)


def test_new_packages_and_legacy_entrypoints_import():
    assert callable(importlib.import_module("medical_ai.bootstrap.api").create_app)
    assert callable(importlib.import_module("medical_ai.api.main").create_app)
    importlib.import_module("medical_ai.ml.pipelines.stage_01_data_ingestion")
    importlib.import_module("medical_ai.ml.skin.pipeline")
    importlib.import_module("medical_ai.platform.registry.mlflow_registry")
    importlib.import_module("services.inference")
    assert callable(importlib.import_module("serving.fastapi_app.main").create_app)


def test_ports_have_explicit_platform_implementations():
    from medical_ai.application.ports import (
        JobRepositoryPort,
        ModelPredictorPort,
        ModelRegistryPort,
        ObjectStorePort,
        UnitOfWork,
    )
    from medical_ai.platform.model_predictor import InferenceServiceModelPredictor
    from medical_ai.platform.persistence.sqlalchemy_jobs import SqlAlchemyJobRepository, SqlAlchemyUnitOfWork
    from medical_ai.platform.registry.mlflow_serving_registry import MlflowModelRegistry
    from medical_ai.platform.storage.s3_object_store import S3ObjectStore

    assert issubclass(InferenceServiceModelPredictor, ModelPredictorPort)
    assert issubclass(MlflowModelRegistry, ModelRegistryPort)
    assert issubclass(S3ObjectStore, ObjectStorePort)
    assert issubclass(SqlAlchemyJobRepository, JobRepositoryPort)
    assert issubclass(SqlAlchemyUnitOfWork, UnitOfWork)


def test_ml_serving_ports_have_canonical_implementations():
    from medical_ai.ml.domain.ports import ModelPredictorPort, ModelResolverPort
    from medical_ai.ml.infrastructure.mlflow_registry import MlflowModelResolver
    from medical_ai.ml.infrastructure.pytorch_predictor import MlflowPyfuncPredictor

    assert issubclass(MlflowPyfuncPredictor, ModelPredictorPort)
    assert issubclass(MlflowModelResolver, ModelResolverPort)


def test_canonical_rag_has_no_legacy_vector_or_metadata_runtime_dependency():
    rag_root = SOURCE_ROOT / "medical_ai" / "rag"
    active_imports = set()
    for part in ("domain", "application", "infrastructure", "evaluation", "orchestration"):
        active_imports.update(_imports_below(rag_root / part))
    assert not any("chroma" in item.lower() for item in active_imports)
    assert not any("json_metadata_repository" in item for item in active_imports)
    assert not (SOURCE_ROOT / "rags").exists()


def test_canonical_rag_ports_and_provider_implementations_exist():
    from medical_ai.rag.application.ports import (
        DocumentParserPort,
        DocumentRepositoryPort,
        EmbeddingPort,
        LLMPort,
        OcrPort,
        RerankerPort,
        VectorIndexPort,
    )
    from medical_ai.rag.infrastructure.embeddings.bge_m3 import BgeM3Embedding
    from medical_ai.rag.infrastructure.llm.openai import OpenAiCompatibleLlm
    from medical_ai.rag.infrastructure.parsers.docling_parser import DoclingDocumentParser
    from medical_ai.rag.infrastructure.parsers.paddle_ocr import PaddleOcrFallback
    from medical_ai.rag.infrastructure.repositories.postgres import PostgresDocumentRepository
    from medical_ai.rag.infrastructure.retrieval.qdrant_index import QdrantVectorIndex
    from medical_ai.rag.infrastructure.retrieval.reranker import DeterministicLexicalReranker

    assert issubclass(DoclingDocumentParser, DocumentParserPort)
    assert issubclass(PaddleOcrFallback, OcrPort)
    assert issubclass(BgeM3Embedding, EmbeddingPort)
    assert issubclass(QdrantVectorIndex, VectorIndexPort)
    assert issubclass(DeterministicLexicalReranker, RerankerPort)
    assert issubclass(PostgresDocumentRepository, DocumentRepositoryPort)
    assert issubclass(OpenAiCompatibleLlm, LLMPort)


def test_agents_do_not_depend_on_care_api_or_retired_packages():
    imports = _imports_below(SOURCE_ROOT / "medical_ai" / "agents")
    forbidden = ("medical_ai.care_agent", "medical_ai.rag.legacy", "src.agents", "src.rags", "agents")
    assert not any(item == name or item.startswith(name + ".") for item in imports for name in forbidden)


def test_agent_policies_and_specialists_do_not_depend_on_concrete_core_transport():
    for folder in ("policies", "specialized", "services", "memory", "supervisor"):
        imports = _imports_below(SOURCE_ROOT / "medical_ai" / "agents" / folder)
        assert not any(item == "httpx" or item.startswith("medical_ai.care_agent") for item in imports)


def test_all_retained_agent_local_imports_resolve_to_source():
    for package in (SOURCE_ROOT / "medical_ai" / "agents", SOURCE_ROOT / "medical_ai" / "care_agent"):
        for module in _imports_below(package):
            if not module.startswith(("medical_ai.", "src.")):
                continue
            base = REPOSITORY_ROOT if module.startswith("src.") else SOURCE_ROOT
            path = base.joinpath(*module.split("."))
            assert path.is_dir() or path.with_suffix(".py").is_file(), f"Missing local module: {module}"


def test_ml_configuration_compatibility_import_uses_canonical_implementation():
    from medical_ai.ml.config.configuration import ConfigurationManager
    from src.config import ConfigurationManager as CompatibilityConfiguration

    assert CompatibilityConfiguration is ConfigurationManager
