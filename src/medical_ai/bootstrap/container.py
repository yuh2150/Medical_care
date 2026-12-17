from __future__ import annotations

import base64
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

from medical_ai.agents.application.run_agent import RunAgent, audit_payload
from medical_ai.agents.domain.models import AgentAuditEvent
from medical_ai.agents.hitl.models import EvidenceRevision, ReviewRecord
from medical_ai.agents.hitl.service import HumanReviewService
from medical_ai.agents.policies.clinical_policy import ClinicalPolicy
from medical_ai.agents.tools.claim_verification_tool import ClaimVerificationTool
from medical_ai.agents.tools.document_analysis_tool import DocumentAnalysisTool
from medical_ai.agents.tools.document_tool import DocumentMetadataTool
from medical_ai.agents.tools.evidence_validation_tool import EvidenceValidationTool
from medical_ai.agents.tools.knowledge_graph_tool import KnowledgeGraphTool
from medical_ai.agents.tools.ml_inference_tool import MlInferenceTool
from medical_ai.agents.tools.proposal_patient_tools import PatientContextTool
from medical_ai.agents.tools.proposal_tools import BookingTool
from medical_ai.agents.tools.rag_tool import RagTool
from medical_ai.agents.tools.registry import ToolRegistry
from medical_ai.application.ports import ModelPredictorPort, ModelRegistryPort, ObjectStorePort, UnitOfWork
from medical_ai.bookings.domain import InMemoryProposalStore
from medical_ai.bootstrap.embeddings import build_embeddings
from medical_ai.claims.application.verification import ClaimVerificationService
from medical_ai.claims.infrastructure.canonical_rag import CanonicalClaimEvidenceRetriever
from medical_ai.core.settings import ApplicationSettings
from medical_ai.documents.application.service import MedicalDocumentAnalysisService
from medical_ai.documents.infrastructure.object_store import ObjectDocumentAnalysisStore
from medical_ai.knowledge_graph.application.governance import AssertionGovernance
from medical_ai.knowledge_graph.infrastructure.postgres import AssertionRepository
from medical_ai.knowledge_graph.infrastructure.runtime import build_serving_graph
from medical_ai.ml.application.predict_image import PredictImage
from medical_ai.ml.application.skin_analysis import TrustworthySkinAnalysis
from medical_ai.ml.infrastructure.local_skin import LocalSkinPredictor
from medical_ai.ml.infrastructure.mlflow_registry import MlflowModelResolver
from medical_ai.ml.infrastructure.pytorch_predictor import MlflowPyfuncPredictor
from medical_ai.ml.infrastructure.skin_artifacts import SkinArtifactStore
from medical_ai.patients.demo import build_demo_booking_directory, build_demo_patient_adapter
from medical_ai.platform.audit import log_audit_event
from medical_ai.platform.observability.metrics import ObservabilityMetrics
from medical_ai.platform.observability.rag_retrieval import PrometheusRagRetrievalObserver
from medical_ai.platform.persistence.human_reviews import HumanReviewRepository
from medical_ai.platform.persistence.langgraph_reviews import PostgresReviewCheckpointer
from medical_ai.platform.persistence.sqlalchemy_jobs import SqlAlchemyUnitOfWork, init_db
from medical_ai.platform.registry.mlflow_serving_registry import MlflowModelRegistry
from medical_ai.platform.storage.s3_object_store import S3ObjectStore
from medical_ai.rag.application.adaptive_graph import AdaptiveGraphRetriever
from medical_ai.rag.application.agentic_retrieval import AdaptiveEvidenceRetriever
from medical_ai.rag.application.graph_retrieval import GraphHybridRetriever
from medical_ai.rag.application.medical_query import MedicalQueryProcessor
from medical_ai.rag.application.provider_policy import OutboundLlmPolicy
from medical_ai.rag.application.rank_blending import BlendedCandidateReranker
from medical_ai.rag.application.retrieval import ContextBuilder, HybridRetriever, RelevanceGate
from medical_ai.rag.application.semantic_chunking import SemanticChunker
from medical_ai.rag.application.services import CanonicalRagService
from medical_ai.rag.infrastructure.llm.openai import OpenAiCompatibleLlm
from medical_ai.rag.infrastructure.parsers.docling_parser import DoclingDocumentParser
from medical_ai.rag.infrastructure.parsers.paddle_ocr import PaddleOcrFallback
from medical_ai.rag.infrastructure.repositories.postgres import PostgresDocumentRepository
from medical_ai.rag.infrastructure.retrieval.cross_encoder import SentenceTransformersCrossEncoder
from medical_ai.rag.infrastructure.retrieval.opensearch_index import OpenSearchBm25Retriever
from medical_ai.rag.infrastructure.retrieval.qdrant_index import QdrantDenseRetriever, QdrantVectorIndex
from medical_ai.rag.infrastructure.retrieval.reranker import DeterministicLexicalReranker
from medical_ai.rag.infrastructure.storage.s3_documents import S3RagDocumentStorage


@dataclass(frozen=True)
class ApplicationContainer:
    settings: ApplicationSettings
    model_predictor: ModelPredictorPort
    predict_image: PredictImage
    model_registry: ModelRegistryPort
    object_store: ObjectStorePort
    unit_of_work: Callable[[], UnitOfWork]
    rag_service: CanonicalRagService
    rag_repository: PostgresDocumentRepository
    agent_runner: RunAgent
    human_review_service: HumanReviewService | None = None
    claim_verification_service: ClaimVerificationService | None = None
    document_analysis_service: MedicalDocumentAnalysisService | None = None
    skin_analysis_service: TrustworthySkinAnalysis | None = None
    graph_governance: AssertionGovernance | None = None

    def initialize_database(self) -> None:
        init_db(self.settings)
        if self.human_review_service is not None:
            self.human_review_service.setup()
        if self.graph_governance is not None:
            self.graph_governance.repository.setup()

    def preload_model(self) -> None:
        """Resolve and cache the configured MLflow model during application startup."""
        self.model_predictor.load()

    def close(self) -> None:
        """Release bounded thread pools and reusable HTTP clients on shutdown."""
        if hasattr(self.agent_runner, "close"):
            self.agent_runner.close()
        for attr in ("embedding", "llm"):
            dep = getattr(self.rag_service, attr, None)
            if dep is not None and hasattr(dep, "close"):
                dep.close()

    def enqueue_inference_job(self, job_id: str, input_uri: str) -> None:
        # Delay the worker import to keep API boot independent of Celery runtime setup.
        from medical_ai.platform.persistence.job_delivery import JobDelivery
        from medical_ai.platform.persistence.sqlalchemy_jobs import get_engine
        from medical_ai.workers.worker import run_inference_job

        engine = get_engine(self.settings)
        try:
            JobDelivery(engine, lambda identity, uri: run_inference_job.delay(identity, uri)).dispatch(job_id)
        finally:
            engine.dispose()


def build_container(settings: ApplicationSettings | None = None) -> ApplicationContainer:
    settings = settings or ApplicationSettings.from_env()
    object_store = S3ObjectStore(settings)
    rag_repository = PostgresDocumentRepository(settings.database_url)
    graph_governance = AssertionGovernance(AssertionRepository(settings.database_url),rag_repository) if settings.kg_storage_enabled else None
    checkpoint = Path(settings.skin_model_checkpoint)
    metadata = Path(settings.skin_model_metadata)
    if (settings.skin_model_provider == "local" or settings.skin_model_runtime == "onnx"
            or (settings.skin_model_provider == "auto" and checkpoint.is_file() and metadata.is_file())):
        model_predictor = LocalSkinPredictor(
            checkpoint_path=str(checkpoint),
            metadata_path=str(metadata),
            model_name=settings.model_name,
            calibration_path=settings.skin_calibration_artifact,
            ood_threshold_path=settings.skin_ood_threshold_artifact,
            runtime=settings.skin_model_runtime,
            onnx_path=settings.skin_model_onnx,
        )
    else:
        model_predictor = MlflowPyfuncPredictor(
            resolver=MlflowModelResolver(tracking_uri=settings.mlflow_tracking_uri),
            model_uri=settings.model_uri,
            model_name=settings.model_name,
            model_alias=settings.model_alias,
        )
    embeddings = build_embeddings(settings)
    qdrant_index = QdrantVectorIndex(url=settings.qdrant_url, collection_name=settings.qdrant_collection)
    sparse = None
    retriever = None
    if settings.rag_retrieval_mode == "hybrid":
        if not settings.rag_bm25_enabled or not settings.rag_opensearch_url:
            raise RuntimeError("Hybrid RAG requires RAG_BM25_ENABLED=true and OPENSEARCH_URL")
        sparse = OpenSearchBm25Retriever(
            url=settings.rag_opensearch_url,
            index_name=settings.rag_opensearch_index,
            title_boost=settings.rag_bm25_title_boost,
        )
        retriever = HybridRetriever(
            dense=QdrantDenseRetriever(index=qdrant_index, embeddings=embeddings),
            sparse=sparse,
            mode="hybrid",
            dense_top_k=settings.rag_dense_top_k,
            bm25_top_k=settings.rag_bm25_top_k,
            fusion_top_k=settings.rag_fusion_top_k,
            rrf_k=settings.rag_rrf_k,
        )
    elif settings.rag_medical_query_enabled or settings.rag_agentic_enabled:
        retriever = HybridRetriever(
            dense=QdrantDenseRetriever(index=qdrant_index, embeddings=embeddings),
            mode="dense",
            dense_top_k=settings.rag_dense_top_k,
        )
    if settings.rag_agentic_enabled:
        retriever = AdaptiveEvidenceRetriever(retriever)
    candidate_reranker = (
        BlendedCandidateReranker(
            SentenceTransformersCrossEncoder(
                model_name=settings.rag_reranker_model, include_title=settings.rag_reranker_include_title
            ),
            weight=settings.rag_reranker_weight,
            candidate_limit=settings.rag_rerank_top_k,
        )
        if settings.rag_reranker_enabled
        else None
    )
    outbound_policy = OutboundLlmPolicy(
        settings.rag_outbound_llm_policy,
        provider=settings.rag_outbound_provider,
        allowed_providers=frozenset(filter(None, settings.rag_outbound_allowed_providers.split(","))),
        allowed_tenants=frozenset(filter(None, settings.rag_outbound_allowed_tenants.split(","))),
        allowed_purposes=frozenset(filter(None, settings.rag_outbound_allowed_purposes.split(","))),
    )
    rag_service = CanonicalRagService(
        parser=DoclingDocumentParser(),
        ocr=PaddleOcrFallback(),
        embeddings=embeddings,
        index=qdrant_index,
        repository=rag_repository,
        storage=S3RagDocumentStorage(object_store),
        reranker=DeterministicLexicalReranker(),
        llm=OpenAiCompatibleLlm(
            model=settings.rag_llm_model,
            api_key=settings.rag_llm_api_key or "",
            base_url=settings.rag_llm_base_url,
        ),
        chunk_size=settings.rag_chunk_size,
        chunk_overlap=settings.rag_chunk_overlap,
        retriever=retriever,
        candidate_reranker=candidate_reranker,
        context_builder=ContextBuilder(
            max_chunks=settings.rag_final_top_k,
            max_chunks_per_document=settings.rag_context_document_quota if settings.rag_medical_query_enabled else None,
            token_budget=settings.rag_context_token_budget,
        ),
        relevance_gate=RelevanceGate(
            enabled=os.getenv("RAG_RELEVANCE_GATE_ENABLED", "true").strip().lower() != "false",
            threshold=0.0,
            min_term_overlap=1,
        ),
        sparse_index=sparse,
        retrieval_observer=PrometheusRagRetrievalObserver(),
        outbound_llm_policy=outbound_policy,
        knowledge_classification=settings.rag_knowledge_classification,
        synthetic_demo_mode=settings.rag_synthetic_demo_mode,
        query_processor=MedicalQueryProcessor() if settings.rag_medical_query_enabled else None,
        semantic_chunker=SemanticChunker(embeddings) if settings.rag_semantic_chunking_enabled else None,
        reranker_use_original_query=settings.rag_reranker_original_query,
    )
    graph_retriever = None
    if settings.kg_enabled:
        if sparse is None:
            raise ValueError("Hybrid GraphRAG requires existing BM25/OpenSearch configuration")
        graph_retriever = build_serving_graph(settings, rag_repository)
        from medical_ai.knowledge_graph.application.path_validation import PathCitationValidator

        rag_service._graph_path_validator = PathCitationValidator(graph_retriever)
        graph_hybrid = GraphHybridRetriever(
            dense=QdrantDenseRetriever(index=qdrant_index, embeddings=embeddings), sparse=sparse, graph=graph_retriever
        )
        rag_service._retriever = (
            AdaptiveEvidenceRetriever(graph_hybrid) if settings.rag_agentic_enabled else graph_hybrid
        )
        if settings.kg_adaptive_enabled:
            rag_service._retriever = AdaptiveGraphRetriever(
                dense=QdrantDenseRetriever(index=qdrant_index, embeddings=embeddings),
                graph=graph_retriever,
                enabled=True,
            )
    predict_image = PredictImage(predictor=model_predictor, object_store=object_store)
    skin_analysis_service = (
        TrustworthySkinAnalysis(
            resolver=predict_image,
            predictor=model_predictor,
            artifacts=SkinArtifactStore(
                object_store,
                retention_days=settings.skin_artifact_retention_days,
            ),
            metrics=ObservabilityMetrics(namespace=settings.service_name.replace("-", "_")),
            service_name=settings.service_name,
            audit_sink=lambda payload: log_audit_event("vision_inference", payload),
        )
        if isinstance(model_predictor, LocalSkinPredictor)
        else None
    )
    claim_verification_service = ClaimVerificationService(retriever=CanonicalClaimEvidenceRetriever(rag_service))
    document_analysis_service = MedicalDocumentAnalysisService(
        parser=DoclingDocumentParser(),
        ocr=PaddleOcrFallback(),
        store=ObjectDocumentAnalysisStore(object_store),
        claim_verifier=claim_verification_service,
    )
    human_review_service = _build_human_review_service(
        settings,
        rag_repository,
        outbound_policy,
        document_analysis_service,
        skin_analysis_service,
    )
    agent_tools = [
        RagTool(rag_service),
        EvidenceValidationTool(rag_repository),
        MlInferenceTool(predict_image, skin_analysis_service=skin_analysis_service),
        DocumentMetadataTool(rag_repository),
        ClaimVerificationTool(claim_verification_service),
        DocumentAnalysisTool(document_analysis_service),
    ]
    if settings.ai08_synthetic_demo_enabled:
        # Graph research data is never registered as an Agent tool, including demo mode.
        patients = build_demo_patient_adapter()
        booking_directory = build_demo_booking_directory()
        proposal_store = InMemoryProposalStore()
        agent_tools.extend(
            [
                PatientContextTool(name, patients)
                for name in (
                    "get_patient_profile",
                    "get_patient_history",
                    "get_patient_social_context",
                    "get_patient_summary",
                )
            ]
        )
        agent_tools.extend(
            [
                BookingTool(name, booking_directory, proposal_store, patients)
                for name in (
                    "search_specialties",
                    "find_doctors",
                    "get_available_slots",
                    "create_booking_proposal",
                    "get_booking_proposal_status",
                )
            ]
        )
    if graph_retriever is not None:
        agent_tools.append(KnowledgeGraphTool(graph_retriever))
    agent_runner = RunAgent(
        registry=ToolRegistry(agent_tools),
        policy=ClinicalPolicy(),
        audit_sink=_audit_agent_event,
        agentic_rag_enabled=settings.rag_agentic_enabled,
        review_pause=(lambda request, state: _pause_agent_review(human_review_service, request, state))
        if human_review_service is not None
        else None,
    )
    return ApplicationContainer(
        settings=settings,
        graph_governance=graph_governance,
        model_predictor=model_predictor,
        predict_image=predict_image,
        model_registry=MlflowModelRegistry(),
        object_store=object_store,
        unit_of_work=lambda: SqlAlchemyUnitOfWork(settings),
        rag_service=rag_service,
        rag_repository=rag_repository,
        agent_runner=agent_runner,
        human_review_service=human_review_service,
        claim_verification_service=claim_verification_service,
        document_analysis_service=document_analysis_service,
        skin_analysis_service=skin_analysis_service,
    )


def _audit_agent_event(event: AgentAuditEvent) -> None:
    log_audit_event("agent_execution", audit_payload(event))


def _build_human_review_service(
    settings: ApplicationSettings,
    rag_repository,
    outbound_policy: OutboundLlmPolicy,
    document_analysis_service: MedicalDocumentAnalysisService | None = None,
    skin_analysis_service: TrustworthySkinAnalysis | None = None,
) -> HumanReviewService | None:
    if not settings.hitl_enabled:
        return None
    key = None
    if settings.hitl_checkpoint_encryption_key:
        try:
            key = base64.b64decode(settings.hitl_checkpoint_encryption_key, validate=True)
        except ValueError as exc:
            raise ValueError("HITL_CHECKPOINT_ENCRYPTION_KEY must be valid base64") from exc
        if len(key) not in {16, 24, 32}:
            raise ValueError("HITL_CHECKPOINT_ENCRYPTION_KEY must decode to 16, 24, or 32 bytes")

    def validate(record: ReviewRecord) -> tuple[bool, str]:
        if not record.evidence:
            return False, "no_verifiable_evidence"
        has_canonical_knowledge = False
        for evidence in record.evidence:
            document = rag_repository.get_document(document_id=evidence.document_id)
            if document is None:
                if evidence.document_version == "skin-v1":
                    if skin_analysis_service is None or not skin_analysis_service.artifact_revision_valid(
                        tenant_id=record.tenant_id,
                        artifact_id=evidence.document_id,
                        revision=evidence.approval_revision,
                    ):
                        return False, "skin_artifact_revision_changed"
                    continue
                analysis = (
                    document_analysis_service.get(
                        tenant_id=record.tenant_id,
                        document_id=evidence.document_id,
                    )
                    if document_analysis_service is not None
                    else None
                )
                if (
                    analysis is None
                    or evidence.document_version != f"analysis-v{analysis.artifact_revision}"
                    or evidence.approval_revision != analysis.artifact_revision
                ):
                    return False, "document_analysis_revision_changed"
                continue
            has_canonical_knowledge = True
            if document.tenant_id != record.tenant_id:
                return False, "knowledge_missing_or_cross_tenant"
            governance = document.governance
            if (
                governance.version != evidence.document_version
                or governance.approval_revision != evidence.approval_revision
                or not governance.is_retrievable()
            ):
                return False, "knowledge_revision_or_approval_changed"
        if has_canonical_knowledge:
            allowed, reason = outbound_policy.authorize_resume(tenant_id=record.tenant_id, purpose="medical_knowledge")
            if not allowed:
                return False, reason
        return True, "authorized"

    return HumanReviewService(
        repository=HumanReviewRepository(settings.database_url),
        checkpointer=PostgresReviewCheckpointer(settings.database_url, encryption_key=key),
        policy_validator=validate,
        token_ttl=timedelta(seconds=settings.hitl_token_ttl_seconds),
    )


def _pause_agent_review(service: HumanReviewService, request, state) -> tuple[str, str, str]:
    result = service.pause(
        tenant_id=request.tenant_id,
        subject_id=request.user_id or "service",
        request_id=request.request_id,
        request_fingerprint=f"{request.message}\n{request.image_uri or ''}\n{request.document_id or ''}",
        evidence=tuple(
            EvidenceRevision(
                document_id=item.document_id,
                document_version=item.document_version,
                approval_revision=item.approval_revision,
            )
            for item in state.evidence_refs
        ),
    )
    return result.review.review_id, result.resume_token, result.review.status.value
