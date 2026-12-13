"""Opt-in real inference smoke: only fixed synthetic inputs; never a clinical approval."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def main():
    from dotenv import load_dotenv
    from openai import OpenAI

    from medical_ai.bootstrap.embeddings import build_embeddings
    from medical_ai.core.settings import ApplicationSettings
    from medical_ai.rag.infrastructure.llm.openai import OpenAiCompatibleLlm
    from medical_ai.rag.infrastructure.openai_config import openai_base_url

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=ROOT / ".cache/litellm-gateway/runtime.env")
    parser.add_argument("--output", type=Path, default=ROOT / ".cache/litellm-gateway/results.json")
    parser.add_argument("--rag-e2e", action="store_true", help="Also run canonical RAG using isolated synthetic fixtures")
    args = parser.parse_args()
    if not args.env_file.is_file():
        raise SystemExit("Local gateway env file is missing; see integration/litellm/README.md")
    load_dotenv(args.env_file, override=True)
    for flag in ("MEDICALCARE_TRAINING_ENABLED", "CARE_CLINICAL_ENABLED", "ASSISTANT_CLINICAL_ENABLED",
                 "MODEL_RELEASE_OPERATIONS_ENABLED", "AI08_SYNTHETIC_DEMO_ENABLED"):
        if os.getenv(flag, "false").lower() != "false":
            raise SystemExit("Inference smoke requires training and clinical/release flags disabled")
    settings = ApplicationSettings.from_env()
    if settings.rag_embedding_provider != "litellm" or settings.rag_outbound_llm_policy != "blocked":
        raise SystemExit("Smoke requires gateway embeddings and restricted RAG generation blocked")
    client = OpenAI(api_key=settings.rag_llm_api_key, base_url=openai_base_url(settings.rag_llm_base_url or ""),
                    timeout=60, max_retries=0)
    aliases = {m.id for m in client.models.list().data}
    if not {settings.rag_embedding_model, settings.rag_llm_model}.issubset(aliases):
        raise SystemExit("Configured model alias is not available to this Virtual Key")
    embedding = build_embeddings(settings)
    vectors = embedding.embed_documents(["The fictional demo help desk opens at 09:00.",
                                         "The fictional demo library closes at 18:00."])
    query = embedding.embed_query("When does the fictional demo help desk open?")
    assert len(vectors) == 2 and all(len(v) == 1024 for v in [*vectors, query])
    assert all(abs(math.sqrt(sum(x*x for x in v)) - 1) < 1e-6 for v in [*vectors, query])
    llm = OpenAiCompatibleLlm(model=settings.rag_llm_model, api_key=settings.rag_llm_api_key or "",
                              base_url=settings.rag_llm_base_url)
    reply = llm.complete(prompt="Synthetic connectivity check. Reply with only the word OK.")
    assert isinstance(reply, str) and reply.strip()
    result = {"gateway": openai_base_url(settings.rag_llm_base_url or ""),
              "embedding_model": settings.rag_embedding_model, "llm_model": settings.rag_llm_model,
              "documents_embedded": len(vectors), "query_embedded": True, "dimensions": len(query),
              "normalized_vectors": True, "llm_reply_received": True,
              "rag_generation_policy": settings.rag_outbound_llm_policy,
              "training_executed": False, "clinical_enabled": False, "production_deployed": False}
    if args.rag_e2e:
        from medical_ai.rag.application.provider_policy import OutboundLlmPolicy
        from medical_ai.rag.evaluation.local_runtime import build_service

        # Independent SQLite/Qdrant in-memory fixtures, never the real restricted corpus.
        service = build_service()
        service._embeddings = embedding
        service._llm = llm
        service._outbound_llm_policy = OutboundLlmPolicy(
            "synthetic", provider="litellm", allowed_providers=frozenset({"litellm"}),
            allowed_tenants=frozenset({"clinic-a"}),
        )
        service.ingest(tenant_id="clinic-a", source_name="fictional-help-desk.txt",
                       content=b"The fictional MedicalCare demo help desk opens at 09:00 every day.")
        answer = service.answer(tenant_id="clinic-a", question="When does the fictional MedicalCare demo help desk open?")
        assert not answer.insufficient_evidence and answer.citations and "09:00" in answer.answer
        service._outbound_llm_policy = OutboundLlmPolicy("blocked")
        denied = service.answer(tenant_id="clinic-a", question="When does the fictional MedicalCare demo help desk open?")
        assert denied.insufficient_evidence
        result["canonical_rag"] = {"synthetic_only": True, "stores": "SQLite/Qdrant in memory",
                                   "answer_with_citation": True, "blocked_policy_refuses": True,
                                   "clinical_approval": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("LiteLLM document/query embedding and LLM smoke passed; restricted RAG remains blocked.")


if __name__ == "__main__":
    from openai import OpenAIError

    try:
        main()
    except (OpenAIError, RuntimeError, ValueError, AssertionError, OSError):
        # Avoid printing provider response bodies, prompts or credentials to shared logs.
        raise SystemExit("Gateway inference smoke failed. Check local services/configuration; no secret was logged.") from None
