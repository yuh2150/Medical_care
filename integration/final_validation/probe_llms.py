"""Probe each configured LLM boundary independently without exposing responses/keys."""

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[2]


def run():
    sys.path.insert(0, str(ROOT / "src"))
    from medical_ai.rag.infrastructure.embeddings.openai import OpenAiCompatibleEmbedding
    from medical_ai.rag.infrastructure.llm.openai import OpenAiCompatibleLlm

    env = dotenv_values(ROOT / ".cache/litellm-gateway/runtime.env")
    results = {}
    for name, operation in {
        "cloud_llm": lambda: OpenAiCompatibleLlm(
            model=env["RAG_LLM_MODEL"], api_key=env["RAG_LLM_API_KEY"], base_url=env["RAG_LLM_BASE_URL"]
        ).complete(prompt="Synthetic connectivity probe. Reply only OK."),
        "local_llm": lambda: OpenAiCompatibleLlm(
            model="qwen4-local", api_key=env["RAG_LLM_API_KEY"], base_url=env["RAG_LLM_BASE_URL"]
        ).complete(prompt="Synthetic connectivity probe. Reply only OK."),
        "embedding": lambda: OpenAiCompatibleEmbedding(
            model=env["RAG_EMBEDDING_MODEL"],
            api_key=env["RAG_EMBEDDING_API_KEY"],
            base_url=env["RAG_EMBEDDING_BASE_URL"],
            dimensions=1024,
        ).embed_query("The fictional help desk opens at 09:00."),
    }.items():
        started = perf_counter()
        try:
            result = operation()
            valid = bool(result) and (len(result) == 1024 if name == "embedding" else isinstance(result, str))
            results[name] = {
                "status": "PASS" if valid else "FAIL",
                "latency_seconds": round(perf_counter() - started, 3),
            }
        except (RuntimeError, ValueError, OSError) as exc:
            results[name] = {
                "status": "FAIL",
                "error_type": type(exc).__name__,
                "latency_seconds": round(perf_counter() - started, 3),
                "fallback_attempted": False,
            }
    output = ROOT / ".cache/final-integration/llm-probes.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"tested_at": datetime.now(UTC).isoformat(), "synthetic_only": True, "results": results}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(results))
    return all(row["status"] == "PASS" for row in results.values())


if __name__ == "__main__":
    raise SystemExit(0 if run() else 1)
