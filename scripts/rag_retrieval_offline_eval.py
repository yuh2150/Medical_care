from __future__ import annotations

import argparse
import json
from pathlib import Path

from medical_ai.bootstrap.container import build_container
from medical_ai.rag.evaluation.metrics import RetrievalEvaluationCase, evaluate_retrieval


def _load_cases(path: Path) -> list[RetrievalEvaluationCase]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [
        RetrievalEvaluationCase(
            tenant_id=str(row.get("tenant_id", "default")),
            question=str(row["question"]),
            relevant_chunk_ids=set(map(str, row["relevant_chunk_ids"])),
        )
        for row in rows
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate canonical Qdrant RAG retrieval.")
    parser.add_argument("--cases", required=True, help="JSON fixtures with question and relevant_chunk_ids.")
    parser.add_argument("--output", default="artifacts/retrieval_eval.json")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    results = evaluate_retrieval(build_container().rag_service, _load_cases(Path(args.cases)), k=args.k)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
