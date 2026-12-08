"""Operator AI-only ingestion/index/graph workflow with actual cross-store receipts, no approval action."""

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import requests

from medical_ai.core.settings import ApplicationSettings
from medical_ai.knowledge_graph.domain.models import Assertion, GraphSnapshot
from medical_ai.knowledge_graph.domain.validation import validate_evidence
from medical_ai.knowledge_graph.infrastructure.neo4j import Neo4jGraphStore
from medical_ai.platform.storage.s3_object_store import S3ObjectStore
from medical_ai.rag.infrastructure.repositories.postgres import PostgresDocumentRepository
from scripts.knowledge_graph_status import update_graph_checkpoint
from scripts.project_status import record_task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume-indexed", action="store_true")
    parser.add_argument("--terminology", default="artifacts/ontology/mesh2026/draft-registry.json")
    args = parser.parse_args()
    if not args.resume_indexed:
        subprocess.run([sys.executable, "-m", "scripts.run_knowledge_experiment", "--ingest-only"], check=True)
        subprocess.run(
            [sys.executable, "-m", "scripts.build_medical_graph", "--terminology", args.terminology], check=True
        )
    state = json.loads(Path("AI_PROJECT_STATUS.json").read_text(encoding="utf-8"))
    root = Path(state["knowledge_graph"]["latest_draft_run"]).parent
    graph_result = json.loads((root / "result.json").read_text(encoding="utf-8"))
    snapshot = GraphSnapshot.model_validate_json((root / "snapshot.json").read_text(encoding="utf-8"))
    checkpoint_path = Path(state["tasks"]["kb_semantic_ingestion"]["evidence"][0])
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    manifest = Path("artifacts/knowledge/v2/manifest.json").read_bytes()
    assert sha256(manifest).hexdigest() == checkpoint["corpus_manifest_sha256"] == snapshot.corpus_manifest_sha256
    assert checkpoint["tenant"] == snapshot.scope.tenant_id and snapshot.scope.lane == "draft_research"
    term_payload = json.loads(Path(graph_result["draft_terminology_registry"]).read_text(encoding="utf-8"))
    assert snapshot.ontology_content_sha256[term_payload["namespace"]] == term_payload["sha256"]
    documents = PostgresDocumentRepository(
        "postgresql+psycopg2://medicalcare_test:isolated-test-only@127.0.0.1:55434/medicalcare_test"
    )
    os.environ.update(
        S3_ENDPOINT_URL="http://127.0.0.1:58000",
        S3_ACCESS_KEY="isolated-test",
        S3_SECRET_KEY="isolated-test-only-password",
        S3_BUCKET="knowledge-" + checkpoint["run_id"],
    )
    objects = S3ObjectStore(ApplicationSettings.from_env())
    rows, chunks, statuses = [], {}, Counter()
    for row in checkpoint["documents"]:
        document = documents.get_document(document_id=row["document_id"])
        assert document and document.tenant_id == checkpoint["tenant"]
        assert not document.governance.is_retrievable() and objects.exists(document.raw_uri)
        statuses[document.governance.approval_status] += 1
        for chunk in documents.list_document_chunks(tenant_id=checkpoint["tenant"], document_id=document.document_id):
            chunks[chunk.chunk_id] = chunk
        rows.append(document)
    response = requests.post(
        f"http://127.0.0.1:56333/collections/knowledge_{checkpoint['run_id']}/points/count",
        json={"exact": True, "filter": {"must": [{"key": "tenant_id", "match": {"value": checkpoint["tenant"]}}]}},
        timeout=10,
    )
    response.raise_for_status()
    vector_count = response.json()["result"]["count"]
    response = requests.post(
        f"http://127.0.0.1:58001/knowledge-{checkpoint['run_id']}/_count",
        json={"query": {"term": {"tenant_id": checkpoint["tenant"]}}},
        timeout=10,
    )
    response.raise_for_status()
    sparse_count = response.json()["count"]
    assert vector_count == sparse_count == len(chunks) == graph_result["counts"]["chunks"]
    assertions = [
        Assertion.model_validate(row) for row in json.loads((root / "assertions.json").read_text(encoding="utf-8"))
    ]
    docs = {document.document_id: document for document in rows}
    for assertion in assertions:
        assert assertion.review_status != "approved"
        assert validate_evidence(assertion, chunks[assertion.evidence.chunk_id], docs[assertion.evidence.document_id])
    store = Neo4jGraphStore(
        "bolt://127.0.0.1:57687", username="neo4j", password="isolated-graph-test-only", lane="draft_research"
    )
    with store.driver.session(database="neo4j") as session:
        projected = session.run(
            "MATCH (a:KGAssertion {tenant_id:$tenant,snapshot:$snapshot,lane:'draft_research',retired:false}) RETURN count(a) AS n",
            tenant=checkpoint["tenant"],
            snapshot=snapshot.scope.snapshot_id,
        ).single()["n"]
    assert projected == len(assertions) == graph_result["counts"]["assertions"]
    output = Path("artifacts/evidence/knowledge_graph/synchronization") / uuid4().hex
    output.mkdir(parents=True)
    result = {
        "scope": snapshot.scope.model_dump(mode="json"),
        "checkpoint": str(checkpoint_path),
        "manifest_sha256": sha256(manifest).hexdigest(),
        "source_documents_in_postgres_and_minio": len(rows),
        "postgres_chunks": len(chunks),
        "qdrant_exact_points": vector_count,
        "opensearch_documents": sparse_count,
        "neo4j_projected_assertions": projected,
        "exact_current_assertion_evidence_verified": len(assertions),
        "source_governance_states": dict(statuses),
        "clinical_approvals": 0,
        "resumed_existing_index_and_graph": args.resume_indexed,
        "generation_executed": False,
        "graph_default_enabled": False,
    }
    path = output / "result.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    record_task(
        "kg_corpus_graph_synchronization",
        "COMPLETED",
        acceptance=[
            "Current corpus manifest, source documents/objects, dense/sparse chunk counts and graph assertions agree",
            "Every actual assertion retains exact current evidence",
            "No clinical approval or default graph enablement",
        ],
        evidence=[str(path)],
        details=result,
    )
    update_graph_checkpoint(latest_synchronization=str(path))
    print(json.dumps(result), flush=True)
    store.close()


if __name__ == "__main__":
    main()
