"""Concurrent actual PG/Neo4j projection replay on an isolated clone of real draft evidence."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from uuid import uuid4

from sqlalchemy import create_engine, select, text

from medical_ai.knowledge_graph.application.reconciliation import ProjectionOutboxWorker
from medical_ai.knowledge_graph.domain.models import Assertion, GraphSnapshot
from medical_ai.knowledge_graph.infrastructure.neo4j import Neo4jGraphStore
from medical_ai.knowledge_graph.infrastructure.postgres import AssertionRepository, OutboxRow
from medical_ai.rag.infrastructure.repositories.postgres import PostgresDocumentRepository
from scripts.knowledge_graph_status import kg_task, update_graph_checkpoint
from scripts.project_status import record_task


def main():
    state = json.loads(Path("AI_PROJECT_STATUS.json").read_text(encoding="utf-8"))
    original = Path(state["knowledge_graph"]["latest_draft_run"]).parent
    snapshot = GraphSnapshot.model_validate_json((original / "snapshot.json").read_text(encoding="utf-8"))
    if snapshot.scope.lane != "draft_research":
        raise PermissionError("Concurrency experiment accepts draft only")
    schema = "kg_concurrency_" + uuid4().hex
    base = "postgresql+psycopg2://medicalcare_test:isolated-test-only@127.0.0.1:55434/medicalcare_test"
    with create_engine(base).begin() as conn:
        conn.execute(text("CREATE SCHEMA " + schema))
    repository = AssertionRepository(base + "?options=" + quote("-csearch_path=" + schema, safe=""))
    repository.setup()
    scope = snapshot.scope.model_copy(update={"snapshot_id": schema})
    assertions = [
        Assertion.model_validate(r).model_copy(update={"review_status": "draft", "review_revision": 0})
        for r in json.loads((original / "assertions.json").read_text(encoding="utf-8"))
    ]
    for assertion in assertions:
        repository.put(assertion)
    repository.save_snapshot(snapshot.model_copy(update={"scope": scope}), [a.assertion_id for a in assertions])
    documents = PostgresDocumentRepository(base)
    projection = Neo4jGraphStore(
        "bolt://127.0.0.1:57687", username="neo4j", password="isolated-graph-test-only", lane="draft_research"
    )
    worker = ProjectionOutboxWorker(repository=repository, projection=projection, documents=documents)
    rounds = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for _ in range(40):
            futures = [pool.submit(worker.drain, tenant_id=scope.tenant_id, limit=5) for _ in range(3)]
            delivered = [f.result(timeout=60) for f in futures]
            rounds.append(delivered)
            if sum(delivered) == 0:
                break
    with repository.sessions() as session:
        rows = session.scalars(select(OutboxRow)).all()
        counts = {
            "events": len(rows),
            "delivered": sum(r.delivered for r in rows),
            "attempts": sum(r.attempts for r in rows),
            "max_attempts": max(r.attempts for r in rows),
        }
    assert counts["events"] == counts["delivered"] == counts["attempts"] == len(assertions)
    assert counts["max_attempts"] == 1
    assert worker.drain(tenant_id="other-tenant", limit=5) == 0
    assert repository.list(scope.model_copy(update={"tenant_id": "other-tenant"})) == []
    with projection.driver.session(database="neo4j") as session:
        projected = session.run(
            "MATCH (a:KGAssertion {tenant_id:$tenant,snapshot:$snapshot,retired:false}) RETURN count(a) AS n",
            tenant=scope.tenant_id,
            snapshot=scope.snapshot_id,
        ).single()["n"]
    assert projected == len(assertions)
    output = Path("artifacts/evidence/knowledge_graph/concurrency") / uuid4().hex
    output.mkdir(parents=True)
    report = {
        "source_snapshot": str(original),
        "scope": scope.model_dump(mode="json"),
        "workers": 3,
        "rounds": rounds,
        "outbox": counts,
        "neo4j_assertions": projected,
        "tenant_isolation": True,
        "source_corpus_modified": False,
        "clinical_approvals": 0,
        "scope_limit": "Bounded concurrent transaction-lock delivery and idempotent projection; not long-lived scheduling or approved clinical operating acceptance",
    }
    path = output / "result.json"
    path.write_text(json.dumps(report, indent=2))
    record_task(
        "kg_concurrent_projection",
        "COMPLETED",
        acceptance=[
            "Three concurrent workers process actual draft-clone events once",
            "Real PG/Neo4j counts agree and foreign tenant returns no events",
            "No clinical approvals/source changes",
        ],
        evidence=[str(path)],
        details=report,
    )
    kg_task(
        "KG-010",
        "BLOCKED",
        evidence=[str(path), *state["tasks"]["KG-010"]["evidence"]],
        details=report,
        blockers=[
            "Bounded concurrency verified; long-lived scheduling and genuine approved-source/revoke clinical operating acceptance remain unvalidated."
        ],
    )
    update_graph_checkpoint(graph_concurrency=str(path))
    projection.close()
    repository.engine.dispose()
    print(json.dumps({"result": str(path), "outbox": counts, "projected": projected}), flush=True)


if __name__ == "__main__":
    main()
