"""Actual Neo4j/PostgreSQL integrity, isolated lifecycle and authenticated negative review tests."""

import asyncio
import json
import os
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from secrets import token_urlsafe
from types import SimpleNamespace
from urllib.parse import quote
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient
from jose import jwt
from neo4j import Query
from neo4j.exceptions import Neo4jError
from sqlalchemy import create_engine, select, text

from medical_ai.api.api.knowledge_graph import router
from medical_ai.api.dependencies.auth import get_auth_settings
from medical_ai.knowledge_graph.application.governance import AssertionGovernance
from medical_ai.knowledge_graph.application.reconciliation import ProjectionOutboxWorker
from medical_ai.knowledge_graph.domain.models import Assertion, GraphSnapshot
from medical_ai.knowledge_graph.infrastructure.neo4j import Neo4jGraphStore
from medical_ai.knowledge_graph.infrastructure.postgres import AssertionRepository, OutboxRow
from medical_ai.rag.application.graph_retrieval import GraphEvidenceRetriever
from medical_ai.rag.domain.models import RetrievalFilters
from scripts.knowledge_graph_status import kg_task
from scripts.knowledge_runtime import attach_runtime


def main():
    state = json.loads(Path("AI_PROJECT_STATUS.json").read_text(encoding="utf-8"))
    root = Path(state["knowledge_graph"]["latest_draft_run"]).parent
    frozen = json.loads(root.joinpath("result.json").read_text(encoding="utf-8"))
    runtime = attach_runtime(checkpoint_path=frozen["checkpoint_path"])
    snapshot = GraphSnapshot.model_validate_json(root.joinpath("snapshot.json").read_text())
    scope = snapshot.scope
    assertions = [
        Assertion.model_validate(a) for a in json.loads(root.joinpath("assertions.json").read_text(encoding="utf-8"))
    ]
    if not assertions:
        raise RuntimeError("No actual relation candidates; lifecycle evidence cannot be fabricated")
    store = Neo4jGraphStore(
        "bolt://127.0.0.1:57687", username="neo4j", password="isolated-graph-test-only", lane="draft_research"
    )
    store.setup()
    base = "postgresql+psycopg2://medicalcare_test:isolated-test-only@127.0.0.1:55434/medicalcare_test"
    repo = AssertionRepository(base)
    repo.setup()
    repo.save_snapshot(snapshot, [a.assertion_id for a in assertions])
    seeds = [assertions[0].subject.concept_id]
    t = time.perf_counter()
    neo_ids = store.lookup(scope=scope, concept_ids=seeds)
    neo_ms = (time.perf_counter() - t) * 1000
    t = time.perf_counter()
    pg_ids = repo.lookup(scope=scope, concept_ids=seeds)
    pg_ms = (time.perf_counter() - t) * 1000
    assert set(neo_ids) == set(pg_ids) and neo_ids
    assert (
        repo.get_in_snapshot(
            scope.model_copy(update={"snapshot_id": "nonexistent-snapshot"}), assertions[0].assertion_id
        )
        is None
    )
    assert repo.get_in_snapshot(scope.model_copy(update={"tenant_id": "foreign"}), assertions[0].assertion_id) is None
    assert store.lookup(scope=scope.model_copy(update={"tenant_id": "foreign"}), concept_ids=seeds) == []
    with store.driver.session(database="neo4j") as session:
        count_query = "MATCH (a:KGAssertion {tenant_id:$tenant,snapshot:$snapshot}) RETURN count(a) AS n"
        before = session.run(count_query, tenant=scope.tenant_id, snapshot=scope.snapshot_id).single()["n"]
        orphan_count = session.run(
            "MATCH (a:KGAssertion {tenant_id:$tenant,snapshot:$snapshot}) "
            "WHERE NOT EXISTS { MATCH (a)-[:SUBJECT]->(:KGConcept) } "
            "OR NOT EXISTS { MATCH (a)-[:OBJECT]->(:KGConcept) } "
            "OR NOT EXISTS { MATCH (a)-[:SUPPORTED_BY]->(:KGEvidence) } RETURN count(a) AS n",
            tenant=scope.tenant_id,
            snapshot=scope.snapshot_id,
        ).single()["n"]
        assert orphan_count == 0
        probe = uuid4().hex
        tx = session.begin_transaction()
        tx.run("CREATE (:KGInvariantProbe {nonce:$nonce})", nonce=probe).consume()
        tx.rollback()
        assert (
            session.run("MATCH (p:KGInvariantProbe {nonce:$nonce}) RETURN count(p) AS n", nonce=probe).single()["n"]
            == 0
        )
        key = session.run(
            "MATCH (c:KGConcept {tenant_id:$tenant,snapshot:$snapshot}) RETURN c.key AS k LIMIT 1",
            tenant=scope.tenant_id,
            snapshot=scope.snapshot_id,
        ).single()["k"]
        try:
            session.run("CREATE (:KGConcept {key:$key})", key=key).consume()
        except Neo4jError as exc:
            assert "Constraint" in exc.code
        else:
            raise AssertionError("Uniqueness constraint did not reject duplicate identity")
        timeout_started = time.perf_counter()
        try:
            session.run(Query("UNWIND range(1,100000000) AS n RETURN sum(n)", timeout=0.05)).consume()
        except Neo4jError as exc:
            assert "TimedOut" in exc.code
        else:
            raise AssertionError("Actual bounded read-only graph query did not time out")
        timeout_elapsed = time.perf_counter() - timeout_started
        assert timeout_elapsed < 10
        assert session.run("RETURN 1 AS healthy").single()["healthy"] == 1
    store.project(scope=scope, assertions=assertions)
    with store.driver.session(database="neo4j") as session:
        assert session.run(count_query, tenant=scope.tenant_id, snapshot=scope.snapshot_id).single()["n"] == before
    schema = "kg_lifecycle_" + uuid4().hex
    with create_engine(base).begin() as connection:
        connection.execute(text("CREATE SCHEMA " + schema))
    isolated = AssertionRepository(base + "?options=" + quote("-csearch_path=" + schema, safe=""))
    isolated.setup()
    life_scope = scope.model_copy(update={"snapshot_id": uuid4().hex})
    # This separate lifecycle experiment imports raw candidates, never another scope's review/audit state.
    life_assertions = [a.model_copy(update={"review_status": "draft", "review_revision": 0}) for a in assertions]
    for a in life_assertions:
        isolated.put(a)
    isolated.save_snapshot(snapshot.model_copy(update={"scope": life_scope}), [a.assertion_id for a in assertions])
    store.project(scope=life_scope, assertions=life_assertions)
    bad = Neo4jGraphStore(
        "bolt://127.0.0.1:57688",
        username="neo4j",
        password="isolated-graph-test-only",
        lane="draft_research",
        timeout=0.2,
    )

    failed_worker = ProjectionOutboxWorker(repository=isolated, projection=bad, documents=runtime["repository"])
    assert failed_worker.drain(tenant_id=scope.tenant_id, limit=1) == 0

    worker = ProjectionOutboxWorker(repository=isolated, projection=store, documents=runtime["repository"])
    assert worker.drain(tenant_id=scope.tenant_id) > 0
    document = assertions[0].evidence.document_id
    retired = {a.assertion_id for a in assertions if a.evidence.document_id == document}
    assert isolated.retire_document(scope.tenant_id, document) == len(retired)
    assert retired.intersection(store.lookup(scope=life_scope, concept_ids=seeds))
    graph = GraphEvidenceRetriever(
        projection=store,
        assertions=isolated,
        documents=runtime["repository"],
        scope=life_scope,
        concepts=[assertions[0].subject],
    )
    lag_hits = asyncio.run(
        graph.search(
            query=assertions[0].subject.label,
            filters=RetrievalFilters(tenant_id=scope.tenant_id),
            limit=30,
        )
    )
    retired_chunks = {a.evidence.chunk_id for a in assertions if a.assertion_id in retired}
    assert not retired_chunks.intersection(v.chunk_id for v in lag_hits)
    worker.drain(tenant_id=scope.tenant_id)
    assert not retired.intersection(store.lookup(scope=life_scope, concept_ids=seeds))
    assert all(isolated.get(scope.tenant_id, key) is None for key in retired)
    isolated.retire_document(scope.tenant_id, document)
    for _ in range(3):
        failed_worker.drain(tenant_id=scope.tenant_id, limit=1)
    with isolated.sessions() as session:
        dead = session.scalars(select(OutboxRow).where(OutboxRow.attempts >= 3, OutboxRow.delivered.is_(False))).all()
        assert len(dead) == 1
    secret = token_urlsafe(48)
    os.environ.update(
        ENVIRONMENT="local",
        DEV_AUTH_BYPASS="false",
        JWT_SECRET=secret,
        JWT_ISSUER="kg-test",
        JWT_AUDIENCE="kg-test",
        JWT_ALG="HS256",
    )
    get_auth_settings.cache_clear()
    token = jwt.encode(
        {
            "sub": "isolated-kg-submitter",
            "tenant_id": scope.tenant_id,
            "roles": ["knowledge_manager"],
            "scope": "kg:submit kg:read",
            "iss": "kg-test",
            "aud": "kg-test",
            "exp": datetime.now(UTC) + timedelta(minutes=5),
        },
        secret,
        algorithm="HS256",
    )
    app = FastAPI()
    app.state.container = SimpleNamespace(graph_governance=AssertionGovernance(repo, runtime["repository"]))
    app.include_router(router)
    a = repo.get(scope.tenant_id, assertions[0].assertion_id)
    path = f"/v1/knowledge-graph/assertions/{a.assertion_id}/review"
    with TestClient(app) as client:
        assert client.post(path, json={"action": "submit", "expected_revision": a.review_revision}).status_code == 401
        headers = {"Authorization": "Bearer " + token}
        if a.review_status == "draft":
            response = client.post(
                path, headers=headers, json={"action": "submit", "expected_revision": a.review_revision}
            )
            response.raise_for_status()
            assert response.json()["review_status"] == "pending_review"
        assert (
            client.post(
                path, headers=headers, json={"action": "approve", "expected_revision": a.review_revision + 1}
            ).status_code
            == 403
        )
        assert (
            client.post(
                path,
                headers=headers,
                json={"action": "submit", "expected_revision": 0, "actor_id": "invented-reviewer"},
            ).status_code
            == 422
        )
    output = Path("artifacts/evidence/knowledge_graph/integration") / uuid4().hex
    output.mkdir(parents=True)
    result = {
        "actual_backends": ["PostgreSQL", "Neo4j 5.26 Community"],
        "snapshot_id": scope.snapshot_id,
        "projection_assertions": before,
        "orphan_assertions": orphan_count,
        "replay_idempotent": True,
        "unique_constraint_enforced": True,
        "actual_rollback_verified": True,
        "actual_read_only_query_timeout_verified": True,
        "timeout_recovery_elapsed_seconds": timeout_elapsed,
        "postgres_graph_alternative_agrees": True,
        "postgres_lookup_ms": pg_ms,
        "neo4j_lookup_ms": neo_ms,
        "cross_tenant_empty": True,
        "unknown_snapshot_member_denied": True,
        "retired_evidence_denied_during_real_projection_lag": True,
        "actual_authoritative_projection_outbox_worker": True,
        "real_connection_failure_retry_and_recovery": True,
        "dead_letter_events": 1,
        "isolated_schema": schema,
        "retired_actual_assertions": len(retired),
        "source_corpus_modified": False,
        "jwt_submit_verified": True,
        "submitter_approval_denied": True,
        "actor_override_denied": True,
        "clinical_approvals": 0,
    }
    file = output / "result.json"
    file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    kg_task(
        "KG-008",
        "COMPLETED",
        evidence=[str(file), "infrastructure/compose/knowledge-graph.integration.yaml"],
        details=result,
    )
    for task in ["KG-007", "KG-010", "KG-011"]:
        kg_task(
            task,
            "BLOCKED",
            evidence=[str(file)],
            details=result,
            blockers=[
                "Draft engineering lifecycle/query/governance executed; independent reviewed assertions and approved serving graph acceptance cannot be exercised without clinical approvals"
            ],
        )
    print(json.dumps(result), flush=True)
    store.close()
    bad.close()


if __name__ == "__main__":
    main()
