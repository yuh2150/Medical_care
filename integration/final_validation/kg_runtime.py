"""Real PostgreSQL/Neo4j draft-lane engineering checks; never approves medical content."""

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]


def main():
    sys.path.insert(0, str(ROOT / "src"))
    from medical_ai.knowledge_graph.domain.models import Assertion, GraphScope
    from medical_ai.knowledge_graph.infrastructure.neo4j import Neo4jGraphStore
    from medical_ai.knowledge_graph.infrastructure.postgres import AssertionRepository
    from tests.knowledge_graph.test_invariants import assertion

    marker = uuid4().hex
    payload = assertion().model_dump()
    tenant = "final-synthetic-" + marker
    payload["subject"]["tenant_id"] = tenant
    payload["object"]["tenant_id"] = tenant
    payload["evidence"]["tenant_id"] = tenant
    payload["evidence"]["document_id"] = "synthetic-" + marker
    payload["assertion_id"] = "assertion-" + marker
    fixture = Assertion.model_validate(payload)
    repository = AssertionRepository(
        "postgresql+psycopg2://medicalcare_test:isolated-test-only@127.0.0.1:55434/medicalcare_test"
    )
    repository.setup()
    graph = Neo4jGraphStore(
        "bolt://127.0.0.1:57687", username="neo4j", password="isolated-graph-test-only", lane="draft_research"
    )
    serving = Neo4jGraphStore("bolt://127.0.0.1:57687", username="neo4j", password="isolated-graph-test-only")
    checks = []
    try:
        graph.setup()
        assert repository.put(fixture)
        assert repository.get(tenant, fixture.assertion_id).evidence == fixture.evidence
        checks.append("PostgreSQL assertion and exact evidence persisted")
        scope = GraphScope(tenant_id=tenant, snapshot_id="synthetic-" + marker, lane="draft_research")
        graph.project(scope=scope, assertions=[fixture])
        assert graph.lookup(scope=scope, concept_ids=[fixture.subject.concept_id]) == [fixture.assertion_id]
        checks.append("Neo4j draft projection and bounded lookup verified")
        other = scope.model_copy(update={"tenant_id": "other-tenant"})
        assert not graph.lookup(scope=other, concept_ids=[fixture.subject.concept_id])
        checks.append("Cross-tenant graph lookup returns no assertions")
        try:
            serving.project(scope=scope.model_copy(update={"lane": "serving"}), assertions=[fixture])
            raise AssertionError("Unapproved serving projection accepted")
        except PermissionError:
            checks.append("Draft assertion denied serving projection")
        repository.retire_document(tenant, fixture.evidence.document_id)
        graph.retire(tenant_id=tenant, document_id=fixture.evidence.document_id)
        assert not graph.lookup(scope=scope, concept_ids=[fixture.subject.concept_id])
        checks.append("Retired evidence removed from graph lookup")
    finally:
        graph.close()
        serving.close()
    result = {
        "status": "PASS",
        "tested_at": datetime.now(UTC).isoformat(),
        "checks": checks,
        "synthetic_only": True,
        "medical_approval_granted": False,
    }
    output = ROOT / ".cache/final-integration/kg-runtime.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"KG runtime PASS: {len(checks)} checks on real PostgreSQL/Neo4j, draft lane only.")


if __name__ == "__main__":
    main()
