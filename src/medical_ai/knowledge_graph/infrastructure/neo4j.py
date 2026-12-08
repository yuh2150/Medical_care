"""Fixed Cypher templates. Every node/path is bound to tenant, lane and snapshot."""

from medical_ai.knowledge_graph.domain.models import GraphScope, identity


class Neo4jGraphStore:
    def __init__(self, uri, *, username, password, lane="serving", timeout=3):
        from neo4j import GraphDatabase

        if lane not in {"serving", "draft_research"} or not 0.1 <= timeout <= 10:
            raise ValueError("Invalid graph deployment scope")
        self.driver = GraphDatabase.driver(uri, auth=(username, password), connection_timeout=timeout)
        self.lane, self.timeout = lane, timeout

    def close(self):
        self.driver.close()

    def setup(self):
        self.driver.verify_connectivity()
        with self.driver.session(database="neo4j") as session:
            for label in ("KGConcept", "KGAssertion", "KGEvidence", "KGSnapshot"):
                session.run(
                    f"CREATE CONSTRAINT {label.lower()}_key IF NOT EXISTS FOR (n:{label}) REQUIRE n.key IS UNIQUE"
                ).consume()

    def _scope(self, scope):
        GraphScope.model_validate(scope.model_dump())
        if scope.lane != self.lane:
            raise PermissionError("Graph deployment lane cannot be overridden")
        return {"tenant": scope.tenant_id, "lane": scope.lane, "snapshot": scope.snapshot_id}

    def project_concepts(self, *, scope, concepts):
        params = self._scope(scope)
        rows = []
        for concept in concepts:
            if concept.tenant_id != scope.tenant_id:
                raise ValueError("Cross-tenant concept")
            rows.append(
                {
                    "key": identity(scope.tenant_id, scope.lane, scope.snapshot_id, concept.concept_id),
                    "id": concept.concept_id,
                    "label": concept.label,
                    "type": concept.entity_type,
                }
            )
        from neo4j import Query

        with self.driver.session(database="neo4j") as session:
            session.run(
                Query(
                    "UNWIND $rows AS r MERGE (c:KGConcept {key:r.key}) "
                    "SET c.tenant_id=$tenant,c.lane=$lane,c.snapshot=$snapshot,c.concept_id=r.id,c.label=r.label,c.entity_type=r.type",
                    timeout=self.timeout,
                ),
                **params,
                rows=rows,
            ).consume()
        return len(rows)

    def project(self, *, scope: GraphScope, assertions):
        params = self._scope(scope)
        if any(
            a.evidence.tenant_id != scope.tenant_id or (scope.lane == "serving" and a.review_status != "approved")
            for a in assertions
        ):
            raise PermissionError("Unapproved/cross-tenant projection rejected before mutation")
        self.project_concepts(scope=scope, concepts=[c for a in assertions for c in (a.subject, a.object)])
        rows = []
        for assertion in assertions:
            if assertion.evidence.tenant_id != scope.tenant_id or (
                scope.lane == "serving" and assertion.review_status != "approved"
            ):
                raise PermissionError("Unapproved/cross-tenant projection rejected")
            ev = assertion.evidence
            prefix = (scope.tenant_id, scope.lane, scope.snapshot_id)
            rows.append(
                {
                    "key": identity(*prefix, assertion.assertion_id),
                    "id": assertion.assertion_id,
                    "subject": identity(*prefix, assertion.subject.concept_id),
                    "object": identity(*prefix, assertion.object.concept_id),
                    "predicate": assertion.predicate,
                    "status": assertion.review_status,
                    "polarity": assertion.polarity,
                    "document": ev.document_id,
                    "chunk": ev.chunk_id,
                    "evidence": identity(*prefix, assertion.assertion_id, "evidence"),
                    "start": ev.start,
                    "end": ev.end,
                    "quote": ev.quote,
                    "digest": ev.chunk_sha256,
                    "version": ev.document_version,
                    "revision": ev.approval_revision,
                    "license": ev.license_id,
                    "uri": ev.source_uri,
                }
            )
        from neo4j import Query

        cypher = """UNWIND $rows AS r
        MATCH (s:KGConcept {key:r.subject}), (o:KGConcept {key:r.object})
        MERGE (a:KGAssertion {key:r.key})
        SET a.tenant_id=$tenant,a.lane=$lane,a.snapshot=$snapshot,a.assertion_id=r.id,
            a.predicate=r.predicate,a.review_status=r.status,a.polarity=r.polarity,a.retired=false,
            a.document_id=r.document,a.chunk_id=r.chunk
        MERGE (a)-[:SUBJECT]->(s) MERGE (a)-[:OBJECT]->(o)
        MERGE (e:KGEvidence {key:r.evidence})
        SET e.tenant_id=$tenant,e.lane=$lane,e.snapshot=$snapshot,e.chunk_id=r.chunk,e.document_id=r.document,
            e.start_offset=r.start,e.end_offset=r.end,e.quote=r.quote,e.chunk_sha256=r.digest,
            e.document_version=r.version,e.approval_revision=r.revision,e.license_id=r.license,e.source_uri=r.uri
        MERGE (a)-[:SUPPORTED_BY]->(e)
        MERGE (g:KGSnapshot {key:$snapshot_key})
        SET g.tenant_id=$tenant,g.lane=$lane,g.snapshot=$snapshot
        MERGE (a)-[:IN_SNAPSHOT]->(g)"""
        with self.driver.session(database="neo4j") as session:
            session.run(
                Query(cypher, timeout=self.timeout),
                **params,
                rows=rows,
                snapshot_key=identity(scope.tenant_id, scope.lane, scope.snapshot_id),
            ).consume()
        return len(rows)

    def lookup(self, *, scope, concept_ids):
        params = self._scope(scope)
        if len(concept_ids) > 20 or any(not isinstance(v, str) or len(v) > 256 for v in concept_ids):
            raise ValueError("Graph seed budget exceeded")
        from neo4j import Query

        frontier, visited, result = list(concept_ids), set(concept_ids), []
        for _hop in range(scope.max_hops):
            if not frontier or len(result) >= scope.limit:
                break
            cypher = """MATCH (a:KGAssertion)-[:SUBJECT]->(s:KGConcept), (a)-[:OBJECT]->(o:KGConcept)
            WHERE a.tenant_id=$tenant AND a.lane=$lane AND a.snapshot=$snapshot AND a.retired=false
              AND s.tenant_id=$tenant AND s.lane=$lane AND s.snapshot=$snapshot
              AND o.tenant_id=$tenant AND o.lane=$lane AND o.snapshot=$snapshot
              AND (s.concept_id IN $seeds OR o.concept_id IN $seeds)
              AND ($lane='draft_research' OR (a.review_status='approved' AND a.polarity='ASSERTED'))
              AND ($documents IS NULL OR a.document_id IN $documents)
            RETURN a.assertion_id AS id,s.concept_id AS subject,o.concept_id AS object ORDER BY id LIMIT $budget"""
            with self.driver.session(database="neo4j") as session:
                rows = list(
                    session.run(
                        Query(cypher, timeout=self.timeout),
                        **params,
                        seeds=frontier,
                        documents=list(scope.document_ids) if scope.document_ids else None,
                        budget=scope.limit,
                    )
                )
            frontier = []
            for row in rows:
                if row["id"] not in result:
                    result.append(row["id"])
                for key in ("subject", "object"):
                    if row[key] not in visited:
                        visited.add(row[key])
                        frontier.append(row[key])
            frontier = frontier[:20]
        return result[: scope.limit]

    def retire(self, *, tenant_id, document_id, snapshot_id=None):
        from neo4j import Query

        with self.driver.session(database="neo4j") as session:
            session.run(
                Query(
                    "MATCH (a:KGAssertion {tenant_id:$tenant,lane:$lane,document_id:$document}) WHERE $snapshot IS NULL OR a.snapshot=$snapshot SET a.retired=true",
                    timeout=self.timeout,
                ),
                tenant=tenant_id,
                lane=self.lane,
                document=document_id,
                snapshot=snapshot_id,
            ).consume()
