"""Graph candidates are exact authoritative source chunks, never serialized graph facts."""

import asyncio
from dataclasses import replace
from datetime import UTC, datetime

from medical_ai.knowledge_graph.application.seeds import EntitySeedResolver
from medical_ai.knowledge_graph.domain.validation import validate_evidence
from medical_ai.rag.application.clinical_safety import MedicalSafetyGate
from medical_ai.rag.domain.models import RetrievalCandidate


class GraphEvidenceRetriever:
    def __init__(self, *, projection, assertions, documents, scope, concepts, seed_resolver=None):
        self.projection, self.assertions, self.documents = projection, assertions, documents
        self.scope, self.concepts = scope, concepts
        self.seed_resolver = seed_resolver or EntitySeedResolver(concepts)

    async def search_with_trace(self, *, query, filters, limit, seed_texts=()):
        trace = {"seed_count": 0, "rejected_evidence": 0, "conflicting_evidence": 0, "clinical_support": "NOT_ASSESSED"}
        if not 1 <= limit <= 100:
            raise ValueError("Graph evidence budget exceeded")
        if filters.tenant_id != self.scope.tenant_id or MedicalSafetyGate().question_risk(query):
            return [], {**trace, "decision": "refuse", "reason": "scope_or_safety"}

        def search():
            seeds = self.seed_resolver.resolve(query, tenant_id=filters.tenant_id, bridge_texts=seed_texts)
            trace["seed_count"] = len(seeds)
            documents = filters.document_ids
            if self.scope.document_ids:
                documents = tuple(v for v in (documents or self.scope.document_ids) if v in self.scope.document_ids)
                if not documents:
                    return []
            scope = self.scope.model_copy(update={"document_ids": documents, "limit": 100, "max_hops": 1})
            selected = {}
            frontier = {seed: [] for seed in seeds}
            visited = set(seeds)
            for _hop in range(self.scope.max_hops):
                if not frontier or len(selected) >= limit:
                    break
                found = self.projection.lookup(scope=scope, concept_ids=list(frontier))
                next_frontier = {}
                for assertion_id in found:
                    assertion = self.assertions.get_in_snapshot(scope, assertion_id)
                    if not assertion:
                        continue
                    endpoints = (assertion.subject.concept_id, assertion.object.concept_id)
                    parent = next((endpoint for endpoint in endpoints if endpoint in frontier), None)
                    if parent is None:
                        continue
                    if any(hop["assertion_id"] == assertion_id for hop in frontier[parent]):
                        continue
                    candidate = self._validated_candidate(assertion, scope, filters, documents, diagnostics=trace)
                    if candidate is None:
                        trace["rejected_evidence"] += 1
                        continue
                    path = [
                        *frontier[parent],
                        {
                            "assertion_id": assertion_id,
                            "evidence": assertion.evidence.model_dump(mode="json"),
                            "polarity": assertion.polarity,
                            "context": assertion.context,
                            "context_cues": assertion.context_cues,
                            "subject_id": assertion.subject.concept_id,
                            "object_id": assertion.object.concept_id,
                        },
                    ]
                    old = selected.get(candidate.chunk_id)
                    paths = list(old.metadata.get("graph_support_paths", [])) if old else []
                    if path not in paths:
                        paths.append(path)
                    selected[candidate.chunk_id] = replace(
                        candidate,
                        metadata={
                            **candidate.metadata,
                            "graph_support_paths": paths,
                            "graph_path_is_clinical_inference": False,
                        },
                    )
                    for endpoint in endpoints:
                        if endpoint not in visited:
                            next_frontier.setdefault(endpoint, path)
                    if len(selected) >= limit:
                        break
                frontier = dict(list(next_frontier.items())[:20])
                visited.update(frontier)
            return [replace(c, final_rank=i) for i, c in enumerate(list(selected.values())[:limit], 1)]

        try:
            values = await asyncio.wait_for(asyncio.to_thread(search), timeout=3)
            decision = (
                "conflicting_evidence"
                if trace["conflicting_evidence"]
                else "candidates_found"
                if values
                else "insufficient_evidence"
            )
            return values, {**trace, "decision": decision}
        except TimeoutError:
            return [], {**trace, "decision": "timeout"}
        except Exception as exc:  # noqa: BLE001 - typed per-request dependency outcome; never a clinical fact
            return [], {**trace, "decision": "dependency_error", "error_type": type(exc).__name__}

    async def search(self, *, query, filters, limit, seed_texts=()):
        values, _trace = await self.search_with_trace(query=query, filters=filters, limit=limit, seed_texts=seed_texts)
        return values

    def _validated_candidate(self, assertion, scope, filters, documents, *, diagnostics=None):
        if not assertion:
            return None
        document = self.documents.get_document(document_id=assertion.evidence.document_id)
        chunks = self.documents.get_chunks(chunk_ids=[assertion.evidence.chunk_id])
        if document is None or not chunks:
            return None
        chunk = chunks[0]
        if not validate_evidence(assertion, chunk, document, serving=scope.lane == "serving"):
            return None
        if documents and chunk.document_id not in documents:
            return None
        if scope.document_ids and chunk.document_id not in scope.document_ids:
            return None
        if not all(
            not values or chunk.metadata.get(key) in values
            for key, values in (
                ("language", filters.languages),
                ("specialty", filters.specialties),
                ("publisher", filters.publishers),
                ("source_type", filters.source_types),
            )
        ):
            return None
        if filters.date_from or filters.date_to:
            try:
                created = datetime.fromisoformat(str(chunk.metadata.get("created_at")))
                created = created.replace(tzinfo=UTC) if created.tzinfo is None else created
                lower = filters.date_from
                upper = filters.date_to
                lower = lower.replace(tzinfo=UTC) if lower and lower.tzinfo is None else lower
                upper = upper.replace(tzinfo=UTC) if upper and upper.tzinfo is None else upper
                if (lower and created < lower) or (upper and created > upper):
                    return None
            except (ValueError, TypeError):
                return None
        acl = chunk.metadata.get("acl")
        if acl and not set(acl).intersection(filters.principal_ids + filters.roles):
            return None
        if scope.lane == "serving" and not document.governance.is_retrievable():
            return None
        if scope.lane == "serving":
            for other in self.assertions.opposed(scope, assertion):
                other_document = self.documents.get_document(document_id=other.evidence.document_id)
                other_chunks = self.documents.get_chunks(chunk_ids=[other.evidence.chunk_id])
                if (
                    other_document
                    and other_document.governance.is_retrievable()
                    and other_chunks
                    and validate_evidence(other, other_chunks[0], other_document)
                ):
                    # Different population/condition wording needs expert adjudication, not confidence/degree voting.
                    if diagnostics is not None:
                        diagnostics["conflicting_evidence"] += 1
                    return None
        return RetrievalCandidate(
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            tenant_id=chunk.tenant_id,
            content=chunk.text,
            title=chunk.metadata.get("title"),
            source_uri=assertion.evidence.source_uri,
            metadata={**chunk.metadata, "graph_assertion_id": assertion.assertion_id},
            retrieval_sources=("graph",),
        )


def named_rank_fusion(sources, *, weights=None, k=20, limit=40):
    if not 0 <= k <= 1000 or not 1 <= limit <= 100:
        raise ValueError("Fusion budget invalid")
    weights = weights or {}
    merged, scores, conflicted = {}, {}, set()
    for name, candidates in sources.items():
        weight = weights.get(name, 1.0)
        if not 0 <= weight <= 10:
            raise ValueError("Fusion weight invalid")
        seen = set()
        for rank, item in enumerate(candidates, 1):
            if item.chunk_id in conflicted or item.chunk_id in seen:
                continue
            seen.add(item.chunk_id)
            old = merged.get(item.chunk_id)
            if old and (old.tenant_id, old.document_id, old.content) != (
                item.tenant_id,
                item.document_id,
                item.content,
            ):
                conflicted.add(item.chunk_id)
                merged.pop(item.chunk_id, None)
                scores.pop(item.chunk_id, None)
                continue
            merged[item.chunk_id] = replace(
                old or item,
                metadata={
                    **(old or item).metadata,
                    **{key: value for key, value in item.metadata.items() if key.startswith("graph_")},
                },
                retrieval_sources=tuple(sorted(set((old or item).retrieval_sources) | {name})),
            )
            scores[item.chunk_id] = scores.get(item.chunk_id, 0) + weight / (k + rank)
    values = sorted(merged.values(), key=lambda c: (-scores[c.chunk_id], c.chunk_id))
    return [replace(item, fusion_score=scores[item.chunk_id], final_rank=i) for i, item in enumerate(values[:limit], 1)]


class GraphHybridRetriever:
    def __init__(self, *, dense, sparse, graph, top_k=30, graph_weight=0.5, timeout=10):
        if not 1 <= top_k <= 100 or not 0 <= graph_weight <= 2 or not 0.1 <= timeout <= 60:
            raise ValueError("Graph retrieval budget invalid")
        self.dense, self.sparse, self.graph = dense, sparse, graph
        self.top_k, self.graph_weight, self.timeout = top_k, graph_weight, timeout

    async def search_with_trace(self, *, query, filters):
        started = asyncio.get_running_loop().time()
        trace = {"graph_error": None, "clinical_support": "NOT_ASSESSED"}

        async def graph_or_empty(bridge_texts):
            try:
                return await asyncio.wait_for(
                    self.graph.search(
                        query=query.dense_query, filters=filters, limit=self.top_k, seed_texts=bridge_texts
                    ),
                    timeout=max(0.001, min(3, self.timeout - (asyncio.get_running_loop().time() - started))),
                )
            except Exception as exc:  # noqa: BLE001 - optional graph dependency fails closed to canonical dense/BM25
                trace["graph_error"] = type(exc).__name__
                return []

        dense, sparse = await asyncio.wait_for(
            asyncio.gather(
                self.dense.search(query=query.dense_query, filters=filters, limit=self.top_k),
                self.sparse.search(query=query.lexical_query, filters=filters, limit=self.top_k),
                return_exceptions=True,
            ),
            timeout=self.timeout,
        )
        trace["dense_error"] = type(dense).__name__ if isinstance(dense, Exception) else None
        trace["bm25_error"] = type(sparse).__name__ if isinstance(sparse, Exception) else None
        dense = [] if isinstance(dense, Exception) else dense
        sparse = [] if isinstance(sparse, Exception) else sparse
        bridge = tuple(c.content for c in dense[:3] if c.tenant_id == filters.tenant_id)
        graph = await graph_or_empty(bridge)
        values = named_rank_fusion(
            {"dense": dense, "bm25": sparse, "graph": graph}, weights={"graph": self.graph_weight}, limit=40
        )
        trace.update(
            dense_candidates=len(dense),
            bm25_candidates=len(sparse),
            raw_graph_candidates=len(graph),
            fused_graph_candidates=sum("graph" in c.retrieval_sources for c in values),
        )
        return values, trace

    async def search(self, *, query, filters):
        values, _trace = await self.search_with_trace(query=query, filters=filters)
        return values
