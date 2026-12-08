"""Whole-path support and citation gates; path discovery never establishes a medical claim."""

from dataclasses import replace


def complete_path_context(candidates):
    available = {(c.tenant_id, c.document_id, c.chunk_id) for c in candidates}
    result = []
    for candidate in candidates:
        if "graph" not in candidate.retrieval_sources:
            result.append(
                replace(
                    candidate,
                    metadata={key: value for key, value in candidate.metadata.items() if not key.startswith("graph_")},
                )
            )
            continue
        paths = [
            path
            for path in candidate.metadata.get("graph_support_paths", [])
            if path
            and all(
                (hop["evidence"]["tenant_id"], hop["evidence"]["document_id"], hop["evidence"]["chunk_id"]) in available
                for hop in path
            )
        ]
        if paths:
            result.append(replace(candidate, metadata={**candidate.metadata, "graph_support_paths": paths}))
        elif set(candidate.retrieval_sources) - {"graph"}:
            result.append(
                replace(
                    candidate,
                    retrieval_sources=tuple(s for s in candidate.retrieval_sources if s != "graph"),
                    metadata={k: v for k, v in candidate.metadata.items() if not k.startswith("graph_")},
                )
            )
    return result


class PathCitationValidator:
    def __init__(self, retriever):
        self.retriever = retriever

    def validate(self, path, *, filters, cited_chunk_ids, claim_polarity, quoted_context):
        if not path or len(path) > 2 or filters.tenant_id != self.retriever.scope.tenant_id:
            return False
        previous = None
        seen = set()
        for hop in path:
            key = hop.get("assertion_id")
            if not key or key in seen:
                return False
            seen.add(key)
            assertion = self.retriever.assertions.get_in_snapshot(self.retriever.scope, key)
            if assertion is None or assertion.evidence.model_dump(mode="json") != hop.get("evidence"):
                return False
            candidate = self.retriever._validated_candidate(
                assertion, self.retriever.scope, filters, filters.document_ids
            )
            if candidate is None or candidate.chunk_id not in cited_chunk_ids:
                return False
            if assertion.polarity != claim_polarity or assertion.context_cues != {
                k: tuple(v) for k, v in hop.get("context_cues", {}).items()
            }:
                return False
            if any(cue not in quoted_context for cues in assertion.context_cues.values() for cue in cues):
                return False
            endpoints = {assertion.subject.concept_id, assertion.object.concept_id}
            if previous is not None and not endpoints.intersection(previous):
                return False
            previous = endpoints
        return True
