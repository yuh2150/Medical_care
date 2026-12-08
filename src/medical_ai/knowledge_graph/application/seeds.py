"""Entity seeds from licensed aliases and observed mentions, with bounded vector-evidence bridging."""

import re

from medical_ai.knowledge_graph.application.terminology import normalized
from medical_ai.rag.application.medical_query import medical_entities


class EntitySeedResolver:
    def __init__(self, concepts, *, terminology=None, mention_aliases=None, active_ids=None):
        self.entries = {}
        for concept in concepts:
            if active_ids is not None and concept.concept_id not in active_ids:
                continue
            aliases = [concept.label, *(mention_aliases or {}).get(concept.concept_id, [])]
            if terminology:
                aliases.extend(terminology.aliases(concept))
            self.entries[concept.concept_id] = (
                concept.tenant_id,
                {normalized(a) for a in aliases if len(a.strip()) >= 3},
            )

    def resolve(self, query, *, tenant_id, bridge_texts=(), limit=20):
        if not 1 <= limit <= 20 or len(bridge_texts) > 3:
            raise ValueError("Entity seed budget exceeded")
        text = normalized(query)
        text += " " + " ".join(entity.canonical for entity in medical_entities(query))
        ranked = []
        for code, (tenant, aliases) in self.entries.items():
            if tenant != tenant_id:
                continue
            direct = max((len(a) for a in aliases if re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", text)), default=0)
            bridge = max(
                (
                    len(a)
                    for a in aliases
                    for passage in bridge_texts
                    if re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", normalized(passage[:2400]))
                ),
                default=0,
            )
            if direct or bridge:
                ranked.append((0 if direct else 1, -(direct or bridge), code))
        ranked.sort()
        return [row[2] for row in ranked[:limit]]
