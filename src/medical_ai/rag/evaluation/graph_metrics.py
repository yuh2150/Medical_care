"""Observed source-finding metrics, never substituted for clinical graph labels."""

import random
from collections import Counter
from statistics import mean


def source_cluster_intervals(rows, *, draws=2000, seed=0):
    """Paired cluster bootstrap: translations and queries sharing sources stay together."""
    baseline = {row["case_id"]: row for row in rows if row["mode"] == "dense"}
    if not baseline or draws < 100:
        raise ValueError("Dense observations and at least 100 bootstrap draws required")
    parents = {}

    def root(source):
        parents.setdefault(source, source)
        if parents[source] != source:
            parents[source] = root(parents[source])
        return parents[source]

    for case in baseline.values():
        sources = case["relevant_sources"]
        for source in sources[1:]:
            parents[root(source)] = root(sources[0])
    groups = {}
    for key, case in baseline.items():
        groups.setdefault(root(case["relevant_sources"][0]), []).append(key)
    clusters = list(groups.values())
    result = {}
    for mode in sorted({row["mode"] for row in rows}):
        observed = {row["case_id"]: row for row in rows if row["mode"] == mode}
        if observed.keys() != baseline.keys():
            raise ValueError("Every mode must observe exactly the same benchmark queries")
        rng = random.Random(seed)
        samples, differences = [], []
        for _ in range(draws):
            keys = [key for group in rng.choices(clusters, k=len(clusters)) for key in group]
            samples.append(mean(observed[key]["mrr"] for key in keys))
            differences.append(mean(observed[key]["mrr"] - baseline[key]["mrr"] for key in keys))

        def interval(values):
            values = sorted(values)
            return [values[int((draws - 1) * 0.025)], values[int((draws - 1) * 0.975)]]

        result[mode] = {
            "source_clusters": len(clusters),
            "queries": len(observed),
            "mrr_percentile_95_ci": interval(samples),
            "paired_mrr_delta_vs_dense_95_ci": interval(differences),
            "resampling_draws": draws,
            "seed": seed,
            "scope": "Uncertainty of weak source-finding qrels; not clinical correctness or an unseen promotion test",
        }
    return result


def research_strata(rows):
    result = {}
    for mode in sorted({row["mode"] for row in rows}):
        observed = [row for row in rows if row["mode"] == mode]
        result[mode] = {}
        for label, predicate in {
            "vi_text_heuristic": lambda row: any(c in row["question"].casefold() for c in "ăâđêôơư"),
            "other_text": lambda row: not any(c in row["question"].casefold() for c in "ăâđêôơư"),
            "single_source": lambda row: len(row["relevant_sources"]) == 1,
            "multiple_sources": lambda row: len(row["relevant_sources"]) > 1,
        }.items():
            selected = [row for row in observed if predicate(row)]
            result[mode][label] = {
                "queries": len(selected),
                **{
                    metric: mean(row[metric] for row in selected) if selected else None
                    for metric in ("mrr", "recall_at_k", "ndcg_at_k")
                },
            }
        result[mode]["observed_graph_evidence"] = {
            "queries_with_graph_candidates": sum(row["graph_candidate_hits"] > 0 for row in observed),
            "graph_chunks_in_context": sum(row["graph_context_hits"] for row in observed),
            "returned_support_path_lengths": dict(
                Counter(hop for row in observed for hop in row["support_path_lengths"])
            ),
            "clinical_path_recall": None,
            "reason": "No independently reviewed clinical path qrels. Multiple source finding is not medical multi-hop reasoning.",
        }
    return result
