"""Symptom graphs, community detection, and symptom expansion."""

from __future__ import annotations

from collections import defaultdict

import networkx as nx
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def build_graph(
    pairs: pd.DataFrame,
    vocabulary: list[str],
    min_cooccur: int,
    npmi_min: float,
    p_value_max: float,
) -> nx.Graph:
    """Undirected weighted graph. Edge weight is NPMI."""
    allowed = set(vocabulary)
    graph = nx.Graph()
    graph.add_nodes_from(sorted(allowed))
    if pairs.empty:
        return graph
    p_ok = pairs["p_value"].isna() | (pairs["p_value"] <= p_value_max)
    usable = pairs[
        (pairs["n_ij"] >= min_cooccur)
        & (pairs["npmi"] >= npmi_min)
        & p_ok
        & (pairs["a"].isin(allowed))
        & (pairs["b"].isin(allowed))
    ]
    for row in usable.itertuples(index=False):
        graph.add_edge(
            row.a,
            row.b,
            weight=float(row.npmi),
            n_ij=int(row.n_ij),
            jaccard=float(row.jaccard),
            lift=float(row.lift),
            chi2=float(row.chi2) if pd.notna(row.chi2) else 0.0,
            p_value=float(row.p_value) if pd.notna(row.p_value) else 1.0,
        )
    return graph


def cluster_graph(graph: nx.Graph, seed: int) -> list[dict[str, object]]:
    """Louvain communities on edges that carry a positive NPMI weight."""
    working = graph.edge_subgraph(
        [(u, v) for u, v, data in graph.edges(data=True) if data.get("weight", 0) > 0]
    ).copy()
    working.remove_nodes_from([node for node in list(working.nodes) if working.degree(node) == 0])
    if working.number_of_edges() == 0:
        return []
    communities = nx.community.louvain_communities(working, weight="weight", seed=seed, resolution=1.0)
    modularity = float(nx.community.modularity(working, communities, weight="weight"))
    records: list[dict[str, object]] = []
    for index, members in enumerate(sorted(communities, key=lambda group: (-len(group), sorted(group)[0]))):
        ordered = sorted(members)
        records.append(
            {
                "cluster": index,
                "size": len(ordered),
                "symptoms": ordered,
                "modularity": modularity,
            }
        )
    return records


def external_agreement(
    clusters: list[dict[str, object]],
    labels: dict[str, str],
) -> dict[str, float]:
    """Compare graph communities with an external grouping such as body system."""
    if not clusters:
        return {"nmi": 0.0, "ari": 0.0, "purity": 0.0, "n": 0}
    true_labels: list[str] = []
    pred_labels: list[int] = []
    for cluster in clusters:
        for symptom in cluster["symptoms"]:  # type: ignore[index]
            if symptom not in labels:
                continue
            true_labels.append(labels[symptom])
            pred_labels.append(int(cluster["cluster"]))  # type: ignore[arg-type]
    if len(set(true_labels)) < 2 or len(set(pred_labels)) < 1 or not true_labels:
        return {"nmi": 0.0, "ari": 0.0, "purity": 0.0, "n": len(true_labels)}
    majority = 0
    for cluster_id in set(pred_labels):
        members = [label for label, pred in zip(true_labels, pred_labels, strict=True) if pred == cluster_id]
        if not members:
            continue
        counts: dict[str, int] = defaultdict(int)
        for label in members:
            counts[label] += 1
        majority += max(counts.values())
    purity = majority / len(true_labels)
    ari = float(adjusted_rand_score(true_labels, pred_labels)) if len(set(pred_labels)) > 1 else 0.0
    nmi = (
        float(normalized_mutual_info_score(true_labels, pred_labels))
        if len(set(pred_labels)) > 1
        else 0.0
    )
    return {"nmi": nmi, "ari": ari, "purity": purity, "n": len(true_labels)}


def _pair_lookup(pairs: pd.DataFrame, column: str) -> dict[tuple[str, str], float]:
    lookup: dict[tuple[str, str], float] = {}
    for row in pairs.itertuples(index=False):
        value = getattr(row, column)
        if pd.isna(value):
            continue
        number = float(value)
        if column == "npmi":
            number = max(number, 0.0)
        elif column == "lift":
            number = max(number - 1.0, 0.0)
        lookup[(row.a, row.b)] = number
        lookup[(row.b, row.a)] = number
    return lookup


def _rank_by_sum(
    candidate_pool: list[str],
    seeds: list[str],
    lookup: dict[tuple[str, str], float],
) -> list[str]:
    scored = []
    for candidate in candidate_pool:
        total = sum(lookup.get((candidate, seed), 0.0) for seed in seeds)
        scored.append((total, candidate))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [name for _, name in scored]


def leave_one_out(
    pairs: pd.DataFrame,
    groups: dict[str, list[str]],
    vocabulary: list[str],
    graph: nx.Graph,
    ks: list[int],
    min_group: int = 3,
) -> tuple[pd.DataFrame, dict[int, float], int]:
    """Hold out one symptom and ask each method to retrieve it from the others in its group."""
    measures = {
        "npmi": _pair_lookup(pairs, "npmi"),
        "jaccard": _pair_lookup(pairs, "jaccard"),
        "lift": _pair_lookup(pairs, "lift"),
        "chi2": _pair_lookup(pairs, "chi2"),
    }
    vocab = set(vocabulary)
    rows: list[dict[str, object]] = []
    trials = 0
    chance = {k: [] for k in ks}
    for group_name, members in sorted(groups.items()):
        present = [member for member in members if member in vocab]
        if len(present) < min_group:
            continue
        for held in present:
            seeds = [member for member in present if member != held]
            pool = sorted(vocab - set(seeds))
            if held not in pool or not pool:
                continue
            trials += 1
            for k in ks:
                chance[k].append(min(k, len(pool)) / len(pool))
            rankings = {
                name: _rank_by_sum(pool, seeds, lookup) for name, lookup in measures.items()
            }
            rankings["ppr"] = _pagerank_ranking(graph, seeds, pool)
            for method, ranking in rankings.items():
                rank = ranking.index(held) + 1 if held in ranking else len(pool) + 1
                record: dict[str, object] = {
                    "group": group_name,
                    "held_out": held,
                    "method": method,
                    "rank": rank,
                    "mrr": 1.0 / rank if held in ranking else 0.0,
                    "n_candidates": len(pool),
                }
                for k in ks:
                    record[f"hit@{k}"] = int(held in ranking[:k])
                rows.append(record)
    frame = pd.DataFrame(rows)
    chance_mean = {k: (sum(values) / len(values) if values else 0.0) for k, values in chance.items()}
    return frame, chance_mean, trials


def _pagerank_ranking(graph: nx.Graph, seeds: list[str], pool: list[str]) -> list[str]:
    present = [seed for seed in seeds if seed in graph]
    if not present:
        return pool
    personalization = {node: 0.0 for node in graph.nodes}
    share = 1.0 / len(present)
    for seed in present:
        personalization[seed] = share
    try:
        scores = nx.pagerank(graph, alpha=0.85, personalization=personalization, weight="weight")
    except nx.PowerIterationFailedConvergence:
        return pool
    ranked = sorted(pool, key=lambda name: (-scores.get(name, 0.0), name))
    return ranked


def summarize_expansion(frame: pd.DataFrame, ks: list[int]) -> list[dict[str, float | str | int]]:
    if frame.empty:
        return []
    rows: list[dict[str, float | str | int]] = []
    for method, group in frame.groupby("method"):
        record: dict[str, float | str | int] = {
            "method": str(method),
            "trials": int(len(group)),
            "mrr": float(group["mrr"].mean()),
        }
        for k in ks:
            record[f"recall@{k}"] = float(group[f"hit@{k}"].mean())
        rows.append(record)
    order = {"npmi": 0, "jaccard": 1, "lift": 2, "chi2": 3, "ppr": 4}
    rows.sort(key=lambda row: order.get(str(row["method"]), 9))
    return rows
