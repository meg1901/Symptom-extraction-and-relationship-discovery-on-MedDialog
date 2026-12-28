"""Figures for the report and the demo dashboard."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import seaborn as sns

PALETTE = ["#1b4f72", "#0e6655", "#b9770e", "#6c3483", "#922b21", "#1a5276", "#196f3d"]


def _finish(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()


def plot_lengths(word_counts: pd.Series, path: Path) -> None:
    plt.figure(figsize=(7.2, 4.2))
    plt.hist(word_counts.clip(upper=400), bins=40, color=PALETTE[0])
    plt.xlabel("Words in the patient message")
    plt.ylabel("Dialogues")
    plt.title("Length of patient messages")
    _finish(path)


def plot_frequency(counts: pd.Series, path: Path) -> None:
    plt.figure(figsize=(8, 6))
    ordered = counts.sort_values()
    plt.barh(ordered.index, ordered.values, color=PALETTE[1])
    plt.xlabel("Dialogues with an affirmed mention")
    plt.title("Most common affirmed symptoms")
    _finish(path)


def plot_assertion(status_counts: dict[str, int], path: Path) -> None:
    plt.figure(figsize=(6.2, 4.2))
    labels = list(status_counts)
    values = [status_counts[label] for label in labels]
    plt.bar(labels, values, color=PALETTE[: len(labels)])
    plt.ylabel("Mentions")
    plt.title("Assertion status of lexicon matches")
    _finish(path)


def plot_extraction(metrics: list[dict[str, object]], path: Path) -> None:
    if not metrics:
        return
    frame = pd.DataFrame(metrics)
    plt.figure(figsize=(8.4, 4.6))
    x = range(len(frame))
    width = 0.25
    for offset, column, color in (
        (-width, "precision", PALETTE[0]),
        (0, "recall", PALETTE[1]),
        (width, "f1", PALETTE[2]),
    ):
        plt.bar([item + offset for item in x], frame[column], width=width, label=column, color=color)
    plt.xticks(list(x), frame["model"], rotation=20, ha="right")
    plt.ylim(0, 1.18)
    plt.ylabel("Score")
    plt.title("Symptom extraction on the annotated sentences")
    plt.legend(ncol=3, loc="upper center", frameon=False)
    _finish(path)


def plot_heatmap(pairs: pd.DataFrame, support: Counter[str], path: Path, top_n: int = 16) -> None:
    names = [name for name, _ in support.most_common(top_n)]
    if len(names) < 2 or pairs.empty:
        return
    matrix = pd.DataFrame(0.0, index=names, columns=names)
    allowed = set(names)
    for row in pairs.itertuples(index=False):
        if row.a in allowed and row.b in allowed:
            matrix.loc[row.a, row.b] = max(float(row.npmi), 0.0)
            matrix.loc[row.b, row.a] = max(float(row.npmi), 0.0)
    plt.figure(figsize=(9.2, 7.6))
    sns.heatmap(matrix, cmap="YlGnBu", vmin=0, square=True, cbar_kws={"label": "NPMI"})
    plt.title("Normalized PMI among frequent symptoms")
    _finish(path)


def plot_graph(graph: nx.Graph, clusters: list[dict[str, object]], path: Path, max_edges: int = 12) -> None:
    """One panel per Louvain community, using the strongest edges inside that community."""
    panels = [record for record in clusters if len(record["symptoms"]) >= 2]  # type: ignore[arg-type]
    if not panels or graph.number_of_edges() == 0:
        return
    columns = 2
    rows = (len(panels) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(13.5, 4.7 * rows))
    flat = list(axes.ravel())
    for axis, record in zip(flat, panels):
        members = {str(name) for name in record["symptoms"]}  # type: ignore[index]
        intra = [
            (left, right, data)
            for left, right, data in graph.edges(data=True)
            if left in members and right in members
        ]
        intra.sort(key=lambda item: -float(item[2].get("weight", 0)))
        view = nx.Graph()
        for left, right, data in intra[:max_edges]:
            view.add_edge(left, right, **data)
        axis.set_title(f"C{record['cluster']}", fontsize=13, loc="left")
        if view.number_of_nodes() == 0:
            axis.axis("off")
            continue
        position = nx.circular_layout(view)
        label_pos = {node: (x * 1.32, y * 1.32) for node, (x, y) in position.items()}
        color = PALETTE[int(record["cluster"]) % len(PALETTE)]  # type: ignore[arg-type]
        weights = [2.4 * float(data.get("weight", 0.2)) for _, _, data in view.edges(data=True)]
        nx.draw_networkx_edges(view, position, ax=axis, width=weights, alpha=0.55, edge_color="#7f8c8d")
        nx.draw_networkx_nodes(
            view, position, ax=axis, node_color=color, node_size=260, linewidths=0.4, edgecolors="white"
        )
        nx.draw_networkx_labels(view, label_pos, ax=axis, font_size=8)
        axis.set_axis_off()
        axis.set_xlim(-1.95, 1.95)
        axis.set_ylim(-1.75, 1.75)
    for axis in flat[len(panels) :]:
        axis.axis("off")
    fig.suptitle("Strongest NPMI edges inside each Louvain community", fontsize=14)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_expansion(
    summaries: dict[str, list[dict[str, object]]],
    chance: dict[str, dict[int, float]],
    path: Path,
) -> None:
    if not summaries:
        return
    plt.figure(figsize=(8.2, 4.8))
    methods = None
    width = 0.18
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]
    series = list(summaries.items())
    for index, (name, rows) in enumerate(series):
        if methods is None:
            methods = [str(row["method"]) for row in rows]
        values = [float(row["recall@5"]) for row in rows]
        positions = [item + offsets[index] for item in range(len(values))]
        plt.bar(positions, values, width=width, label=name, color=PALETTE[index % len(PALETTE)])
    if methods:
        plt.xticks(range(len(methods)), methods)
    plt.ylim(0, 1)
    plt.ylabel("Recall@5")
    plt.title("Symptom expansion: recovering a held-out group member")
    plt.legend()
    _finish(path)
    del chance


def plot_clusters(clusters: list[dict[str, object]], path: Path) -> None:
    if not clusters:
        return
    labels = [f"C{record['cluster']}" for record in clusters]
    sizes = [int(record["size"]) for record in clusters]
    plt.figure(figsize=(7.2, 4.2))
    plt.bar(labels, sizes, color=PALETTE[3])
    plt.ylabel("Symptoms")
    plt.title("Louvain community sizes")
    _finish(path)
