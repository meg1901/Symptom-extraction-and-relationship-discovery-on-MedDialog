"""Load saved artifacts for the command-line demo and the local server."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import joblib

from sml.config import Config
from sml.extract import analyze_text, symptom_set
from sml.lexicon import Lexicon
from sml.models import SymptomClassifier


def load_runtime(cfg: Config) -> dict[str, object]:
    lexicon = Lexicon.load(cfg.lexicon_path)
    graph_path = cfg.results_dir / "graph.json"
    graph = {"nodes": [], "links": []}
    if graph_path.exists():
        graph = json.loads(graph_path.read_text())
    adjacency: dict[str, list[dict[str, object]]] = defaultdict(list)
    for link in graph.get("links", []):
        adjacency[link["source"]].append(link)
        flipped = dict(link)
        flipped["source"], flipped["target"] = link["target"], link["source"]
        adjacency[link["target"]].append(flipped)
    for neighbors in adjacency.values():
        neighbors.sort(key=lambda item: -float(item.get("npmi", 0.0)))
    clusters = {node["id"]: node.get("cluster") for node in graph.get("nodes", [])}
    systems = {node["id"]: node.get("system", "") for node in graph.get("nodes", [])}
    model_path = cfg.results_dir / "models" / "svm.joblib"
    model = joblib.load(model_path) if model_path.exists() else None
    return {
        "lexicon": lexicon,
        "adjacency": adjacency,
        "clusters": clusters,
        "systems": systems,
        "model": model,
        "window": cfg.negation_window,
    }


def analyze(bundle: dict[str, object], text: str) -> dict[str, object]:
    lexicon: Lexicon = bundle["lexicon"]  # type: ignore[assignment]
    window = int(bundle["window"])
    _, mentions = analyze_text(text, lexicon, window)
    by_status: dict[str, list[str]] = defaultdict(list)
    for mention in mentions:
        by_status[mention.status].append(mention.canonical)
    affirmed = symptom_set(mentions, "context")
    model: SymptomClassifier | None = bundle["model"]  # type: ignore[assignment]
    ml_labels = sorted(model.predict([text])[0]) if model is not None else []
    related = []
    adjacency = bundle["adjacency"]
    for symptom in sorted(affirmed):
        neighbors = []
        for link in list(adjacency.get(symptom, []))[:5]:  # type: ignore[attr-defined]
            neighbors.append(
                {
                    "symptom": link["target"],
                    "npmi": round(float(link["npmi"]), 3),
                    "system": bundle["systems"].get(link["target"], ""),  # type: ignore[attr-defined]
                }
            )
        related.append(
            {
                "symptom": symptom,
                "system": lexicon.system.get(symptom, ""),
                "cluster": bundle["clusters"].get(symptom),  # type: ignore[attr-defined]
                "neighbors": neighbors,
            }
        )
    return {
        "affirmed": [item["symptom"] for item in related],
        "negated": sorted(set(by_status.get("negated", []))),
        "uncertain": sorted(set(by_status.get("uncertain", []))),
        "historical": sorted(set(by_status.get("historical", []))),
        "other": sorted(set(by_status.get("other", []))),
        "ml": ml_labels,
        "related": related,
        "crisis": "suicidal ideation" in affirmed or "suicidal ideation" in ml_labels,
    }
