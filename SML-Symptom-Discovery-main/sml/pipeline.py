"""End-to-end symptom extraction, relation discovery, and evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import networkx as nx
import pandas as pd
from tqdm import tqdm

from sml.acquire import load_documents
from sml.associate import association_table, symptom_support
from sml.config import ROOT, Config
from sml.dashboard import write_dashboard
from sml.extract import analyze_text, extract_normalized, symptom_set
from sml.graph import (
    build_graph,
    cluster_graph,
    external_agreement,
    leave_one_out,
    summarize_expansion,
)
from sml.lexicon import Lexicon
from sml.metrics import bootstrap_f1, macro_f1, per_symptom, prf
from sml.models import SymptomClassifier, hybrid_predict, train_classifier
from sml.normalize import normalize, split_sentences
from sml.patterns import mine_phrases
from sml.plots import (
    plot_assertion,
    plot_clusters,
    plot_expansion,
    plot_extraction,
    plot_frequency,
    plot_graph,
    plot_heatmap,
    plot_lengths,
)

MODEL_VERSION = "v1"


def _json_ready(value):
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, float):
        return round(value, 6)
    if hasattr(value, "item"):
        return value.item()
    return value


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(_json_ready(payload), indent=2))


def _table(frame: pd.DataFrame, rows: int = 12) -> str:
    if frame.empty:
        return "<p>No rows.</p>"
    show = frame.head(rows).copy()
    for column in show.columns:
        if pd.api.types.is_float_dtype(show[column]):
            show[column] = show[column].map(lambda value: "" if pd.isna(value) else f"{value:.3f}")
    return show.to_html(index=False, escape=True)


def _groups(mapping: dict[str, str]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for name, label in mapping.items():
        grouped[label].append(name)
    return dict(grouped)


def _cache_key(cfg: Config, lexicon_path: Path) -> dict[str, object]:
    digest = hashlib.sha256(lexicon_path.read_bytes()).hexdigest()[:12]
    return {
        "version": MODEL_VERSION,
        "seed": cfg.seed,
        "train_sample": cfg.train_sample,
        "val_sample": cfg.val_sample,
        "min_positives": cfg.ml_min_positives,
        "max_features": cfg.ml_max_features,
        "max_sentences": cfg.ml_max_sentences,
        "negative_ratio": cfg.negative_ratio,
        "lexicon": digest,
    }


def _load_or_train(
    kind: str,
    cfg: Config,
    key: dict[str, object],
    train_texts: list[str],
    train_labels: list[set[str]],
    val_texts: list[str],
    val_labels: list[set[str]],
) -> SymptomClassifier | None:
    directory = cfg.results_dir / "models"
    directory.mkdir(parents=True, exist_ok=True)
    model_path = directory / f"{kind}.joblib"
    meta_path = directory / f"{kind}.json"
    if model_path.exists() and meta_path.exists():
        saved = json.loads(meta_path.read_text())
        if saved == key:
            print(f"[ml] reusing cached {kind}")
            return joblib.load(model_path)
    print(f"[ml] training {kind}")
    model = train_classifier(
        train_texts,
        train_labels,
        val_texts,
        val_labels,
        kind=kind,
        min_positives=cfg.ml_min_positives,
        max_features=cfg.ml_max_features,
        negative_ratio=cfg.negative_ratio,
        max_sentences=cfg.ml_max_sentences,
        seed=cfg.seed,
    )
    if model is None:
        print(f"[ml] {kind} was not trained (not enough labels)")
        return None
    joblib.dump(model, model_path)
    meta_path.write_text(json.dumps(key, indent=2))
    print(f"[ml] {kind} silver-validation F1={model.silver_f1:.3f} threshold={model.threshold:.3f} labels={len(model.labels)}")
    return model


def _predict_dictionary(texts: list[str], lexicon: Lexicon, window: int, mode: str) -> list[set[str]]:
    predictions = []
    for text in texts:
        _, mentions = analyze_text(text, lexicon, window)
        predictions.append(symptom_set(mentions, mode))
    return predictions


def _categorize(kind: str, sentence: str, symptom: str, lexicon: Lexicon) -> str:
    normalized = normalize(sentence)
    if kind == "fn":
        synonyms = lexicon.frame.loc[lexicon.frame["canonical"] == symptom, "synonym"]
        if not any(synonym in normalized for synonym in synonyms):
            return "surface_not_in_lexicon"
        return "affirmed_mention_missed"
    padded = f" {normalized} "
    cues = (" no ", " not ", " without ", " denies ", " denied ", " history of ", " possible ", " likely ", " my mother ", " my father ")
    if any(cue in padded for cue in cues):
        return "assertion_context"
    return "extra_mention"


def _evaluate(
    gold_frame: pd.DataFrame,
    lexicon: Lexicon,
    cfg: Config,
    svm: SymptomClassifier | None,
    logreg: SymptomClassifier | None,
) -> tuple[list[dict[str, object]], pd.DataFrame]:
    texts = gold_frame["sentence"].astype(str).tolist()
    gold_sets: list[set[str]] = []
    for value in gold_frame["symptoms"].fillna(""):
        gold_sets.append({part.strip() for part in str(value).split("|") if part.strip()})
    systems: list[tuple[str, list[set[str]]]] = [
        ("lexicon", _predict_dictionary(texts, lexicon, cfg.negation_window, "lexicon")),
        ("context", _predict_dictionary(texts, lexicon, cfg.negation_window, "context")),
        ("triggered", _predict_dictionary(texts, lexicon, cfg.negation_window, "triggered")),
    ]
    context_sets = systems[1][1]
    if logreg is not None:
        systems.append(("logreg", logreg.predict(texts)))
    if svm is not None:
        systems.append(("svm", svm.predict(texts)))
        systems.append(("hybrid_svm", hybrid_predict(svm, texts, context_sets)))
    rows: list[dict[str, object]] = []
    error_rows: list[dict[str, str]] = []
    best_name = ""
    best_f1 = -1.0
    best_pred: list[set[str]] = []
    for name, predicted in systems:
        scores = prf(gold_sets, predicted)
        label_rows = per_symptom(gold_sets, predicted)
        interval = bootstrap_f1(gold_sets, predicted, cfg.bootstrap_samples, cfg.seed)
        scores.update(
            {
                "model": name,
                "macro_f1": macro_f1(label_rows),
                "f1_ci_low": interval["low"],
                "f1_ci_high": interval["high"],
            }
        )
        rows.append(scores)
        if scores["f1"] > best_f1:
            best_f1 = float(scores["f1"])
            best_name = name
            best_pred = predicted
    for sentence, truth, guess in zip(texts, gold_sets, best_pred, strict=True):
        for symptom in sorted(guess - truth):
            error_rows.append(
                {
                    "model": best_name,
                    "type": "fp",
                    "symptom": symptom,
                    "category": _categorize("fp", sentence, symptom, lexicon),
                    "sentence": sentence,
                }
            )
        for symptom in sorted(truth - guess):
            error_rows.append(
                {
                    "model": best_name,
                    "type": "fn",
                    "symptom": symptom,
                    "category": _categorize("fn", sentence, symptom, lexicon),
                    "sentence": sentence,
                }
            )
    print("[eval] " + ", ".join(f"{row['model']} F1={row['f1']:.3f}" for row in rows))
    return rows, pd.DataFrame(error_rows)


def _relation_bundle(
    units: list[set[str]],
    cfg: Config,
    lexicon: Lexicon,
    min_cooccur: int,
    ks: list[int],
) -> dict[str, object]:
    support = symptom_support(units)
    pairs = association_table(units, min_pair=1)
    vocabulary = [name for name, count in support.items() if count >= cfg.min_df]
    graph = build_graph(pairs, vocabulary, min_cooccur, cfg.npmi_min, cfg.p_value_max)
    clusters = cluster_graph(graph, cfg.seed)
    system_scores = external_agreement(clusters, lexicon.system)
    syndrome_scores = external_agreement(clusters, lexicon.syndrome)
    usable = pairs[pairs["n_ij"] >= min_cooccur].copy() if not pairs.empty else pairs
    expansion, chance, trials = leave_one_out(
        usable, _groups(lexicon.system), vocabulary, graph, ks
    )
    syndrome_expansion, syndrome_chance, _ = leave_one_out(
        usable, _groups(lexicon.syndrome), vocabulary, graph, ks
    )
    return {
        "support": support,
        "pairs": pairs,
        "graph": graph,
        "clusters": clusters,
        "system_agreement": system_scores,
        "syndrome_agreement": syndrome_scores,
        "expansion": expansion,
        "expansion_summary": summarize_expansion(expansion, ks),
        "chance": chance,
        "syndrome_expansion_summary": summarize_expansion(syndrome_expansion, ks),
        "syndrome_chance": syndrome_chance,
        "trials": trials,
        "vocabulary": vocabulary,
    }


def _edge_jaccard(left: nx.Graph, right: nx.Graph, limit: int = 40) -> float:
    def top(graph: nx.Graph) -> set[frozenset[str]]:
        ranked = sorted(graph.edges(data=True), key=lambda item: -float(item[2].get("weight", 0)))
        return {frozenset((u, v)) for u, v, _ in ranked[:limit]}

    a = top(left)
    b = top(right)
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def run(cfg: Config, skip_ml: bool = False) -> dict[str, object]:
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    tables = cfg.results_dir / "tables"
    figures = cfg.results_dir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    documents = load_documents(cfg)
    lexicon = Lexicon.load(cfg.lexicon_path)
    print(f"[lexicon] {len(lexicon.system)} symptoms, {len(lexicon.lookup)} surface forms")

    sentence_text: list[str] = []
    sentence_split: list[str] = []
    silver: list[set[str]] = []
    doc_units: list[set[str]] = []
    sent_units: list[set[str]] = []
    mention_rows: list[dict[str, object]] = []

    for record in tqdm(documents.itertuples(index=False), total=len(documents), desc="extract"):
        normalized = normalize(record.patient_message)
        doc_affirmed: set[str] = set()
        for sentence in split_sentences(normalized):
            mentions = extract_normalized(sentence, lexicon, cfg.negation_window)
            affirmed = symptom_set(mentions, "context")
            doc_affirmed |= affirmed
            sentence_text.append(sentence)
            sentence_split.append(record.split)
            silver.append(affirmed)
            sent_units.append(affirmed)
            for mention in mentions:
                mention_rows.append(
                    {
                        "doc_id": record.doc_id,
                        "split": record.split,
                        "status": mention.status,
                        "canonical": mention.canonical,
                        "surface": mention.surface,
                        "triggered": mention.triggered,
                        "sentence": sentence[:400],
                    }
                )
        doc_units.append(doc_affirmed)

    mentions = pd.DataFrame(mention_rows)
    mentions.to_csv(tables / "mentions.csv", index=False)
    status_counts = mentions["status"].value_counts().to_dict() if not mentions.empty else {}
    affirmed = mentions[mentions["status"] == "affirmed"] if not mentions.empty else mentions
    doc_frequency = (
        affirmed.groupby("canonical")["doc_id"].nunique().sort_values(ascending=False)
        if not affirmed.empty
        else pd.Series(dtype=int)
    )
    doc_frequency.rename("dialogues").reset_index().to_csv(tables / "symptom_frequency.csv", index=False)

    patient_relations = _relation_bundle(
        doc_units, cfg, lexicon, cfg.min_cooccur_doc, cfg.expansion_k
    )
    sentence_relations = _relation_bundle(
        sent_units, cfg, lexicon, cfg.min_cooccur_sent, cfg.expansion_k
    )

    combined_units: list[set[str]] = []
    for record in tqdm(documents.itertuples(index=False), total=len(documents), desc="doctor+patient"):
        both = normalize(f"{record.patient_message}. {record.doctor_response}")
        found = extract_normalized(both, lexicon, cfg.negation_window)
        combined_units.append(symptom_set(found, "context"))
    combined = _relation_bundle(combined_units, cfg, lexicon, cfg.min_cooccur_doc, cfg.expansion_k)
    edge_overlap = _edge_jaccard(patient_relations["graph"], combined["graph"])  # type: ignore[arg-type]

    patient_relations["pairs"].to_csv(tables / "association_document.csv", index=False)  # type: ignore[union-attr]
    sentence_relations["pairs"].to_csv(tables / "association_sentence.csv", index=False)  # type: ignore[union-attr]

    known = set(lexicon.lookup)
    train_text_for_patterns = [
        text for text, split in zip(sentence_text, sentence_split, strict=True) if split == "train"
    ]
    pattern_rows = mine_phrases(train_text_for_patterns, known, min_count=5)
    patterns = pd.DataFrame(pattern_rows)
    patterns.to_csv(tables / "induced_phrases.csv", index=False)
    pattern_precision = None
    if cfg.pattern_judgments_path.exists() and not patterns.empty:
        judgments = pd.read_csv(cfg.pattern_judgments_path)
        merged = patterns.merge(judgments, on="phrase", how="inner")
        if not merged.empty and "correct" in merged.columns:
            pattern_precision = float(merged["correct"].mean())

    key = _cache_key(cfg, cfg.lexicon_path)
    svm = logreg = None
    if not skip_ml:
        train_texts = [text for text, split in zip(sentence_text, sentence_split, strict=True) if split == "train"]
        train_labels = [labels for labels, split in zip(silver, sentence_split, strict=True) if split == "train"]
        val_texts = [text for text, split in zip(sentence_text, sentence_split, strict=True) if split == "val"]
        val_labels = [labels for labels, split in zip(silver, sentence_split, strict=True) if split == "val"]
        svm = _load_or_train("svm", cfg, key, train_texts, train_labels, val_texts, val_labels)
        logreg = _load_or_train("logreg", cfg, key, train_texts, train_labels, val_texts, val_labels)

    extraction_rows: list[dict[str, object]] = []
    errors = pd.DataFrame()
    if cfg.gold_path.exists():
        gold = pd.read_csv(cfg.gold_path)
        if len(gold) > 0 and "sentence" in gold.columns and "symptoms" in gold.columns:
            extraction_rows, errors = _evaluate(gold, lexicon, cfg, svm, logreg)
            pd.DataFrame(extraction_rows).to_csv(tables / "extraction_metrics.csv", index=False)
            errors.to_csv(tables / "errors.csv", index=False)
            texts = gold["sentence"].astype(str).tolist()
            gold_sets = [
                {part.strip() for part in str(value).split("|") if part.strip()}
                for value in gold["symptoms"].fillna("")
            ]
            context_pred = _predict_dictionary(texts, lexicon, cfg.negation_window, "context")
            pd.DataFrame(per_symptom(gold_sets, context_pred)).to_csv(
                tables / "per_symptom_context.csv", index=False
            )
        else:
            print("[eval] gold file is empty or missing columns; skipping extraction metrics")
    else:
        print(f"[eval] no gold file at {cfg.gold_path}; extraction metrics will be skipped")

    cluster_rows = []
    for record in patient_relations["clusters"]:  # type: ignore[index]
        cluster_rows.append(
            {
                "cluster": record["cluster"],
                "size": record["size"],
                "modularity": record["modularity"],
                "symptoms": " | ".join(record["symptoms"]),  # type: ignore[arg-type]
            }
        )
    pd.DataFrame(cluster_rows).to_csv(tables / "clusters.csv", index=False)
    pd.DataFrame(patient_relations["expansion_summary"]).to_csv(tables / "expansion_document.csv", index=False)  # type: ignore[arg-type]
    pd.DataFrame(sentence_relations["expansion_summary"]).to_csv(tables / "expansion_sentence.csv", index=False)  # type: ignore[arg-type]

    graph: nx.Graph = patient_relations["graph"]  # type: ignore[assignment]
    cluster_of = {}
    for record in patient_relations["clusters"]:  # type: ignore[index]
        for symptom in record["symptoms"]:  # type: ignore[index]
            cluster_of[symptom] = record["cluster"]
    support: Counter[str] = patient_relations["support"]  # type: ignore[assignment]
    graph_payload = {
        "nodes": [
            {
                "id": node,
                "system": lexicon.system.get(node, ""),
                "syndrome": lexicon.syndrome.get(node, ""),
                "df": int(support.get(node, 0)),
                "cluster": cluster_of.get(node),
            }
            for node in graph.nodes
        ],
        "links": [
            {
                "source": left,
                "target": right,
                "npmi": float(data.get("weight", 0.0)),
                "jaccard": float(data.get("jaccard", 0.0)),
                "lift": float(data.get("lift", 0.0)),
                "n_ij": int(data.get("n_ij", 0)),
            }
            for left, right, data in graph.edges(data=True)
        ],
    }
    _write_json(cfg.results_dir / "graph.json", graph_payload)

    plot_lengths(documents["patient_message"].astype(str).str.split().str.len(), figures / "length_hist.png")
    if not doc_frequency.empty:
        plot_frequency(doc_frequency.head(cfg.top_n_plot), figures / "symptom_frequency.png")
    if status_counts:
        plot_assertion({str(key): int(value) for key, value in status_counts.items()}, figures / "assertion_mix.png")
    plot_extraction(extraction_rows, figures / "extraction_f1.png")
    plot_heatmap(patient_relations["pairs"], support, figures / "npmi_heatmap.png", top_n=min(16, cfg.top_n_plot))  # type: ignore[arg-type]
    plot_graph(graph, patient_relations["clusters"], figures / "symptom_graph.png")  # type: ignore[arg-type]
    plot_clusters(patient_relations["clusters"], figures / "cluster_sizes.png")  # type: ignore[arg-type]
    plot_expansion(
        {
            "document": patient_relations["expansion_summary"],  # type: ignore[dict-item]
            "sentence": sentence_relations["expansion_summary"],  # type: ignore[dict-item]
        },
        {},
        figures / "expansion_recall.png",
    )

    n_with_symptom = sum(bool(item) for item in doc_units)
    metrics: dict[str, object] = {
        "dataset": cfg.dataset_name,
        "dialogues": int(len(documents)),
        "train_dialogues": int((documents["split"] == "train").sum()),
        "val_dialogues": int((documents["split"] == "val").sum()),
        "patient_words_mean": float(documents["patient_message"].astype(str).str.split().str.len().mean()),
        "patient_words_median": float(documents["patient_message"].astype(str).str.split().str.len().median()),
        "sentences": len(sentence_text),
        "lexicon_symptoms": len(lexicon.system),
        "lexicon_surfaces": len(lexicon.lookup),
        "dialogues_with_symptom": n_with_symptom,
        "dialogues_with_symptom_rate": n_with_symptom / len(documents) if len(documents) else 0.0,
        "mean_symptoms_when_present": (
            sum(len(item) for item in doc_units if item) / n_with_symptom if n_with_symptom else 0.0
        ),
        "assertion_counts": {str(key): int(value) for key, value in status_counts.items()},
        "graph_nodes": graph.number_of_nodes(),
        "graph_edges": graph.number_of_edges(),
        "modularity": patient_relations["clusters"][0]["modularity"] if patient_relations["clusters"] else None,  # type: ignore[index]
        "system_agreement": patient_relations["system_agreement"],
        "syndrome_agreement": patient_relations["syndrome_agreement"],
        "expansion_document": patient_relations["expansion_summary"],
        "expansion_document_chance": patient_relations["chance"],
        "expansion_sentence": sentence_relations["expansion_summary"],
        "expansion_sentence_chance": sentence_relations["chance"],
        "expansion_syndrome": patient_relations["syndrome_expansion_summary"],
        "expansion_syndrome_chance": patient_relations["syndrome_chance"],
        "patient_vs_combined_edge_jaccard": edge_overlap,
        "combined_expansion": combined["expansion_summary"],
        "extraction": extraction_rows,
        "pattern_count": int(len(patterns)),
        "pattern_precision": pattern_precision,
        "top_symptoms": [{ "symptom": str(name), "dialogues": int(count)} for name, count in doc_frequency.head(15).items()],
        "ml": {
            "svm_labels": None if svm is None else svm.labels,
            "svm_threshold": None if svm is None else svm.threshold,
            "svm_silver_f1": None if svm is None else svm.silver_f1,
            "logreg_threshold": None if logreg is None else logreg.threshold,
            "logreg_silver_f1": None if logreg is None else logreg.silver_f1,
            "logreg_labels": None if logreg is None else len(logreg.labels),
        },
    }
    _write_json(cfg.results_dir / "metrics.json", metrics)
    _write_summary(cfg.results_dir / "SUMMARY.md", metrics, patient_relations["clusters"])  # type: ignore[arg-type]
    _write_dashboard_page(cfg.results_dir / "dashboard.html", metrics, patterns, pd.DataFrame(cluster_rows))
    print(f"[done] metrics -> {cfg.results_dir / 'metrics.json'}")
    return metrics


def _write_summary(path: Path, metrics: dict[str, object], clusters: list[dict[str, object]]) -> None:
    lines = [
        "# Automatic results summary",
        "",
        f"- Dialogues: {metrics['dialogues']} (train {metrics['train_dialogues']}, val {metrics['val_dialogues']})",
        f"- Mean / median patient-message words: {metrics['patient_words_mean']:.1f} / {metrics['patient_words_median']:.1f}",
        f"- Sentences: {metrics['sentences']}",
        f"- Dialogues with at least one affirmed symptom: {metrics['dialogues_with_symptom']} ({metrics['dialogues_with_symptom_rate']:.1%})",
        f"- Mean affirmed symptoms when at least one is present: {metrics['mean_symptoms_when_present']:.2f}",
        f"- Graph: {metrics['graph_nodes']} nodes, {metrics['graph_edges']} edges, modularity {metrics['modularity']}",
        f"- System agreement: {metrics['system_agreement']}",
        f"- Syndrome agreement: {metrics['syndrome_agreement']}",
        f"- Top-40 edge Jaccard, patient-only vs patient+doctor: {metrics['patient_vs_combined_edge_jaccard']:.3f}",
        f"- Induced phrases: {metrics['pattern_count']}; judged precision: {metrics['pattern_precision']}",
        "",
        "## Extraction",
        "",
    ]
    for row in metrics["extraction"]:  # type: ignore[index]
        lines.append(
            f"- {row['model']}: P={row['precision']:.3f} R={row['recall']:.3f} F1={row['f1']:.3f} "
            f"(95% bootstrap CI {row['f1_ci_low']:.3f}-{row['f1_ci_high']:.3f}), "
            f"macro F1={row['macro_f1']:.3f}, exact={row['exact_match']:.3f}"
        )
    lines.extend(["", "## Document-level expansion", ""])
    for row in metrics["expansion_document"]:  # type: ignore[index]
        lines.append(
            f"- {row['method']}: recall@5={row['recall@5']:.3f} recall@10={row['recall@10']:.3f} MRR={row['mrr']:.3f}"
        )
    lines.append(f"- chance: {metrics['expansion_document_chance']}")
    lines.extend(["", "## Sentence-level expansion", ""])
    for row in metrics["expansion_sentence"]:  # type: ignore[index]
        lines.append(
            f"- {row['method']}: recall@5={row['recall@5']:.3f} recall@10={row['recall@10']:.3f} MRR={row['mrr']:.3f}"
        )
    lines.append(f"- chance: {metrics['expansion_sentence_chance']}")
    lines.extend(["", "## Clusters", ""])
    for record in clusters:
        lines.append(f"- C{record['cluster']} (n={record['size']}): {', '.join(record['symptoms'])}")  # type: ignore[arg-type]
    path.write_text("\n".join(lines) + "\n")


def _write_dashboard_page(
    path: Path,
    metrics: dict[str, object],
    patterns: pd.DataFrame,
    clusters: pd.DataFrame,
) -> None:
    extraction = pd.DataFrame(metrics["extraction"]) if metrics["extraction"] else pd.DataFrame()
    expansion = pd.DataFrame(metrics["expansion_document"]) if metrics["expansion_document"] else pd.DataFrame()
    symptoms = pd.DataFrame(metrics["top_symptoms"])
    sections = [
        (
            "Data",
            "<p class='note'>OpenMed/MedDialog patient messages. "
            f"{metrics['dialogues']} seeded dialogues. "
            f"{metrics['dialogues_with_symptom_rate']:.1%} contain at least one affirmed symptom.</p>"
            "<img src='figures/length_hist.png' alt='Message lengths'/>"
            "<img src='figures/symptom_frequency.png' alt='Symptom frequency'/>"
            + _table(symptoms, 15),
        ),
        (
            "Assertion",
            "<img src='figures/assertion_mix.png' alt='Assertion statuses'/>",
        ),
        (
            "Extraction",
            "<img src='figures/extraction_f1.png' alt='Extraction scores'/>" + _table(extraction, 10),
        ),
        (
            "Relationships",
            "<img src='figures/npmi_heatmap.png' alt='NPMI heatmap'/>"
            "<img src='figures/symptom_graph.png' alt='Symptom graph'/>"
            "<img src='figures/cluster_sizes.png' alt='Cluster sizes'/>"
            + _table(clusters, 20),
        ),
        (
            "Symptom expansion",
            "<p class='note'>Leave-one-out retrieval of a held-out symptom from the other symptoms in the same body system.</p>"
            "<img src='figures/expansion_recall.png' alt='Expansion recall'/>"
            + _table(expansion, 10),
        ),
        (
            "Phrases induced from triggers",
            _table(patterns, 20) if not patterns.empty else "<p>No phrases passed the frequency filter.</p>",
        ),
    ]
    write_dashboard(path, "Symptom graph project", sections)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the MedDialog symptom pipeline")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--skip-ml", action="store_true")
    args = parser.parse_args()
    config_path = args.config
    if config_path is not None and not config_path.is_absolute():
        config_path = ROOT / config_path
    cfg = Config.load(config_path)
    run(cfg, skip_ml=args.skip_ml)


if __name__ == "__main__":
    main()
