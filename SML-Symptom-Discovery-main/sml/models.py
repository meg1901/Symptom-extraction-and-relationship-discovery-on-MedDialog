"""Distantly supervised classical classifiers for symptom extraction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC

from sml.metrics import prf
from sml.normalize import normalize


def select_labels(label_sets: list[set[str]], min_positives: int) -> list[str]:
    support: dict[str, int] = {}
    for labels in label_sets:
        for label in labels:
            support[label] = support.get(label, 0) + 1
    return sorted(label for label, count in support.items() if count >= min_positives)


def _sample_indices(
    label_sets: list[set[str]],
    label_space: set[str],
    negative_ratio: float,
    max_sentences: int,
    seed: int,
) -> np.ndarray:
    positive = [index for index, labels in enumerate(label_sets) if labels & label_space]
    negative = [index for index, labels in enumerate(label_sets) if not (labels & label_space)]
    rng = np.random.default_rng(seed)
    if len(positive) > max_sentences:
        positive = list(rng.choice(positive, size=max_sentences, replace=False))
        return np.array(positive, dtype=int)
    negative_cap = min(len(negative), int(len(positive) * negative_ratio), max_sentences - len(positive))
    chosen_negative = (
        list(rng.choice(negative, size=negative_cap, replace=False)) if negative_cap > 0 else []
    )
    return np.array(positive + chosen_negative, dtype=int)


def _matrix(label_sets: list[set[str]], labels: list[str]) -> np.ndarray:
    index = {label: column for column, label in enumerate(labels)}
    matrix = np.zeros((len(label_sets), len(labels)), dtype=np.int8)
    for row, item in enumerate(label_sets):
        for label in item:
            column = index.get(label)
            if column is not None:
                matrix[row, column] = 1
    return matrix


def _scores(classifier: OneVsRestClassifier, matrix: np.ndarray, kind: str) -> np.ndarray:
    if kind == "logreg":
        values = classifier.predict_proba(matrix)
        if isinstance(values, list):
            values = np.column_stack(values)
    else:
        values = classifier.decision_function(matrix)
    values = np.asarray(values)
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    return values


def _best_threshold(
    scores: np.ndarray,
    truth: np.ndarray,
    kind: str,
) -> tuple[float, float]:
    if kind == "logreg":
        grid = np.linspace(0.25, 0.75, 11)
    else:
        grid = np.linspace(-0.5, 0.5, 11)
    best_threshold = float(grid[0])
    best_f1 = -1.0
    for threshold in grid:
        predicted_sets = []
        truth_sets = []
        labels = list(range(truth.shape[1]))
        for row in range(scores.shape[0]):
            predicted_sets.append({labels[column] for column in np.flatnonzero(scores[row] >= threshold)})
            truth_sets.append({labels[column] for column in np.flatnonzero(truth[row] == 1)})
        score = prf(truth_sets, predicted_sets)["f1"]
        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)
    return best_threshold, best_f1


@dataclass
class SymptomClassifier:
    kind: str
    labels: list[str]
    threshold: float
    vectorizer: TfidfVectorizer
    classifier: OneVsRestClassifier
    silver_f1: float

    def predict(self, texts: list[str]) -> list[set[str]]:
        if not texts:
            return []
        normalized = [normalize(text) for text in texts]
        matrix = self.vectorizer.transform(normalized)
        scores = _scores(self.classifier, matrix, self.kind)
        predictions: list[set[str]] = []
        for row in scores:
            chosen = {
                self.labels[column]
                for column in np.flatnonzero(row >= self.threshold)
            }
            predictions.append(chosen)
        return predictions


def train_classifier(
    texts: list[str],
    label_sets: list[set[str]],
    val_texts: list[str],
    val_labels: list[set[str]],
    kind: str,
    min_positives: int,
    max_features: int,
    negative_ratio: float,
    max_sentences: int,
    seed: int,
) -> SymptomClassifier | None:
    labels = select_labels(label_sets, min_positives)
    if len(labels) < 2:
        return None
    label_space = set(labels)
    indices = _sample_indices(label_sets, label_space, negative_ratio, max_sentences, seed)
    train_texts = [texts[index] for index in indices]
    train_labels = [label_sets[index] for index in indices]
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.95,
        max_features=max_features,
        sublinear_tf=True,
    )
    features = vectorizer.fit_transform(train_texts)
    truth = _matrix(train_labels, labels)
    # Drop labels that the subsample no longer contains.
    keep = [
        column
        for column in range(truth.shape[1])
        if 2 <= int(truth[:, column].sum()) < len(truth)
    ]
    if len(keep) < 2:
        return None
    labels = [labels[column] for column in keep]
    truth = truth[:, keep]
    if kind == "logreg":
        estimator = LogisticRegression(
            class_weight="balanced",
            solver="liblinear",
            max_iter=300,
            random_state=seed,
        )
    elif kind == "svm":
        estimator = LinearSVC(
            class_weight="balanced",
            dual=bool(features.shape[0] < features.shape[1]),
            max_iter=2500,
            random_state=seed,
            tol=1e-3,
        )
    else:
        raise ValueError(kind)
    classifier = OneVsRestClassifier(estimator, n_jobs=1)
    classifier.fit(features, truth)

    cap = min(len(val_texts), 6000)
    val_features = vectorizer.transform(val_texts[:cap])
    val_truth = _matrix(val_labels[:cap], labels)
    threshold, silver_f1 = _best_threshold(_scores(classifier, val_features, kind), val_truth, kind)
    return SymptomClassifier(
        kind=kind,
        labels=labels,
        threshold=threshold,
        vectorizer=vectorizer,
        classifier=classifier,
        silver_f1=silver_f1,
    )


def hybrid_predict(
    model: SymptomClassifier,
    texts: list[str],
    dictionary_sets: list[set[str]],
) -> list[set[str]]:
    """Use the classifier for frequent symptoms and the dictionary for the rest."""
    predicted = model.predict(texts)
    space = set(model.labels)
    combined: list[set[str]] = []
    for model_set, dictionary_set in zip(predicted, dictionary_sets, strict=True):
        combined.append((model_set & space) | (dictionary_set - space))
    return combined
