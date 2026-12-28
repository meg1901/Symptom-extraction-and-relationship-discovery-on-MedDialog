"""Precision, recall, F1, and bootstrap intervals for set-valued predictions."""

from __future__ import annotations

import numpy as np


def counts(gold: list[set[str]], predicted: list[set[str]]) -> tuple[int, int, int]:
    true_positive = false_positive = false_negative = 0
    for truth, guess in zip(gold, predicted, strict=True):
        true_positive += len(truth & guess)
        false_positive += len(guess - truth)
        false_negative += len(truth - guess)
    return true_positive, false_positive, false_negative


def prf(gold: list[set[str]], predicted: list[set[str]]) -> dict[str, float]:
    true_positive, false_positive, false_negative = counts(gold, predicted)
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    exact = (
        sum(truth == guess for truth, guess in zip(gold, predicted, strict=True)) / len(gold)
        if gold
        else 0.0
    )
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "exact_match": exact,
        "tp": true_positive,
        "fp": false_positive,
        "fn": false_negative,
        "n": len(gold),
    }


def per_symptom(
    gold: list[set[str]],
    predicted: list[set[str]],
) -> list[dict[str, float | str | int]]:
    labels = sorted(set().union(*gold, *predicted)) if gold else []
    rows: list[dict[str, float | str | int]] = []
    for label in labels:
        truth = [label in item for item in gold]
        guess = [label in item for item in predicted]
        true_positive = sum(t and g for t, g in zip(truth, guess, strict=True))
        false_positive = sum((not t) and g for t, g in zip(truth, guess, strict=True))
        false_negative = sum(t and (not g) for t, g in zip(truth, guess, strict=True))
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
        rows.append(
            {
                "symptom": label,
                "support": int(sum(truth)),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "tp": true_positive,
                "fp": false_positive,
                "fn": false_negative,
            }
        )
    return rows


def macro_f1(rows: list[dict[str, float | str | int]], min_support: int = 1) -> float:
    chosen = [row for row in rows if int(row["support"]) >= min_support]
    if not chosen:
        return 0.0
    return float(sum(float(row["f1"]) for row in chosen) / len(chosen))


def bootstrap_f1(
    gold: list[set[str]],
    predicted: list[set[str]],
    samples: int,
    seed: int,
) -> dict[str, float]:
    if not gold:
        return {"mean": 0.0, "low": 0.0, "high": 0.0}
    rng = np.random.default_rng(seed)
    size = len(gold)
    scores = np.empty(samples, dtype=float)
    for sample_index in range(samples):
        draw = rng.integers(0, size, size=size)
        resampled_gold = [gold[index] for index in draw]
        resampled_pred = [predicted[index] for index in draw]
        scores[sample_index] = prf(resampled_gold, resampled_pred)["f1"]
    return {
        "mean": float(scores.mean()),
        "low": float(np.percentile(scores, 2.5)),
        "high": float(np.percentile(scores, 97.5)),
    }
