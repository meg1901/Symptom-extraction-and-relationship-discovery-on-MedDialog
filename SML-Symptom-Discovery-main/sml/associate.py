"""Co-occurrence and association measures between symptoms."""

from __future__ import annotations

import math
from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency


def _safe_npmi(nij: int, ni: int, nj: int, total: int) -> float:
    if nij <= 0 or ni <= 0 or nj <= 0 or total <= 0:
        return 0.0
    pij = nij / total
    pi = ni / total
    pj = nj / total
    if pij >= 1.0:
        return 1.0
    pmi = math.log(pij / (pi * pj))
    denominator = -math.log(pij)
    if denominator == 0:
        return 0.0
    return pmi / denominator


def association_table(units: list[set[str]], min_pair: int = 1) -> pd.DataFrame:
    """Build pairwise association statistics.

    `units` is one set per document or per sentence. Empty sets still count
    toward the denominator so that frequent symptoms are not treated as rare.
    """
    document_frequency: Counter[str] = Counter()
    pair_frequency: Counter[tuple[str, str]] = Counter()
    total = len(units)
    for symptoms in units:
        ordered = sorted(symptoms)
        for symptom in ordered:
            document_frequency[symptom] += 1
        for left, right in combinations(ordered, 2):
            pair_frequency[(left, right)] += 1

    rows: list[dict[str, float | int | str]] = []
    for (left, right), nij in pair_frequency.items():
        if nij < min_pair:
            continue
        ni = document_frequency[left]
        nj = document_frequency[right]
        pij = nij / total if total else 0.0
        pi = ni / total if total else 0.0
        pj = nj / total if total else 0.0
        table = np.array(
            [
                [nij, ni - nij],
                [nj - nij, total - ni - nj + nij],
            ],
            dtype=float,
        )
        chi2 = float("nan")
        p_value = float("nan")
        if total > 0 and (table >= 0).all() and (table.sum(axis=1) > 0).all() and (table.sum(axis=0) > 0).all():
            chi2_stat, p_stat, _, _ = chi2_contingency(table, correction=False)
            chi2 = float(chi2_stat)
            p_value = float(p_stat)
        rows.append(
            {
                "a": left,
                "b": right,
                "n_i": ni,
                "n_j": nj,
                "n_ij": nij,
                "n_units": total,
                "pmi": math.log(pij / (pi * pj)) if pij > 0 and pi > 0 and pj > 0 else 0.0,
                "npmi": _safe_npmi(nij, ni, nj, total),
                "lift": (pij / (pi * pj)) if pi > 0 and pj > 0 else 0.0,
                "jaccard": nij / (ni + nj - nij) if (ni + nj - nij) else 0.0,
                "chi2": chi2,
                "p_value": p_value,
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "a", "b", "n_i", "n_j", "n_ij", "n_units",
                "pmi", "npmi", "lift", "jaccard", "chi2", "p_value",
            ]
        )
    return frame.sort_values(["npmi", "n_ij"], ascending=[False, False]).reset_index(drop=True)


def symptom_support(units: list[set[str]]) -> Counter[str]:
    support: Counter[str] = Counter()
    for symptoms in units:
        support.update(symptoms)
    return support
