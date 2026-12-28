"""Symptom mention detection."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from sml.context import assertion, forward_labels, is_triggered, tokenize
from sml.lexicon import Lexicon
from sml.normalize import normalize


@dataclass
class Mention:
    canonical: str
    start: int
    end: int
    surface: str
    status: str
    triggered: bool


def extract_normalized(text: str, lexicon: Lexicon, negation_window: int = 6) -> list[Mention]:
    """Extract mentions from text that has already been normalized."""
    if not text:
        return []
    matches = lexicon.find(text)
    blocked = [(start, end) for start, end, _, _ in matches]
    tokens = tokenize(text)
    scoped = forward_labels(tokens, blocked, negation_window)
    mentions: list[Mention] = []
    for start, end, surface, canonical in matches:
        mentions.append(
            Mention(
                canonical=canonical,
                start=start,
                end=end,
                surface=surface,
                status=assertion(tokens, start, end, scoped),
                triggered=is_triggered(tokens, start, end),
            )
        )
    return mentions


def analyze_text(text: str, lexicon: Lexicon, negation_window: int = 6) -> tuple[str, list[Mention]]:
    """Normalize raw text and extract mentions."""
    normalized = normalize(text)
    return normalized, extract_normalized(normalized, lexicon, negation_window)


def symptom_set(mentions: list[Mention], mode: str) -> set[str]:
    """Collapse mentions to a set of canonical symptoms.

    lexicon: every hit, including denied and historical ones.
    context: affirmed mentions only.
    triggered: affirmed mentions that follow an experience trigger.
    """
    grouped: dict[str, list[Mention]] = defaultdict(list)
    for mention in mentions:
        grouped[mention.canonical].append(mention)
    if mode == "lexicon":
        return set(grouped)
    chosen: set[str] = set()
    for name, group in grouped.items():
        if mode == "context" and any(item.status == "affirmed" for item in group):
            chosen.add(name)
        elif mode == "triggered" and any(
            item.status == "affirmed" and item.triggered for item in group
        ):
            chosen.add(name)
    if mode not in {"context", "triggered", "lexicon"}:
        raise ValueError(f"unknown extraction mode: {mode}")
    return chosen
