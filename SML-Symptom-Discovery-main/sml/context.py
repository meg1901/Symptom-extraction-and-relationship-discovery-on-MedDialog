"""Assertion detection for symptom mentions.

Forward scope, in the style of NegEx (Chapman et al., 2001), marks tokens
after a cue until a contrastive conjunction or a fixed window ends.
Cues that sit inside a lexicon hit are ignored, so phrases such as
"no appetite" and "no sense of smell" stay intact.
Uncertainty is applied only when the hedge sits immediately before the mention,
so "the pain could be muscular" keeps the pain and hedges the cause.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

TOKEN = re.compile(r"[a-z0-9]+|[.!?;]")

PSEUDO = (
    ("not", "only"),
    ("not", "just"),
    ("not", "necessarily"),
    ("no", "increase"),
    ("no", "change"),
    ("no", "doubt"),
    ("not", "sure"),
    ("without", "any", "doubt"),
)

NEGATION = (
    ("negative", "for"),
    ("ruled", "out"),
    ("rules", "out"),
    ("rule", "out"),
    ("free", "of"),
    ("absence", "of"),
    ("denies",),
    ("denied",),
    ("denying",),
    ("deny",),
    ("without",),
    ("cannot",),
    ("never",),
    ("neither",),
    ("no",),
    ("not",),
    ("nor",),
)

HISTORICAL = (
    ("past", "history", "of"),
    ("history", "of"),
    ("previously", "had"),
    ("used", "to", "have"),
)

EXPERIENCER = (
    ("family", "history", "of"),
    ("family", "history"),
    ("my", "grandmother"),
    ("my", "grandfather"),
    ("my", "mother"),
    ("my", "father"),
    ("my", "parents"),
    ("my", "brother"),
    ("my", "sister"),
    ("my", "daughter"),
    ("my", "husband"),
    ("my", "child"),
    ("my", "wife"),
    ("my", "mom"),
    ("my", "dad"),
    ("my", "son"),
    ("my", "kid"),
)

POST_NEGATION = (("unlikely",), ("denied",))

UNCERTAINTY = (
    ("concern", "for"),
    ("question", "of"),
    ("not", "sure"),
    ("may", "have"),
    ("may", "be"),
    ("might", "have"),
    ("might", "be"),
    ("could", "have"),
    ("could", "be"),
    ("possible",),
    ("possibly",),
    ("maybe",),
    ("might",),
    ("suspect",),
    ("suspected",),
    ("likely",),
)

HYPOTHETICAL = (
    ("if", "you", "develop"),
    ("if", "you", "notice"),
    ("if", "you", "experience"),
    ("if", "you", "have"),
    ("if", "i", "had"),
    ("what", "if"),
    ("in", "case", "of"),
)

TERMINATORS = {".", "!", "?", ";", "but", "however", "except", "although", "though", "yet"}

TRIGGERS = {
    "have", "having", "had", "experiencing", "experience", "experienced",
    "suffering", "suffer", "feel", "feeling", "felt", "with", "developed",
    "developing", "noticed", "noticing", "complaining", "complain",
    "symptom", "symptoms", "started", "woke", "waking",
}

FORWARD_SPECS = (
    ("negation", NEGATION, 6),
    ("historical", HISTORICAL, 5),
    ("experiencer", EXPERIENCER, 8),
)


@dataclass
class Token:
    text: str
    start: int
    end: int


def tokenize(text: str) -> list[Token]:
    return [Token(match.group(), match.start(), match.end()) for match in TOKEN.finditer(text)]


def _match_longest(tokens: list[Token], index: int, cues: tuple[tuple[str, ...], ...]) -> int:
    best = 0
    remaining = len(tokens) - index
    for cue in cues:
        length = len(cue)
        if length <= best or length > remaining:
            continue
        if all(tokens[index + offset].text == piece for offset, piece in enumerate(cue)):
            best = length
    return best


def _inside(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(span_start <= start and end <= span_end for span_start, span_end in spans)


def forward_labels(
    tokens: list[Token],
    blocked: list[tuple[int, int]],
    negation_window: int,
) -> dict[int, set[str]]:
    """Label token indexes that fall in the scope of a forward cue."""
    specs = (
        ("negation", NEGATION, negation_window),
        ("historical", HISTORICAL, 5),
        ("experiencer", EXPERIENCER, 8),
    )
    labels: dict[int, set[str]] = defaultdict(set)
    index = 0
    count = len(tokens)
    while index < count:
        pseudo_len = _match_longest(tokens, index, PSEUDO)
        if pseudo_len and not _inside(tokens[index].start, tokens[index + pseudo_len - 1].end, blocked):
            index += pseudo_len
            continue
        for label, cues, window in specs:
            length = _match_longest(tokens, index, cues)
            if not length:
                continue
            cue_end = tokens[index + length - 1].end
            if _inside(tokens[index].start, cue_end, blocked):
                continue
            stop = min(count, index + length + window)
            cursor = index + length
            while cursor < stop and tokens[cursor].text not in TERMINATORS:
                cursor += 1
            for token_index in range(index + length, cursor):
                labels[token_index].add(label)
        index += 1
    return labels


def _region_start(tokens: list[Token], first: int, window: int) -> int:
    """Walk backward at most `window` tokens, and stop at a sentence boundary."""
    start = first
    seen = 0
    while start > 0 and seen < window:
        if tokens[start - 1].text in TERMINATORS:
            break
        start -= 1
        seen += 1
    return start


def _backward_hit(
    tokens: list[Token],
    mention_tokens: list[int],
    cues: tuple[tuple[str, ...], ...],
    window: int,
) -> bool:
    if not mention_tokens:
        return False
    first = min(mention_tokens)
    start = _region_start(tokens, first, window)
    index = start
    while index < first:
        length = _match_longest(tokens, index, cues)
        if length and index + length <= first:
            return True
        index += 1
    return False


def _post_negated(tokens: list[Token], mention_tokens: list[int]) -> bool:
    if not mention_tokens:
        return False
    cursor = max(mention_tokens) + 1
    stop = min(len(tokens), cursor + 3)
    index = cursor
    while index < stop:
        if tokens[index].text in TERMINATORS:
            return False
        if _match_longest(tokens, index, POST_NEGATION):
            return True
        index += 1
    return False


def overlapping_indexes(tokens: list[Token], start: int, end: int) -> list[int]:
    return [
        index
        for index, token in enumerate(tokens)
        if token.start < end and token.end > start
    ]


def assertion(
    tokens: list[Token],
    start: int,
    end: int,
    forward: dict[int, set[str]],
) -> str:
    indexes = overlapping_indexes(tokens, start, end)
    flags: set[str] = set()
    for index in indexes:
        flags.update(forward.get(index, ()))
    if _post_negated(tokens, indexes):
        flags.add("negation")
    if _backward_hit(tokens, indexes, UNCERTAINTY, 4):
        flags.add("uncertain")
    if _backward_hit(tokens, indexes, HYPOTHETICAL, 8):
        flags.add("uncertain")
    if "experiencer" in flags:
        return "other"
    if "historical" in flags:
        return "historical"
    if "negation" in flags:
        return "negated"
    if "uncertain" in flags:
        return "uncertain"
    return "affirmed"


def is_triggered(tokens: list[Token], start: int, end: int, window: int = 6) -> bool:
    indexes = overlapping_indexes(tokens, start, end)
    if not indexes:
        return False
    first = min(indexes)
    begin = _region_start(tokens, first, window)
    return any(tokens[index].text in TRIGGERS for index in range(begin, first))
