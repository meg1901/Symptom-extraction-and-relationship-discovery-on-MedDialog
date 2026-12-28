"""Mine symptom-like phrases that follow experience triggers.

This is a small version of the lexico-syntactic expansion idea in Gupta et al.
(2014): seed the triggers on phrases patients actually use, then count the
text that follows. Phrases already in the lexicon are not reported.
"""

from __future__ import annotations

import re
from collections import Counter

TRIGGER = re.compile(
    r"\b(?:i have|i have had|i am having|experiencing|suffering from|"
    r"complaining of|complain of|symptoms include|woke up with|started with|"
    r"dealing with|presents with)\s+([a-z][a-z\s]{1,60})"
)
CUT = {
    "and", "but", "or", "for", "since", "which", "that", "when", "because",
    "after", "before", "while", "with", "over", "into", "from", "about",
    "this", "these", "it", "if", "so", "then", "as", "been", "not", "no",
    "never", "without",
}
TRAILING = {"a", "an", "the", "my", "of", "in", "on", "to", "at", "i", "me", "just"}
STOP = TRAILING | CUT | {
    "am", "is", "was", "be", "very", "really", "some", "any",
    "lot", "lots", "bit", "also", "still", "had", "have",
}
HEADS = {
    "pain", "pains", "ache", "aches", "rash", "rashes", "fever", "cough",
    "coughing", "nausea", "swelling", "lump", "bump", "bleeding", "blood",
    "itch", "itching", "dizzy", "dizziness", "breath", "breathing",
    "headache", "headaches", "diarrhea", "constipation", "fatigue", "anxiety",
    "period", "periods", "cyst", "cysts", "vomiting", "burning", "numbness",
    "tingling", "weakness", "discharge", "cramp", "cramps", "pressure",
    "tightness", "congestion", "thirst", "sweating", "chills", "vomit",
    "seizure", "seizures", "insomnia", "migraine", "migraines", "wheeze",
    "wheezing", "blister", "blisters", "sore", "soreness", "spasm", "spasms",
}


def mine_phrases(texts: list[str], known: set[str], min_count: int = 8, limit: int = 60) -> list[dict[str, object]]:
    counts: Counter[str] = Counter()
    for text in texts:
        for match in TRIGGER.finditer(text):
            tokens: list[str] = []
            for token in match.group(1).split():
                if token in CUT:
                    break
                tokens.append(token)
                if len(tokens) == 4:
                    break
            while tokens and tokens[0] in {
                "had", "have", "having", "got", "gotten", "was", "is", "am",
                "get", "getting", "a", "an", "the", "my", "some", "this",
                "severe", "bad", "really", "very", "been", "lot", "lots",
            }:
                tokens.pop(0)
            while tokens and tokens[-1] in TRAILING:
                tokens.pop()
            if not tokens or all(token in STOP for token in tokens):
                continue
            if not any(token in HEADS for token in tokens):
                continue
            phrase = " ".join(tokens)
            if phrase in known or len(phrase) < 4:
                continue
            counts[phrase] += 1
    rows = [
        {"phrase": phrase, "count": count}
        for phrase, count in counts.most_common(limit)
        if count >= min_count
    ]
    return rows
