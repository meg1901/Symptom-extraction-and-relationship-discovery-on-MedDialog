"""Text normalization and symptom-shaped rewrites.

Rewrites such as "pain in my left knee" -> "knee pain" let the lexicon
match paraphrases without treating the bare word "pain" as a symptom.
"""

from __future__ import annotations

import re

_CONTRACTIONS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bcan't\b"), "cannot"),
    (re.compile(r"\bwon't\b"), "will not"),
    (re.compile(r"\bdon't\b"), "do not"),
    (re.compile(r"\bdoesn't\b"), "does not"),
    (re.compile(r"\bdidn't\b"), "did not"),
    (re.compile(r"\bisn't\b"), "is not"),
    (re.compile(r"\baren't\b"), "are not"),
    (re.compile(r"\bwasn't\b"), "was not"),
    (re.compile(r"\bweren't\b"), "were not"),
    (re.compile(r"\bhaven't\b"), "have not"),
    (re.compile(r"\bhasn't\b"), "has not"),
    (re.compile(r"\bhadn't\b"), "had not"),
    (re.compile(r"\bi'm\b"), "i am"),
    (re.compile(r"\bi've\b"), "i have"),
    (re.compile(r"\bi'll\b"), "i will"),
    (re.compile(r"\bi'd\b"), "i would"),
    (re.compile(r"\bit's\b"), "it is"),
    (re.compile(r"\bthat's\b"), "that is"),
    (re.compile(r"\bthere's\b"), "there is"),
    (re.compile(r"\bthey're\b"), "they are"),
    (re.compile(r"\bwe're\b"), "we are"),
    (re.compile(r"\bwhat's\b"), "what is"),
]

_ABBREVIATIONS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bs\.?o\.?b\.?\b"), "shortness of breath"),
    (re.compile(r"\bn/v\b"), "nausea and vomiting"),
    (re.compile(r"\bf/c\b"), "fever and chills"),
]

_BODIES = [
    "lower back", "upper back", "stomach", "abdomen", "abdominal", "belly",
    "tummy", "chest", "head", "neck", "knee", "shoulder", "throat", "ear",
    "eye", "eyes", "pelvis", "pelvic", "joint", "joints", "muscle", "muscles",
    "leg", "legs", "arm", "arms", "back", "jaw", "sinus", "sinuses",     "foot",
    "feet", "hand", "hands", "hip", "hips", "ankle", "ankles", "elbow",
    "wrist", "wrists", "testis", "testicle", "testes", "heel", "gum",
    "gums", "tooth", "teeth", "rib", "ribs",
]
_BODY_ALT = "|".join(re.escape(body) for body in sorted(_BODIES, key=len, reverse=True))
_DET = r"(?:(?:the|my|his|her|left|right|both|a|an)\s+){0,3}"
_FILLER = (
    r"(?:(?:the|my|his|her|left|right|both|middle|of|a|an|side|upper|lower|"
    r"severe|bad|sharp|dull|this|that|very|really|inner|outer|front|whole|entire)\s+){0,6}?"
)

_SINGULAR = {
    "eyes": "eye",
    "joints": "joint",
    "muscles": "muscle",
    "sinuses": "sinus",
    "legs": "leg",
    "arms": "arm",
    "feet": "foot",
    "hands": "hand",
    "hips": "hip",
    "ankles": "ankle",
    "wrists": "wrist",
    "testes": "testicle",
    "testis": "testicle",
    "gums": "gum",
    "teeth": "tooth",
    "ribs": "rib",
    "abdomen": "abdominal",
    "belly": "stomach",
    "tummy": "stomach",
    "pelvis": "pelvic",
}


def _body_pain(match: re.Match[str]) -> str:
    body = _SINGULAR.get(match.group(1), match.group(1))
    return f"{body} pain"


_PAIN_REWRITES: list[tuple[re.Pattern[str], object]] = [
    (re.compile(rf"\bpain\s+(?:in|on|around|at)\s+{_FILLER}({_BODY_ALT})\b"), _body_pain),
    (re.compile(rf"\b{_DET}({_BODY_ALT})\s+hurts\b"), _body_pain),
    (re.compile(rf"\b{_DET}({_BODY_ALT})\s+is\s+hurting\b"), _body_pain),
    (re.compile(rf"\bpainful\s+{_DET}({_BODY_ALT})\b"), _body_pain),
    (re.compile(rf"\baching\s+{_DET}({_BODY_ALT})\b"), _body_pain),
    (re.compile(rf"\bsore\s+{_DET}({_BODY_ALT})\b"), _body_pain),
]


def normalize(text: str) -> str:
    """Return a lowercase string safe to match against the lexicon."""
    if not isinstance(text, str):
        return ""
    text = text.replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")
    text = text.lower()
    text = text.replace("\r", "\n")
    text = re.sub(r"\n+", ". ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    for pattern, repl in _CONTRACTIONS:
        text = pattern.sub(repl, text)
    text = re.sub(r"'s\b", "", text)
    text = text.replace("'", "")
    for pattern, repl in _ABBREVIATIONS:
        text = pattern.sub(repl, text)
    text = text.replace("-", " ")
    text = re.sub(r"[^a-z0-9./!?;\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    for pattern, repl in _PAIN_REWRITES:
        text = pattern.sub(repl, text)  # type: ignore[arg-type]
    text = re.sub(r"\s+", " ", text).strip()
    return text


def sentence_spans(text: str) -> list[tuple[str, int, int]]:
    """Split a normalized document and keep character offsets into that document."""
    spans: list[tuple[str, int, int]] = []
    for match in re.finditer(r"[^.!?]+[.!?]?", text):
        raw = match.group()
        stripped = raw.strip()
        if not stripped or not re.search(r"[a-z]", stripped):
            continue
        leading = len(raw) - len(raw.lstrip())
        start = match.start() + leading
        end = start + len(stripped)
        spans.append((stripped, start, end))
    return spans


def split_sentences(text: str) -> list[str]:
    """Split on sentence punctuation. The input should already be normalized."""
    return [sentence for sentence, _, _ in sentence_spans(text)]
