"""Longest-first lexicon matcher."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


def _phrase_pattern(phrase: str) -> str:
    tokens = phrase.split()
    return r"\s+".join(re.escape(token) for token in tokens)


@dataclass
class Lexicon:
    frame: pd.DataFrame
    regex: re.Pattern[str]
    lookup: dict[str, str]
    system: dict[str, str]
    syndrome: dict[str, str]

    @classmethod
    def load(cls, path: Path) -> "Lexicon":
        frame = pd.read_csv(path)
        required = {"canonical", "system", "syndrome", "synonym"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        frame = frame.copy()
        frame["synonym"] = (
            frame["synonym"].astype(str).str.lower().str.replace("-", " ", regex=False).str.split().str.join(" ")
        )
        dupes = frame["synonym"][frame["synonym"].duplicated(keep=False)]
        if not dupes.empty:
            raise ValueError(f"duplicate synonyms: {sorted(dupes.unique())[:8]}")
        lookup = dict(zip(frame["synonym"], frame["canonical"], strict=True))
        ordered = sorted(lookup, key=len, reverse=True)
        pattern = r"\b(" + "|".join(_phrase_pattern(phrase) for phrase in ordered) + r")\b"
        regex = re.compile(pattern)
        meta = (
            frame.drop_duplicates("canonical")
            .set_index("canonical")[["system", "syndrome"]]
        )
        return cls(
            frame=frame,
            regex=regex,
            lookup=lookup,
            system=meta["system"].to_dict(),
            syndrome=meta["syndrome"].to_dict(),
        )

    def canonicals(self) -> list[str]:
        return sorted(self.system)

    def find(self, text: str) -> list[tuple[int, int, str, str]]:
        """Return (start, end, surface, canonical) matches, longest-first and non-overlapping."""
        found: list[tuple[int, int, str, str]] = []
        for match in self.regex.finditer(text):
            surface = re.sub(r"\s+", " ", match.group(1)).strip()
            canonical = self.lookup.get(surface)
            if canonical is None:
                continue
            found.append((match.start(1), match.end(1), surface, canonical))
        return found
