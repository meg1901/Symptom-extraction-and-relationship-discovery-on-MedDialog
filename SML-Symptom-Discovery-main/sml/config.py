"""Load the experiment configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Config:
    seed: int
    dataset_name: str
    train_sample: int
    val_sample: int
    cache_dir: Path
    processed_dir: Path
    results_dir: Path
    lexicon_path: Path
    gold_path: Path
    pattern_judgments_path: Path
    min_df: int
    min_cooccur_doc: int
    min_cooccur_sent: int
    npmi_min: float
    p_value_max: float
    max_edges: int
    negation_window: int
    ml_max_features: int
    ml_min_positives: int
    ml_max_sentences: int
    negative_ratio: float
    bootstrap_samples: int
    top_n_plot: int
    expansion_k: list[int]

    @classmethod
    def load(cls, path: Path | None = None) -> "Config":
        path = path or (ROOT / "configs" / "default.yaml")
        raw = yaml.safe_load(path.read_text())

        def rel(key: str) -> Path:
            return (ROOT / raw[key]).resolve()

        return cls(
            seed=int(raw["seed"]),
            dataset_name=str(raw["dataset_name"]),
            train_sample=int(raw["train_sample"]),
            val_sample=int(raw["val_sample"]),
            cache_dir=rel("cache_dir"),
            processed_dir=rel("processed_dir"),
            results_dir=rel("results_dir"),
            lexicon_path=rel("lexicon_path"),
            gold_path=rel("gold_path"),
            pattern_judgments_path=rel("pattern_judgments_path"),
            min_df=int(raw["min_df"]),
            min_cooccur_doc=int(raw["min_cooccur_doc"]),
            min_cooccur_sent=int(raw["min_cooccur_sent"]),
            npmi_min=float(raw["npmi_min"]),
            p_value_max=float(raw["p_value_max"]),
            max_edges=int(raw["max_edges"]),
            negation_window=int(raw["negation_window"]),
            ml_max_features=int(raw["ml_max_features"]),
            ml_min_positives=int(raw["ml_min_positives"]),
            ml_max_sentences=int(raw["ml_max_sentences"]),
            negative_ratio=float(raw["negative_ratio"]),
            bootstrap_samples=int(raw["bootstrap_samples"]),
            top_n_plot=int(raw["top_n_plot"]),
            expansion_k=[int(k) for k in raw["expansion_k"]],
        )
