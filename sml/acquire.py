"""Download a seeded sample of OpenMed/MedDialog and cache it as CSV."""

from __future__ import annotations

import json
import os

import pandas as pd

from sml.config import Config


def load_documents(cfg: Config) -> pd.DataFrame:
    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    csv_path = cfg.processed_dir / "meddialog_sample.csv"
    meta_path = cfg.processed_dir / "sample_meta.json"
    expected = {
        "dataset_name": cfg.dataset_name,
        "seed": cfg.seed,
        "train_sample": cfg.train_sample,
        "val_sample": cfg.val_sample,
    }
    if csv_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if all(meta.get(key) == value for key, value in expected.items()):
            print(f"[data] reusing cached sample {csv_path}")
            return pd.read_csv(csv_path)

    os.environ.setdefault("HF_HOME", str(cfg.cache_dir / "hf"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(cfg.cache_dir / "hf" / "datasets"))
    from datasets import load_dataset

    frames: list[pd.DataFrame] = []
    for split, size in (("train", cfg.train_sample), ("validation", cfg.val_sample)):
        print(f"[data] loading {cfg.dataset_name} split={split}")
        dataset = load_dataset(cfg.dataset_name, split=split)
        dataset = dataset.shuffle(seed=cfg.seed)
        size = min(size, len(dataset))
        dataset = dataset.select(range(size))
        frame = dataset.to_pandas()
        frame = frame[["patient_message", "doctor_response"]].copy()
        frame.insert(0, "split", "val" if split == "validation" else "train")
        frames.append(frame)
        print(f"[data] sampled {len(frame)} {split} dialogues")

    documents = pd.concat(frames, ignore_index=True)
    documents = documents.dropna(subset=["patient_message"])
    documents["patient_message"] = documents["patient_message"].astype(str)
    documents["doctor_response"] = documents["doctor_response"].fillna("").astype(str)
    documents = documents[documents["patient_message"].str.split().str.len() >= 5].reset_index(drop=True)
    documents.insert(0, "doc_id", [f"{split}-{index:05d}" for index, split in enumerate(documents["split"])])
    documents.to_csv(csv_path, index=False)
    meta_path.write_text(json.dumps(expected, indent=2))
    print(f"[data] wrote {len(documents)} dialogues -> {csv_path}")
    return documents
