# Symptom extraction and relationship discovery

Course project for machine learning on clinical text. The program reads
patient–doctor dialogues from [OpenMed/MedDialog](https://huggingface.co/datasets/OpenMed/MedDialog),
finds affirmed symptoms, and builds a symptom relationship graph.

It is a research pipeline, not a medical device. Do not use the output to
diagnose or treat anyone.

## What it covers

The milestones in the project proposal map onto the code as follows.

| Milestone | Where it lives |
| --- | --- |
| Dataset acquisition, cleaning, exploration | `sml/acquire.py`, `sml/normalize.py`, length and frequency figures |
| Symptom extraction and baselines | `sml/extract.py`, `sml/context.py`, `sml/models.py` |
| Relationship discovery | `sml/associate.py` (PMI, NPMI, lift, Jaccard, chi-square) |
| Clustering and symptom expansion | `sml/graph.py` (Louvain, personalized PageRank, leave-one-out) |
| Evaluation, error analysis, figures | `sml/metrics.py`, `sml/plots.py`, `results/` |
| Integrated pipeline and demo | `sml/pipeline.py`, `sml/demo.py`, `sml/serve.py` |

## Methods, in short

1. **Dictionary.** Longest-match lexicon of 96 symptoms and several hundred surface forms, including paraphrases such as "pain in the middle of my chest" → chest pain.
2. **Context filters.** A NegEx-style scope for negation, plus historical, other-person, and uncertainty filters. This is the `context` model.
3. **Trigger baseline.** The same filters, but a symptom counts only when a word such as "have" or "feeling" appears just before it.
4. **Distantly supervised linear models.** Word/bigram TF–IDF with one-vs-rest logistic regression and linear SVM. Training labels are the context rules on the training split. The decision threshold is chosen on validation silver labels, not on the hand-labeled sentences.
5. **Hybrid.** The SVM decides the frequent symptoms. The context rules still catch rare symptoms the SVM was not trained on.
6. **Graph.** A document is one patient message. An edge is kept when the symptoms co-occur often enough, NPMI is at least 0.10, and the chi-square association is significant. Louvain finds clusters. Expansion holds out one symptom and tries to recover it from the other symptoms in the same body system.

## Setup

Clone the repository, then create a fresh environment. The virtual environment,
the Hugging Face download, and the trained model files are not part of the
repository.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
make test
make run
```

On Windows, activate with `.venv\Scripts\activate`. `make` looks for
`.venv\Scripts\python.exe` there. Without `make`, the same steps are:

```bash
.venv\Scripts\python -m unittest discover -s tests
.venv\Scripts\python -m sml.pipeline
.venv\Scripts\python -m sml.serve
```

`make run` downloads a seeded sample (20,000 train and 4,000 validation
dialogues, seed 42), trains the models, and writes `results/`. The first run
needs a network connection for Hugging Face. Later runs reuse
`data/processed/meddialog_sample.csv` and the saved models.

Reported experiment, from `results/metrics.json`:

- Context rules and the raw lexicon tie on F1 (0.782 and 0.781) on 100 hand-labeled sentences. The rules are the more precise model (0.954 versus 0.893).
- A symptom graph of 73 nodes and 222 edges. Itching co-occurs with rash, chills with fever, chest pain with shortness of breath.
- Lift recovers a held-out same-system symptom in the top 5 on 54.9% of 71 trials, against a chance rate of 7.7%.

The write-up is `REPORT.md`. The slide outline is `PRESENTATION.md`.

A 500-dialogue smoke test, which is not the reported experiment:

```bash
.venv/bin/python -m sml.pipeline --config configs/quick.yaml
```

## Demo

```bash
make demo
make serve
```

The server listens on http://127.0.0.1:8765. The results dashboard is at
http://127.0.0.1:8765/dashboard after a pipeline run.

## Gold labels

MedDialog has no symptom annotations. `data/gold/gold_sentences.csv` is a
project-labeled sample of validation sentences. The labeling rules are in
`docs/ANNOTATION_GUIDE.md`. The first 100 validation dialogues were used to
notice missing phrases in the lexicon. Gold sentences are drawn from the
remaining validation dialogues.

## Repository map

```
configs/default.yaml        experiment settings
data/lexicon/symptoms.csv   symptom lexicon
scripts/write_lexicon.py    regenerates that CSV
sml/                        library and pipeline
tests/test_extraction.py    negation, paraphrase, and association tests
results/                    metrics, figures, graph, dashboard
REPORT.md                   write-up
PRESENTATION.md             slide outline
```

## Main outputs

- `results/metrics.json` — every number used in the report
- `results/SUMMARY.md` — short automatic dump of those numbers
- `results/figures/` — plots
- `results/tables/` — frequency, association, errors, clusters
- `results/graph.json` — nodes, edges, and cluster ids
- `results/dashboard.html` — the same figures in one page
