# Slides

A twelve-slide talk. Each block is one slide. Say what is on the slide, then stop.

## 1. The question

Clinical dialogues mention symptoms in ordinary language, and the mentions are not independent.

We extract the symptoms a person is actually affirming, then we ask which symptoms travel together.

Corpus: English MedDialog, 20,000 training dialogues and 4,000 validation dialogues, seed 42.

## 2. Why a lexicon is not enough

"No fever but I have a cough" contains the word fever and the patient does not have a fever.

"Cannot breathe" contains a negative word and the patient does have a symptom.

"Can surgery cause weight loss?" names weight loss and does not assert it.

The project compares methods that treat these cases differently.

## 3. Pipeline

Normalize the message, including "pain in the middle of my chest" → chest pain.

Match 96 symptoms and 439 surface forms, longest phrase first.

Decide affirmation with a NegEx-style scope: negation, history, another person, uncertainty.

Build a symptom graph on the affirmed mentions.

Cluster with Louvain. Expand a held-out symptom with five rankers.

## 4. The five extractors

Lexicon: every hit.

Context: hits that survive the scope rules.

Triggered: context hits with a nearby "have" or "feeling".

Logistic regression and linear SVM: TF–IDF, trained on the context rules, threshold tuned on validation silver labels.

Hybrid: SVM for frequent symptoms, rules for the rest.

## 5. Extraction on 100 labeled sentences

| Model | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| Lexicon | 0.893 | 0.694 | 0.781 |
| Context | 0.954 | 0.662 | 0.782 |
| Triggered | 0.971 | 0.217 | 0.354 |
| Linear SVM | 0.912 | 0.662 | 0.768 |
| Hybrid SVM | 0.906 | 0.675 | 0.774 |

Context and the lexicon tie on F1. Context is the one to keep: 5 false positives instead of 13.

The SVM copies the rules (silver F1 0.925) and does not pass them on the gold sentences (F1 0.768).

Figure: `results/figures/extraction_f1.png`.

## 6. The errors are mostly missing phrases

53 misses, 42 of them because the wording is not in the lexicon.

"Lower back pains", "chest pains", "headaces", "blured vision", "cant sleep", "blood in stood".

The assertion rules fail in two instructive places.

"No other symptoms of cloudy urine or pain when urinating" still yields dysuria, because "pain" sits outside a six-token window.

"Without having a coughing fit" is a real cough that the cue "without" denies.

## 7. The graph

73 symptoms, 222 edges. An edge needs at least 8 co-occurrences, NPMI at least 0.10, and a chi-square p-value at or below 0.01.

Strongest pairs: itching–rash (213), anxiety–depressed mood (134), chest pain–shortness of breath (113), constipation–diarrhea (85), chills–fever (71), headache–migraine (39).

Figure: `results/figures/symptom_graph.png`, one panel per community.

## 8. Clusters

Seven Louvain communities, modularity 0.397.

A respiratory group: cough, fever, chills, sore throat, runny nose, sneezing, wheezing.

A gastrointestinal group: nausea, vomiting, diarrhea, constipation, abdominal pain.

A skin group: rash, itching, acne.

A cardiopulmonary and mood group: chest pain, shortness of breath, palpitations, anxiety, insomnia.

A pain-site group mixes back, neck, hip, and leg. Co-occurrence follows the complaint, not the anatomy chart. Body-system NMI is 0.558 for that reason.

## 9. Expansion

Hold out one symptom. Rank the others from the rest of its body system. 71 trials.

| Method | Recall@5 | Chance |
| --- | ---: | ---: |
| Lift | 0.549 | 0.077 |
| NPMI | 0.521 | 0.077 |
| Chi-square | 0.507 | 0.077 |
| Jaccard | 0.408 | 0.077 |
| PageRank | 0.380 | 0.077 |

The message beats the sentence: lift recall@5 drops from 0.549 to 0.459 when the unit is a sentence.

Figure: `results/figures/expansion_recall.png`.

## 10. New phrases from triggers

Patterns in the style of Gupta et al.: keep text after "I have" and "suffering from" if it has a symptom head and is not already in the lexicon.

35 phrases with count at least 5. Manual precision 0.829 (29 of 35).

Keepers that match the gold-set misses: "chest pains", "low back pain", "lower abdominal pain", "viral fever", "missed my periods".

Rejects: "blood test", "of pain", "regular periods", "high blood pressure".

## 11. What we would ship

Extract with the context rules.

Build the graph on patient messages, with NPMI, a count floor, and a significance filter.

Expand with lift.

Do not replace the rules with a classifier trained on the rules.

Do not add doctor text by default: it rewrites half of the top 40 edges (Jaccard 0.509).

## 12. Limits, and the demo

One annotator, 100 sentences. The F1 intervals for lexicon and context overlap.

The corpus is patient-authored dialogue, not a hospital note.

The graph is not a diagnosis.

Demo: paste a message at http://127.0.0.1:8765 after `make serve`. Neighbors come from the NPMI graph.

Reproduce with `make test` and `make run`. Numbers live in `results/metrics.json` and `REPORT.md`.
