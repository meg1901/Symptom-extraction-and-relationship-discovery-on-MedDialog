# Automatic results summary

- Dialogues: 24000 (train 20000, val 4000)
- Mean / median patient-message words: 92.2 / 78.0
- Sentences: 177648
- Dialogues with at least one affirmed symptom: 12340 (51.4%)
- Mean affirmed symptoms when at least one is present: 1.67
- Graph: 73 nodes, 222 edges, modularity 0.3973361455700472
- System agreement: {'nmi': 0.5578803479324935, 'ari': 0.3193194730215275, 'purity': 0.5384615384615384, 'n': 65}
- Syndrome agreement: {'nmi': 0.6017390441481137, 'ari': 0.38803664747703254, 'purity': 0.6, 'n': 65}
- Top-40 edge Jaccard, patient-only vs patient+doctor: 0.509
- Induced phrases: 35; judged precision: 0.8285714285714286

## Extraction

- lexicon: P=0.893 R=0.694 F1=0.781 (95% bootstrap CI 0.723-0.833), macro F1=0.616, exact=0.570
- context: P=0.954 R=0.662 F1=0.782 (95% bootstrap CI 0.725-0.830), macro F1=0.596, exact=0.570
- triggered: P=0.971 R=0.217 F1=0.354 (95% bootstrap CI 0.257-0.448), macro F1=0.206, exact=0.310
- logreg: P=0.902 R=0.643 F1=0.751 (95% bootstrap CI 0.687-0.807), macro F1=0.535, exact=0.550
- svm: P=0.912 R=0.662 F1=0.768 (95% bootstrap CI 0.706-0.819), macro F1=0.564, exact=0.560
- hybrid_svm: P=0.906 R=0.675 F1=0.774 (95% bootstrap CI 0.713-0.826), macro F1=0.589, exact=0.570

## Document-level expansion

- npmi: recall@5=0.521 recall@10=0.606 MRR=0.405
- jaccard: recall@5=0.408 recall@10=0.507 MRR=0.326
- lift: recall@5=0.549 recall@10=0.620 MRR=0.442
- chi2: recall@5=0.507 recall@10=0.563 MRR=0.364
- ppr: recall@5=0.380 recall@10=0.479 MRR=0.248
- chance: {5: 0.07723621790714304, 10: 0.15447243581428607}

## Sentence-level expansion

- npmi: recall@5=0.446 recall@10=0.568 MRR=0.357
- jaccard: recall@5=0.405 recall@10=0.473 MRR=0.319
- lift: recall@5=0.459 recall@10=0.608 MRR=0.388
- chi2: recall@5=0.405 recall@10=0.527 MRR=0.304
- ppr: recall@5=0.297 recall@10=0.405 MRR=0.171
- chance: {5: 0.07284799613491057, 10: 0.14569599226982113}

## Clusters

- C0 (n=16): body aches, chest congestion, chills, cough, ear pain, fever, loss of appetite, nasal congestion, night sweats, rib pain, runny nose, sneezing, sore throat, swollen lymph nodes, weakness, wheezing
- C1 (n=14): blurred vision, confusion, dizziness, eye pain, fainting, fatigue, hair loss, headache, joint pain, memory loss, migraine, muscle pain, seizure, tinnitus
- C2 (n=11): abdominal pain, bloating, blood in stool, constipation, diarrhea, knee pain, nausea, testicular pain, unspecified pain, vomiting, weight loss
- C3 (n=11): arm pain, back pain, hand pain, hematuria, hip pain, leg pain, neck pain, numbness, pelvic pain, shoulder pain, urinary frequency
- C4 (n=8): anxiety, chest pain, depressed mood, heartburn, insomnia, palpitations, shortness of breath, tremor
- C5 (n=3): acne, itching, rash
- C6 (n=2): bruising, lump
