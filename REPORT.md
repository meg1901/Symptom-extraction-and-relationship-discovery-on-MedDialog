# Symptom extraction and relationship discovery on MedDialog

## Question

Clinical conversations record symptoms in ordinary language. A single symptom can be written in many ways, denied, attributed to someone else, or hedged. Listing the mentions is useful, but the mentions also form patterns: cough travels with fever, itching travels with rash, chest pain travels with shortness of breath. This project asks two questions of the English MedDialog dialogues.

1. How well can a transparent pipeline decide which symptom mentions are actually affirmed?
2. Once those mentions are in hand, which association measure and which context (a whole message, or a single sentence) best recovers symptoms that belong together?

The pipeline is the implementation of the course proposal: prepare the corpus, extract symptoms, build a symptom graph, cluster it, expand from a seed symptom, and compare the methods with precision, recall, and F1.

## Data

The corpus is [OpenMed/MedDialog](https://huggingface.co/datasets/OpenMed/MedDialog), an English patient–doctor collection derived from `ruslanmv/ai-medical-chatbot` and released under Apache-2.0. Each row has a `patient_message` and a `doctor_response`. The public release has 226,557 training dialogues and 25,174 validation dialogues. This experiment uses a seeded sample of 20,000 training and 4,000 validation dialogues (`seed = 42` in `configs/default.yaml`). Sampling keeps the run reproducible on a laptop. The Hugging Face cache makes later runs reuse the same rows.

Messages are lowercased. Contractions are expanded, a few clinical abbreviations are rewritten (`sob` becomes "shortness of breath"), and sentence boundaries are kept. Location phrases are rewritten before matching, so "pain in the middle of my chest" becomes "chest pain" and "my knee hurts" becomes "knee pain". The rewrite only allows a short list of filler words, so it cannot jump across "and" or "no" and turn "pain in my knee and no chest pain" into a chest-pain mention.

Patient messages in the sample have a mean of 92 words and a median of 78. Splitting them produces 177,648 sentences. The length distribution is in `results/figures/length_hist.png`.

The main analysis uses the patient message only. Doctor replies contain real symptom words, and they also contain advice ("if you develop chest pain"). A sensitivity check that concatenates both sides is reported below.

## Symptom lexicon

There is no symptom annotation in this release of MedDialog, so extraction starts from a lexicon rather than from labeled spans. `scripts/write_lexicon.py` writes `data/lexicon/symptoms.csv`: 96 canonical symptoms and 439 surface forms, each tagged with a body system and a coarser syndrome. "Headache" and "headaches" map to headache. "Stuffy nose" maps to nasal congestion. "Cannot breathe" maps to shortness of breath.

The lexicon was read against the first 400 training dialogues and the first 100 validation dialogues of the same shuffle, which is why phrases such as "breathing problem" and "hairloss" are present. Those 100 validation dialogues are not used as gold sentences.

Matching is a single regular expression. Longer phrases are tried first, so "chest pain" is consumed before any shorter piece inside it. A cue that sits inside a phrase is ignored. That is why "no sense of smell" and "cannot breathe" stay affirmed: the word "no" or "cannot" is part of the symptom, not a denial of it.

## Deciding whether a mention is real

Finding the words is not the same as deciding that the patient has the symptom. The context model, in `sml/context.py`, follows the scope idea in NegEx (Chapman et al., 2001).

- A forward cue such as "no", "not", "denies", "without", or "negative for" marks the next six tokens as negated, and stops early at "but", "however", or a sentence boundary. "Or" does not stop the scope, so "denies chest pain or shortness of breath" denies both.
- "Not only", "not sure", and "no doubt" are pseudo-negations and do not deny the symptom.
- "History of" marks a historical scope. "My mother" or "family history" marks another person's symptom.
- "Possible", "might have", and "if you develop" mark uncertainty only when they sit immediately before the mention, and they do not cross a period. "The abdominal pain could be from gas" keeps the pain, because the hedge is about the cause.
- A symptom mentioned twice, once denied and once affirmed, is kept.

Five extractors are compared.

| Model | What it counts as present |
| --- | --- |
| Lexicon | Every lexicon hit, including denials |
| Context | Hits that survive the filters above |
| Triggered | Context hits that also have a nearby word such as "have", "feeling", or "started" |
| Logistic regression | TF–IDF word and bigram features, one-vs-rest, labels copied from the context rules |
| Linear SVM | The same features and the same silver labels |
| Hybrid SVM | The SVM for symptoms it was trained on, and the context rules for rarer symptoms |

The classifiers see at most 30,000 training sentences, with two negative sentences kept for each positive one. A symptom needs at least 40 silver mentions to get its own classifier; 69 symptoms qualified. The decision threshold is chosen on silver labels in the validation split. It is not chosen on the hand-labeled sentences. On those silver labels the SVM reaches an F1 of 0.925 and logistic regression 0.879. That number only says how well the classifier copies the rules.

## From mentions to a graph

An affirmed symptom set is built for every patient message, including messages with no symptoms, so the probabilities have an honest denominator. For symptoms \(i\) and \(j\) in \(N\) messages:

\[
\mathrm{PMI}(i,j)=\log\frac{p(i,j)}{p(i)p(j)},\qquad
\mathrm{NPMI}(i,j)=\frac{\mathrm{PMI}(i,j)}{-\log p(i,j)}
\]

\[
\mathrm{Lift}(i,j)=\frac{p(i,j)}{p(i)p(j)},\qquad
\mathrm{Jaccard}(i,j)=\frac{n_{ij}}{n_i+n_j-n_{ij}}
\]

A chi-square statistic and a p-value come from the 2×2 table of co-occurrence. NPMI is 0 when the symptoms are independent and 1 when they always occur together. Rare pairs can post a huge NPMI from a single co-occurrence, so an edge is kept only when \(n_{ij}\ge 8\), NPMI is at least 0.10, and \(p\le 0.01\). Symptoms also need a document frequency of at least 30 to enter the graph. The same statistics are computed a second time with the sentence, rather than the message, as the unit (\(n_{ij}\ge 5\)).

Louvain clustering (networkx, resolution 1, seed 42) partitions the graph. The external check is not a claim that body system is the true clustering. It asks whether the communities agree with the lexicon's system labels, using normalized mutual information, adjusted Rand index, and cluster purity.

Symptom expansion is a leave-one-out test. Inside each body system that has at least three symptoms in the vocabulary, one symptom is held out. The others are the seed. Every other vocabulary symptom is ranked by the sum of its association with the seeds. Personalized PageRank is the graph method: the seeds share the restart mass, the edge weight is NPMI, and the damping factor is 0.85. Recall@5 is the fraction of 71 held-out symptoms that land in the top five. The chance line is \(k\) divided by the number of candidates, averaged over the same trials.

A separate pass, motivated by Gupta et al. (2014), collects the words that follow phrases such as "I have" and "suffering from". A candidate has to contain a symptom head (pain, cough, rash, lump, and so on), it has to be new to the lexicon, and it has to appear at least five times.

## How extraction is scored

One hundred sentences were labeled from validation dialogues after the first 100, which had already been used to edit the lexicon. The rules are in `docs/ANNOTATION_GUIDE.md`. A label is a canonical symptom the person in the sentence currently affirms. Denials, hedges, historical mentions, and hypothetical questions ("can surgery cause weight loss?") are left blank. Typos and paraphrases still count when the meaning is clear, which is how lexical gaps become false negatives. Nineteen of the 100 sentences have no affirmed symptom. The file is `data/gold/gold_sentences.csv`.

This is a single-annotator set built for the project. It is not a clinician-adjudicated corpus. The bootstrap interval below is a sentence-level resample (1,000 draws) and describes that uncertainty. Thresholds never saw these sentences.

Micro precision, recall, and F1 treat each symptom decision as one event. Macro F1 averages per-symptom F1 over symptoms that appear in the gold set, so a rare paraphrase weighs as much as cough.

## Extraction results

On the 100 sentences the context rules and the raw lexicon tie on F1. The filters change the kind of error.

| Model | Precision | Recall | F1 | 95% CI | Macro F1 | Exact sentence |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Lexicon | 0.893 | 0.694 | 0.781 | 0.723–0.833 | 0.616 | 0.570 |
| Context | 0.954 | 0.662 | 0.782 | 0.725–0.830 | 0.596 | 0.570 |
| Triggered | 0.971 | 0.217 | 0.354 | 0.257–0.448 | 0.206 | 0.310 |
| Logistic regression | 0.902 | 0.643 | 0.751 | 0.687–0.807 | 0.535 | 0.550 |
| Linear SVM | 0.912 | 0.662 | 0.768 | 0.706–0.819 | 0.564 | 0.560 |
| Hybrid SVM | 0.906 | 0.675 | 0.774 | 0.713–0.826 | 0.589 | 0.570 |

The figure is `results/figures/extraction_f1.png`.

The context model makes 5 false positives and 53 false negatives (104 true positives). The raw lexicon makes 13 false positives and 48 false negatives. The confidence intervals for F1 overlap, so this sample does not support a claim that one F1 is reliably higher. The practical difference is precision: requiring an affirmed mention removes denials.

The trigger baseline is the precision extreme. It almost never fires a false symptom, and it misses most true ones, because patients often write "fever and cough for 4 days" with no "I have" in that sentence.

The linear models do not beat the rules they were trained to imitate. Their silver-label F1 on validation (0.925 for the SVM) is much higher than their gold F1 (0.768). The gap is the point of the gold set. The classifier can reproduce "cough" when the training rules said cough. It cannot invent the paraphrase, the plural, or the typo that the rules also missed. The hybrid, which hands rare symptoms back to the rules, picks up a little recall and still lands below the context F1.

Across the whole sample, not just the gold sentences, the matcher produces 32,406 affirmed mentions, 1,422 negations, 524 other-person mentions, 125 uncertain mentions, and 65 historical mentions (`results/figures/assertion_mix.png`). About 4% of matches are negated. That is a small slice of the data and a large slice of the false positives.

12,340 of 24,000 messages (51.4%) contain at least one affirmed symptom, with a mean of 1.67 symptoms when there is at least one. The most common are abdominal pain (1,225 dialogues), back pain (1,158), fever (1,063), cough (1,061), and headache (846). Many messages are about lab results, medicines, or procedures, so a lexicon of symptoms should not fire on every row. The frequency chart is `results/figures/symptom_frequency.png`.

## Where the context model is wrong

Of the 53 misses, 42 are surface forms the lexicon does not contain, and 11 are strings the lexicon does contain but the filters or the plural form drop. The five false positives are two symptoms inside one hypothetical question, one over-long negation window, the ordinary word "confused", and a wish for "anxiety pills".

| What went wrong | Example | Gold | What the model did |
| --- | --- | --- | --- |
| Paraphrase and a feeling-word | "severe gas pains but I feel tired and cold" | abdominal pain, chills, fatigue, headache | fatigue and headache; missed gas pains and feeling cold |
| Plural and a typo | "lower back pains", "headaces", "blured vision", "chest pains" | the obvious canonicals | missed the variant |
| Negation window too short | "no other symptoms of cloudy urine or pain when urinating" | nothing | dysuria, because "pain" fell outside the six-token window |
| "Without" read as denial | "I can't even laugh hard without having a coughing fit" | cough | cough treated as denied |
| Ordinary "confused" | "I am confused as to which age I should be using" | nothing | confusion |
| Hypothetical question | "can appendicitis surgery cause weight loss weakness?" | nothing | weight loss and weakness |
| A medicine, not a feeling | "I wish he gave me anxiety pills" | nothing | anxiety |

The false negatives are mostly coverage, not reasoning. "Blood in stood", "abdomen pain", "light headedness", "cant sleep" without an apostrophe, and "39 after Panadol" are obvious to a reader and invisible to the phrase table. The induced-phrase list finds several of the same holes: "chest pains", "low back pain", "lower abdominal pain", "missed my periods", "viral fever".

The false positives are the assertion rules doing too much or too little. A six-token window is the NegEx default and it is wrong for long "no other symptoms of …" clauses. "Without having a coughing fit" is a positive description that contains a negative cue. Those two cases are small, and they are the reason the context model gives up a little recall.

## Relationships

The filtered graph has 73 symptoms and 222 edges. Louvain finds 7 communities and a modularity of 0.397. Agreement with the lexicon's body-system labels is moderate: NMI 0.558, ARI 0.319, purity 0.538 on 65 clustered symptoms. Agreement with the coarser syndrome tags is similar (NMI 0.602, purity 0.600). Moderate agreement is what the design predicts. Patients list several pains in one message, so knee pain and hip pain co-occur even though a body-system taxonomy puts them in one bin and a syndrome taxonomy splits them again. The external scores are a check, not a target to maximize.

The communities themselves are readable.

| Cluster | What sits together |
| --- | --- |
| C0 (16) | Cough, fever, chills, sore throat, runny nose, sneezing, nasal congestion, wheezing, ear pain, body aches, with night sweats, loss of appetite, and rib pain riding along. A respiratory and flu-like group. |
| C1 (14) | Headache, migraine, dizziness, fainting, blurred vision, seizure, confusion, memory loss, and tinnitus, mixed with fatigue, joint pain, muscle pain, and hair loss. |
| C2 (11) | Abdominal pain, nausea, vomiting, diarrhea, constipation, bloating, blood in stool. A gastrointestinal group, with a few pains that do not belong there. |
| C3 (11) | Back, neck, shoulder, hip, leg, arm, and hand pain, plus urinary frequency and hematuria. A "where it hurts" group. |
| C4 (8) | Chest pain, shortness of breath, palpitations, heartburn, anxiety, depressed mood, insomnia, tremor. Cardiopulmonary symptoms tangled with mood. |
| C5 (3) | Rash, itching, acne. |
| C6 (2) | Bruising and lump. |

C0, C2, C4, and C5 are the result the project was built to find. C3 is the honest failure mode of co-occurrence: any two body-site pains are associated because people who are in pain name more than one site. Knee pain landing in the gastrointestinal community is the same phenomenon in a smaller dose. The figure is `results/figures/symptom_graph.png`, with one panel per community, and the sizes are `results/figures/cluster_sizes.png`.

The strongest edges, after the support filter, are the ones a clinician would expect. NPMI is the edge weight.

| Pair | Co-occurrences | NPMI | Jaccard |
| --- | ---: | ---: | ---: |
| Itching — rash | 213 | 0.488 | 0.173 |
| Anxiety — depressed mood | 134 | 0.515 | 0.160 |
| Chest pain — shortness of breath | 113 | 0.361 | 0.099 |
| Constipation — diarrhea | 85 | 0.534 | 0.152 |
| Cough — sneezing | 72 | 0.379 | 0.062 |
| Chills — fever | 71 | 0.370 | 0.060 |
| Cough — runny nose | 67 | 0.401 | 0.059 |
| Cough — wheezing | 51 | 0.401 | 0.046 |
| Dizziness — fainting | 46 | 0.366 | 0.054 |
| Headache — migraine | 39 | 0.379 | 0.043 |

Jaccard stays modest because common symptoms also occur alone. NPMI still ranks the pairs above independence. The heatmap of frequent symptoms is `results/figures/npmi_heatmap.png`.

Adding the doctor reply changes the graph. The Jaccard overlap of the 40 strongest edges is 0.509 between the patient-only graph and the patient-plus-doctor graph. Doctor text repeats the patient's words and also adds hypothetical warnings, so the reported graph stays on the patient message.

## Which expansion method works

On 71 leave-one-out trials, ranking by lift recovers the held-out symptom in the top 5 in 54.9% of trials. A random ranker would succeed about 7.7% of the time. NPMI is close behind. Personalized PageRank, which only sees the filtered graph, is weaker than using the full association table.

| Method | Recall@5 | Recall@10 | MRR |
| --- | ---: | ---: | ---: |
| Lift | 0.549 | 0.620 | 0.442 |
| NPMI | 0.521 | 0.606 | 0.405 |
| Chi-square | 0.507 | 0.563 | 0.364 |
| Jaccard | 0.408 | 0.507 | 0.326 |
| Personalized PageRank | 0.380 | 0.479 | 0.248 |
| Chance | 0.077 | 0.154 | — |

Sentence-level co-occurrence is a stricter context and a weaker expander. Lift's recall@5 falls from 0.549 to 0.459, and NPMI falls from 0.521 to 0.446. Symptoms in this corpus are usually spread across a message ("fever for two days, and a cough this morning") rather than packed into one sentence. The message is the better unit here. The comparison is `results/figures/expansion_recall.png`.

Lift wins the ranking even though it is famous for favoring rare symptoms. The minimum co-occurrence of 8, applied before ranking, removes the worst of that bias. The remaining lift still notices pairs that are more concentrated than their raw frequencies suggest, which is what the held-out test rewards.

Using the syndrome tags instead of body system, lift's recall@5 is 0.620 on 71 trials. The syndrome groups were written to be tighter (a respiratory group, a mood group, a gastrointestinal group), so the higher number is partly by construction. It is reported as a sensitivity check.

## Phrases the triggers surfaced

The trigger miner, run on the training messages and blocked from repeating the lexicon, kept 35 phrases with a count of at least 5. A manual pass marked 29 of them as symptom or complaint phrases, which is a precision of 0.829. The judgments are in `data/gold/pattern_judgments.csv`.

The useful discoveries are variants the gold-set errors also showed: "chest pains", "low back pain", "lower abdominal pain", "chronic back pain", "red rash", "missed my periods", "viral fever", "burning sensation". The six rejects are fragments ("of pain", "lump under"), a lab test ("blood test"), a normal finding ("regular periods"), the bare word "period", and "high blood pressure", which is a sign rather than a symptom. Cysts and lumps were counted as complaints patients actually bring to the dialogue. A stricter definition that excluded them would lower the precision, and the report would still show the same lexical gaps.

This pass is not a second extractor with its own F1. It is a way to see which phrases the lexicon should grow next, which is the use Gupta et al. made of induced patterns.

## What the comparison says

The proposal asks for more than one method at each stage. The comparisons that changed a decision are these.

- For extraction, the context rules are the model to ship. They match the lexicon on F1 and cut the false positives from 13 to 5 on this gold set. The trigger grammar is a high-precision filter, not a general extractor. Linear SVM and logistic regression, trained on the rules, do not generalize past the rules.
- For the graph, NPMI with a support floor and a significance filter produces edges that match clinical groupings. Unfiltered NPMI promotes pairs that co-occur once.
- For expansion, lift on message-level counts is the best of the five rankers, and it is several times the chance rate. Sentence-level counts are worse for this corpus. PageRank on the sparse graph is not the best expander when the full association table is available.
- For the unit of text, the patient message is the default. Mixing in the doctor reply rewrites about half of the top edges.

## Limitations

The gold set has 100 sentences and one annotator. The bootstrap intervals are wide enough that the lexicon and the context model cannot be separated on F1. A second annotator, or a span-labeled corpus such as the notes in Steinkamp et al. (2020), would be the right next measurement.

The linear models were never shown a gold mention during training. Their job in this study is to test whether distant supervision beats the rules that supervise it. It does not. A transformer tagger would need spans, which this MedDialog release does not have. That is future work, not a missing baseline that the data can support.

The lexicon misses typos, missing apostrophes, and plurals. Those misses dominate the false negatives. The induced phrases are a list of candidates, not an automatically safe update: "regular periods" and "blood test" show why a human still has to read them.

Body-system NMI understates the respiratory and skin clusters and punishes the pain-site cluster. Co-occurrence is a syndrome signal, not an anatomy signal.

MedDialog dialogues are not inpatient notes. They are patient-authored questions with a clinician reply. Negation is less formal than in a discharge summary, and a parent often writes about a child. The experiencer rules treat "my child has an ear ache" as someone else's symptom. The gold labels count the child as the patient, so those sentences become false negatives. Both choices are defensible, and the report keeps the disagreement visible rather than tuning the rule to the gold set.

Nothing here diagnoses, triages, or recommends a treatment. A symptom graph built from internet dialogues is a research object.

## How to reproduce

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
make test
make run
make serve
```

`make test` covers negation scope, the pain rewrite, pseudo-negation, and the NPMI identities. `make run` writes `results/metrics.json`, `results/SUMMARY.md`, the figures, the tables, `results/graph.json`, and `results/dashboard.html`. The demo at http://127.0.0.1:8765 extracts a pasted message and lists graph neighbors. `configs/quick.yaml` is a 500-dialogue smoke test and is not the source of the numbers above.

## References

The implementation follows the proposal's reading list, plus the negation algorithm the context model is built on.

1. Sondhi, Sun, Tong, and Zhai. SympGraph: a framework for mining clinical notes through symptom relation graphs. KDD, 2012.
2. Gupta, MacLean, Heer, and Manning. Induced lexico-syntactic patterns improve information extraction from online medical forums. JAMIA, 2014.
3. Chapman, Bridewell, Hanbury, Cooper, and Buchanan. A simple algorithm for identifying negated findings and diseases in discharge summaries. Journal of Biomedical Informatics, 2001.
4. Zhou, Menche, Barabási, and Sharma. Human symptoms–disease network. Nature Communications, 2014.
5. Tahabi, Storey, and Luo. SymptomGraph: identifying symptom clusters from narrative clinical notes using graph clustering. SAC, 2023.
6. Steinkamp, Bala, Sharma, and Kantrowitz. Symptom extraction from unstructured clinical notes. Journal of Biomedical Informatics, 2020.
7. Luo, Gandhi, Storey, and Huang. A deep language model for symptom extraction from clinical text. IEEE JBHI, 2022.
8. Dreisbach, Koleck, Bourne, and Bakken. NLP and text mining of symptoms from patient-authored text. International Journal of Medical Informatics, 2019.
9. Koleck, Dreisbach, Bourne, and Bakken. NLP of symptoms in free-text EHR narratives. JAMIA, 2019.
10. Fu et al. Clinical concept extraction: a methodology review. Journal of Biomedical Informatics, 2020.
11. Shah, Luo, Kanakasabai, Tuason, and Klopper. Neural networks for mining associations between diseases and symptoms. Health Information Science and Systems, 2018.
12. OpenMed. MedDialog. Hugging Face, https://huggingface.co/datasets/OpenMed/MedDialog.
