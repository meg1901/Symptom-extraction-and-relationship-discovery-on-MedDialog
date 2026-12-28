# Gold-sentence annotation

The MedDialog release used here has no symptom span labels. Extraction metrics
are computed on a project-specific gold set. The set is a sample of real
patient sentences, labeled for this project. It is not a clinician-adjudicated
corpus, and that limit is stated in the report.

## What to label

Label symptoms the patient affirms as present now.

- Use canonical names from `data/lexicon/symptoms.csv`.
- Separate multiple symptoms with `|`.
- Leave the cell blank when the sentence has no affirmed symptom.
- Do not change the sentence text.

## What not to label

- Negated symptoms: "no fever", "denies chest pain".
- Uncertain or hypothetical symptoms: "possible fever", "if you develop chest pain".
- Historical symptoms that are not described as current: "history of seizures".
- A relative's symptom, when the writer is describing their own symptoms in the same sentence: "my mother has a headache but I have a cough" marks only cough.
- If the whole sentence is about a child or relative who is the person seeking care, mark that person's affirmed symptoms.
- "Can surgery cause weight loss?" does not mark weight loss. "I am confused about which dose" is not the symptom confusion.
- Diseases, medications, and tests are not symptoms unless the lexicon treats the
  patient's wording as a symptom (for example "migraine").

## Paraphrase

If the sentence clearly describes a lexicon symptom in other words, label that
canonical symptom. Those sentences are how lexical gaps show up as false negatives.

## Sampling

The lexicon's surface forms were adjusted after reading messages in a
500-dialogue development draw (the first 400 training and first 100 validation
dialogues of the seed-42 shuffle). Gold sentences are taken from later
validation dialogues, not from that development draw, and they are not used to
tune thresholds. Thresholds are tuned on silver labels from the context rules.
