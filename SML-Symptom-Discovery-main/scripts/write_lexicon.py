"""Write the symptom lexicon used by every extractor.

Synonyms are stored in normalized form: lowercase, hyphens as spaces,
no punctuation. The loader rejects a synonym that maps to two canonicals.
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "lexicon" / "symptoms.csv"

# canonical, system, syndrome, synonyms
ENTRIES: list[tuple[str, str, str, list[str]]] = [
    ("fever", "constitutional", "systemic", [
        "fever", "febrile", "high fever", "running a temperature",
        "high temperature", "pyrexia", "low grade fever",
    ]),
    ("chills", "constitutional", "systemic", [
        "chills", "chill", "shivering", "rigors", "rigor",
    ]),
    ("fatigue", "constitutional", "systemic", [
        "fatigue", "tiredness", "exhaustion", "exhausted", "feeling tired",
        "feel tired", "so tired", "very tired", "always tired", "low energy",
    ]),
    ("malaise", "constitutional", "systemic", [
        "malaise", "feeling unwell", "feel unwell", "generally unwell",
    ]),
    ("night sweats", "constitutional", "systemic", [
        "night sweats", "night sweat", "night sweating", "sweating at night",
    ]),
    ("excessive sweating", "constitutional", "systemic", [
        "excessive sweating", "profuse sweating", "sweating a lot", "diaphoresis",
    ]),
    ("weight loss", "constitutional", "systemic", [
        "weight loss", "losing weight", "lost weight", "unintentional weight loss",
    ]),
    ("loss of appetite", "constitutional", "systemic", [
        "loss of appetite", "lost my appetite", "no appetite",
        "decreased appetite", "poor appetite", "not hungry",
    ]),
    ("weakness", "constitutional", "systemic", [
        "weakness", "feeling weak", "feel weak", "generalized weakness",
        "general weakness",
    ]),
    ("body aches", "constitutional", "systemic", [
        "body aches", "body ache", "muscle aches", "muscle ache",
        "aching all over", "myalgia", "myalgias",
    ]),
    ("swollen lymph nodes", "constitutional", "systemic", [
        "swollen lymph nodes", "swollen glands", "lymph node swelling",
        "enlarged lymph nodes", "swelling of the lymph nodes",
    ]),
    ("cough", "respiratory", "uri", [
        "cough", "coughing", "dry cough", "wet cough", "productive cough",
        "persistent cough", "hacking cough", "coughing up phlegm",
    ]),
    ("shortness of breath", "respiratory", "cardiopulmonary", [
        "shortness of breath", "short of breath", "dyspnea", "dyspnoea",
        "breathlessness", "difficulty breathing", "trouble breathing",
        "hard to breathe", "hard to breath", "cannot breathe", "cannot catch my breath",
        "gasping for air", "dyspnea on exertion", "orthopnea", "breathing problem",
        "breathing problems", "problem breathing", "difficulty in breathing",
        "irregular breathing", "hurts to breath", "breathless",
    ]),
    ("wheezing", "respiratory", "cardiopulmonary", [
        "wheezing", "wheeze", "wheezes",
    ]),
    ("sore throat", "respiratory", "uri", [
        "sore throat", "throat pain", "painful throat",
    ]),
    ("runny nose", "respiratory", "uri", [
        "runny nose", "running nose", "rhinorrhea", "nasal discharge",
    ]),
    ("nasal congestion", "respiratory", "uri", [
        "nasal congestion", "stuffy nose", "congested nose", "blocked nose",
        "stuffed nose", "post nasal drip",
    ]),
    ("sneezing", "respiratory", "uri", [
        "sneezing", "sneeze", "sneezes",
    ]),
    ("chest congestion", "respiratory", "uri", [
        "chest congestion", "congested chest",
    ]),
    ("hemoptysis", "respiratory", "cardiopulmonary", [
        "coughing up blood", "coughing blood", "hemoptysis",
        "blood in sputum", "bloody sputum",
    ]),
    ("hoarseness", "ent", "uri", [
        "hoarseness", "hoarse voice", "hoarse throat",
    ]),
    ("nausea", "gastrointestinal", "gi", [
        "nausea", "nauseous", "nauseated", "queasy", "upset stomach",
        "sick to my stomach", "feeling sick to my stomach",
        "feel sick to my stomach",
    ]),
    ("vomiting", "gastrointestinal", "gi", [
        "vomiting", "vomit", "vomited", "throwing up", "threw up",
        "thrown up", "emesis",
    ]),
    ("diarrhea", "gastrointestinal", "gi", [
        "diarrhea", "diarrhoea", "loose stools", "watery stools",
        "loose stool", "watery stool", "loose bowels",
    ]),
    ("constipation", "gastrointestinal", "gi", [
        "constipation", "constipated", "hard stools", "hard stool",
    ]),
    ("abdominal pain", "gastrointestinal", "gi", [
        "abdominal pain", "stomach pain", "belly pain", "stomachache",
        "stomach ache", "tummy pain", "abdominal cramps", "stomach cramps",
        "abdominal cramp", "stomach cramp",
    ]),
    ("bloating", "gastrointestinal", "gi", [
        "bloating", "bloated", "abdominal bloating", "feeling bloated",
    ]),
    ("heartburn", "gastrointestinal", "gi", [
        "heartburn", "acid reflux", "acid in my throat",
    ]),
    ("blood in stool", "gastrointestinal", "gi", [
        "blood in stool", "bloody stool", "rectal bleeding",
        "blood in my stool", "hematochezia",
    ]),
    ("difficulty swallowing", "gastrointestinal", "gi", [
        "difficulty swallowing", "trouble swallowing", "dysphagia",
        "painful swallowing",
    ]),
    ("headache", "neurological", "neuro", [
        "headache", "headaches", "head pain", "head ache",
    ]),
    ("migraine", "neurological", "neuro", [
        "migraine", "migraines",
    ]),
    ("dizziness", "neurological", "neuro", [
        "dizziness", "dizzy", "lightheaded", "light headed", "vertigo",
    ]),
    ("numbness", "neurological", "neuro", [
        "numbness", "tingling", "paresthesia", "pins and needles",
        "feels numb", "feel numb", "is numb", "going numb", "went numb",
    ]),
    ("confusion", "neurological", "neuro", [
        "confusion", "confused", "disoriented", "disorientation",
    ]),
    ("seizure", "neurological", "neuro", [
        "seizure", "seizures", "convulsion", "convulsions",
    ]),
    ("fainting", "neurological", "neuro", [
        "fainting", "fainted", "syncope", "passed out", "passing out",
        "loss of consciousness", "blacked out",
    ]),
    ("memory loss", "neurological", "neuro", [
        "memory loss", "forgetfulness", "memory problems", "trouble remembering",
    ]),
    ("tremor", "neurological", "neuro", [
        "tremor", "tremors", "shaky hands", "shaking hands",
    ]),
    ("photophobia", "neurological", "neuro", [
        "sensitivity to light", "light sensitivity", "photophobia",
        "sensitive to light",
    ]),
    ("phonophobia", "neurological", "neuro", [
        "sensitivity to sound", "sound sensitivity", "phonophobia",
        "sensitive to sound",
    ]),
    ("loss of smell", "ent", "uri", [
        "loss of smell", "lost my smell", "cannot smell", "anosmia",
        "no sense of smell",
    ]),
    ("loss of taste", "ent", "uri", [
        "loss of taste", "lost my taste", "cannot taste", "no sense of taste",
    ]),
    ("blurred vision", "ophthalmologic", "neuro", [
        "blurred vision", "blurry vision", "vision is blurry", "blurry eyesight",
    ]),
    ("double vision", "ophthalmologic", "neuro", [
        "double vision", "diplopia", "seeing double",
    ]),
    ("eye pain", "ophthalmologic", "neuro", [
        "eye pain", "painful eye", "eye ache",
    ]),
    ("red eye", "ophthalmologic", "neuro", [
        "red eye", "red eyes", "bloodshot eyes", "eye redness",
    ]),
    ("chest pain", "cardiovascular", "cardiopulmonary", [
        "chest pain", "chest tightness", "chest pressure",
        "chest discomfort", "angina",
    ]),
    ("palpitations", "cardiovascular", "cardiopulmonary", [
        "palpitations", "palpitation", "heart racing", "racing heart",
        "heart pounding", "pounding heart", "irregular heartbeat",
        "heart flutters", "rapid heartbeat", "fast heartbeat", "heart is racing",
    ]),
    ("leg swelling", "cardiovascular", "cardiopulmonary", [
        "leg swelling", "swollen ankles", "ankle swelling", "swollen legs",
        "swollen feet", "pedal edema", "peripheral edema",
        "swollen knee", "knee swelling", "ankles swell",
    ]),
    ("back pain", "musculoskeletal", "pain", [
        "back pain", "backache", "lower back pain", "upper back pain", "back ache",
    ]),
    ("joint pain", "musculoskeletal", "pain", [
        "joint pain", "joint pains", "arthralgia", "painful joints", "aching joints",
    ]),
    ("neck pain", "musculoskeletal", "pain", [
        "neck pain", "stiff neck", "neck stiffness", "neck ache",
    ]),
    ("knee pain", "musculoskeletal", "pain", [
        "knee pain", "painful knee", "knee ache",
    ]),
    ("shoulder pain", "musculoskeletal", "pain", [
        "shoulder pain", "painful shoulder",
    ]),
    ("muscle pain", "musculoskeletal", "pain", [
        "muscle pain", "sore muscles", "muscle soreness",
    ]),
    ("leg pain", "musculoskeletal", "pain", ["leg pain", "painful leg"]),
    ("arm pain", "musculoskeletal", "pain", ["arm pain", "painful arm"]),
    ("hip pain", "musculoskeletal", "pain", ["hip pain", "painful hip"]),
    ("ankle pain", "musculoskeletal", "pain", ["ankle pain", "painful ankle"]),
    ("foot pain", "musculoskeletal", "pain", ["foot pain", "painful foot"]),
    ("hand pain", "musculoskeletal", "pain", ["hand pain", "painful hand"]),
    ("wrist pain", "musculoskeletal", "pain", ["wrist pain", "painful wrist"]),
    ("elbow pain", "musculoskeletal", "pain", ["elbow pain", "painful elbow"]),
    ("jaw pain", "musculoskeletal", "pain", ["jaw pain", "painful jaw"]),
    ("heel pain", "musculoskeletal", "pain", ["heel pain"]),
    ("rib pain", "musculoskeletal", "pain", ["rib pain"]),
    ("toothache", "ent", "pain", ["toothache", "tooth pain", "tooth ache"]),
    ("gum pain", "ent", "pain", ["gum pain", "sore gums", "swollen gums", "bleeding gums"]),
    ("testicular pain", "genitourinary", "pain", [
        "testicular pain", "testis pain", "testicle pain",
    ]),
    ("unspecified pain", "constitutional", "pain", [
        "unbearable pain", "severe pain", "intense pain", "so much pain", "it pains",
    ]),
    ("lump", "constitutional", "systemic", [
        "a lump", "the lump", "tender lump", "hard lump", "neck lump",
    ]),
    ("acne", "dermatological", "derm", ["acne", "pimples", "pimple"]),
    ("stomach burning", "gastrointestinal", "gi", [
        "stomach burning", "burning in my stomach", "burning sensation in my stomach",
    ]),
    ("rash", "dermatological", "derm", [
        "rash", "skin rash", "hives", "urticaria",
    ]),
    ("itching", "dermatological", "derm", [
        "itching", "itchy skin", "pruritus", "itchy", "skin itching", "itchiness",
    ]),
    ("bruising", "dermatological", "derm", [
        "easy bruising", "bruising", "bruise", "bruises",
    ]),
    ("jaundice", "dermatological", "systemic", [
        "jaundice", "yellow skin", "yellow eyes", "yellowing of the skin",
    ]),
    ("hair loss", "dermatological", "systemic", [
        "hair loss", "losing hair", "lost hair", "thinning hair", "hairloss",
    ]),
    ("anxiety", "psychiatric", "mood", [
        "anxiety", "anxious", "panic attack", "panic attacks",
    ]),
    ("depressed mood", "psychiatric", "mood", [
        "depressed mood", "feeling depressed", "feel depressed",
        "depression", "hopelessness", "feeling hopeless",
    ]),
    ("insomnia", "psychiatric", "mood", [
        "insomnia", "trouble sleeping", "difficulty sleeping",
        "cannot sleep", "sleeplessness", "poor sleep", "hardly sleeping",
        "hardly been sleeping", "not sleeping", "not sleeping well",
    ]),
    ("suicidal ideation", "psychiatric", "mood", [
        "suicidal thoughts", "suicidal ideation", "thoughts of suicide",
        "wanting to die",
    ]),
    ("dysuria", "genitourinary", "urinary", [
        "dysuria", "painful urination", "burning urination",
        "burning when urinating", "pain when urinating",
        "burning with urination", "pain while urinating",
        "burning upon urination", "burning on urinating",
    ]),
    ("urinary frequency", "genitourinary", "urinary", [
        "frequent urination", "urinary frequency", "urinating frequently",
        "urinating often", "urinate frequently",
    ]),
    ("urinary incontinence", "genitourinary", "urinary", [
        "urinary incontinence", "cannot hold urine", "cannot hold my urine",
        "leaking urine",
    ]),
    ("hematuria", "genitourinary", "urinary", [
        "blood in urine", "hematuria", "bloody urine", "blood in my urine",
    ]),
    ("pelvic pain", "genitourinary", "pain", [
        "pelvic pain", "pelvis pain",
    ]),
    ("ear pain", "ent", "uri", [
        "ear pain", "earache", "ear ache",
    ]),
    ("hearing loss", "ent", "neuro", [
        "hearing loss", "trouble hearing", "decreased hearing",
    ]),
    ("tinnitus", "ent", "neuro", [
        "tinnitus", "ringing in ears", "ringing in the ears", "ringing in my ears",
    ]),
    ("sinus pain", "ent", "uri", [
        "sinus pain", "sinus pressure", "sinus congestion",
        "facial pain", "facial pressure",
    ]),
    ("excessive thirst", "endocrine", "systemic", [
        "excessive thirst", "increased thirst", "polydipsia",
        "very thirsty", "always thirsty",
    ]),
    ("menstrual pain", "gynecologic", "gyn", [
        "menstrual cramps", "period pain", "period cramps",
        "dysmenorrhea", "menstrual pain", "painful periods",
    ]),
    ("vaginal bleeding", "gynecologic", "gyn", [
        "vaginal bleeding", "abnormal vaginal bleeding",
    ]),
    ("vaginal discharge", "gynecologic", "gyn", [
        "vaginal discharge",
    ]),
]


def main() -> None:
    owners: dict[str, str] = {}
    rows: list[tuple[str, str, str, str]] = []
    collisions: list[str] = []
    for canonical, system, syndrome, synonyms in ENTRIES:
        for raw in synonyms:
            synonym = " ".join(raw.lower().replace("-", " ").split())
            prev = owners.get(synonym)
            if prev is not None and prev != canonical:
                collisions.append(f"{synonym!r}: {prev} vs {canonical}")
                continue
            owners[synonym] = canonical
            rows.append((canonical, system, syndrome, synonym))
    if collisions:
        print("\n".join(collisions), file=sys.stderr)
        raise SystemExit(f"{len(collisions)} synonym collisions")
    by_canon_system: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for canonical, system, syndrome, _ in rows:
        by_canon_system[canonical].add((system, syndrome))
    mixed = {k: v for k, v in by_canon_system.items() if len(v) > 1}
    if mixed:
        raise SystemExit(f"inconsistent metadata: {mixed}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows.sort(key=lambda r: (r[0], r[3]))
    with OUT.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["canonical", "system", "syndrome", "synonym"])
        writer.writerows(rows)
    n_canon = len({r[0] for r in rows})
    print(f"wrote {len(rows)} synonyms for {n_canon} symptoms -> {OUT}")


if __name__ == "__main__":
    main()
