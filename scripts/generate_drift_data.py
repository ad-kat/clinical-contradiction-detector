"""
generate_drift_data.py

Dedicated drift-mining pass on MIMIC-IV discharge notes.
Targets 2,000+ diagnosis_drift examples (up from 704 in full dataset).

Changes vs generate_training_data.py:
  - Only mines diagnosis_drift pairs (no allergy, no none)
  - Loosened proximity window: 300 → 600 chars
  - Loosened chronic filter: only skip truly permanent conditions
  - Non-consecutive admission pairs (gap up to 3 admissions)
  - Text augmentation: swap diagnosis surface forms + resolved keywords
  - Output appended to existing contradiction_dataset.jsonl (or new file)

Usage:
    # Mine real pairs only
    python scripts/generate_drift_data.py --n 2000

    # Mine + augment to hit target
    python scripts/generate_drift_data.py --n 2000 --augment --aug-factor 3

    # Separate output (recommended: merge manually after inspection)
    python scripts/generate_drift_data.py --n 2000 --augment --out data/drift_augmented.jsonl

    # Then merge:
    #   cat data/contradiction_dataset.jsonl data/drift_augmented.jsonl > data/contradiction_dataset_v2.jsonl

Requires:
    data/raw/discharge.csv.gz
    data/raw/admissions.csv.gz
"""

import sys
import os
import json
import argparse
import random
import re
import copy

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from nlp.extractor import extract_diagnoses

# ── Args ─────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--n",          type=int, default=2000,
                    help="Target number of drift examples to write")
parser.add_argument("--raw",        default=os.path.expanduser(
                    "~/clinical-contradiction-detector/data/raw"))
parser.add_argument("--out",        default="data/drift_augmented.jsonl")
parser.add_argument("--augment",    action="store_true",
                    help="Apply text augmentation to multiply real examples")
parser.add_argument("--aug-factor", type=int, default=3,
                    help="Max augmented copies per real example (default 3)")
parser.add_argument("--max-gap",    type=int, default=3,
                    help="Max admission gap for pairing (default 3, was 1)")
parser.add_argument("--proximity",  type=int, default=600,
                    help="Char window for drift keyword proximity (default 600, was 300)")
parser.add_argument("--seed",       type=int, default=42)
args = parser.parse_args()

random.seed(args.seed)
os.makedirs(os.path.dirname(args.out) if os.path.dirname(args.out) else ".", exist_ok=True)

# ── Drift detection constants ─────────────────────────────────────────────────

# Expanded resolved keywords — more surface forms from real discharge notes
RESOLVED_KEYWORDS = [
    "resolved", "no longer", "ruled out", "negative for",
    "denies", "no evidence of", "without", "absent", "cleared",
    "improved", "remission", "in remission", "not present",
    "not active", "no active", "no signs of", "no symptoms of",
    "free of", "negative", "not found", "not detected",
    "no recurrence", "stable, no", "no further",
]

HISTORICAL_PREFIXES = (
    "hx of", "history of", "h/o", "past history of",
    "prior history of", "previous history of", "pmh of",
)

# LOOSENED vs original: only truly permanent/lifelong conditions excluded
# Removed: asthma, atrial fibrillation, bipolar, schizophrenia, epilepsy
# (these CAN drift — e.g. "in remission", "not active this admission")
TRULY_CHRONIC = {
    "diabetes", "hypertension", "ckd", "chronic kidney disease",
    "hiv", "multiple sclerosis", "parkinson", "dementia",
    "rheumatoid arthritis", "lupus", "osteoporosis",
    "hypothyroidism", "hyperthyroidism",
}

# Drift-specific filter: notes must mention both a diagnosis AND a resolved keyword
DRIFT_FILTER_KEYWORDS = ["diagnos", "resolved", "no longer", "ruled out",
                          "negative for", "remission", "improved", "absent",
                          "no evidence", "no signs", "not present"]

# ── Augmentation pools ────────────────────────────────────────────────────────

# Synonym swaps for resolved keywords (for augmentation)
RESOLVED_SYNONYMS = {
    "resolved":       ["cleared", "improved", "no longer present", "in remission"],
    "no longer":      ["not currently", "not present", "absent", "resolved"],
    "ruled out":      ["negative for", "not detected", "not found", "excluded"],
    "negative for":   ["no evidence of", "without", "ruled out", "not found"],
    "denies":         ["reports no", "no longer reports", "without"],
    "no evidence of": ["negative for", "without signs of", "no signs of"],
    "without":        ["free of", "no evidence of", "negative for"],
    "absent":         ["not present", "resolved", "not detected"],
    "cleared":        ["resolved", "improved", "no longer present"],
    "improved":       ["resolved", "stable", "no longer active"],
    "remission":      ["resolved", "not active", "cleared"],
    "in remission":   ["resolved", "not currently active", "cleared"],
    "not present":    ["absent", "resolved", "no longer noted"],
    "not active":     ["resolved", "not present", "in remission"],
}

# Surface form variants for common diagnoses (augmentation)
DIAGNOSIS_SYNONYMS = {
    "pneumonia":           ["pneumonia", "pulmonary infection", "lung infection"],
    "sepsis":              ["sepsis", "systemic infection", "bacteremia"],
    "cellulitis":          ["cellulitis", "skin infection", "soft tissue infection"],
    "urinary tract infection": ["urinary tract infection", "uti", "bladder infection"],
    "uti":                 ["uti", "urinary tract infection", "bladder infection"],
    "dvt":                 ["dvt", "deep vein thrombosis", "venous thrombosis"],
    "deep vein thrombosis": ["deep vein thrombosis", "dvt", "venous clot"],
    "pulmonary embolism":  ["pulmonary embolism", "pe", "lung clot"],
    "pe":                  ["pe", "pulmonary embolism", "lung embolism"],
    "acute kidney injury": ["acute kidney injury", "aki", "acute renal failure"],
    "aki":                 ["aki", "acute kidney injury", "acute renal failure"],
    "anemia":              ["anemia", "low hemoglobin", "iron deficiency anemia"],
    "delirium":            ["delirium", "acute confusion", "altered mental status"],
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def normalize(text: str) -> str:
    return text.lower().strip()

def is_historical(diagnosis: str) -> bool:
    d = normalize(diagnosis)
    return any(d.startswith(p) for p in HISTORICAL_PREFIXES)

def is_truly_chronic(diagnosis: str) -> bool:
    d = normalize(diagnosis)
    return any(c in d for c in TRULY_CHRONIC)

def has_drift_keywords(text: str) -> bool:
    t = text.lower()
    return any(k in t for k in DRIFT_FILTER_KEYWORDS)

def extract_drift_snippet(text: str, diag_key: str, max_chars: int = 600) -> str:
    """Extract snippet centered on the DIAGNOSES section or diagnosis mention."""
    t_upper = text.upper()
    # Prefer DIAGNOSES section
    for marker in ["DIAGNOSES:", "DISCHARGE DIAGNOSIS:", "FINAL DIAGNOSIS:"]:
        idx = t_upper.find(marker)
        if idx != -1:
            return text[idx: idx + max_chars].strip()
    # Fallback: center on diagnosis mention
    idx = text.lower().find(diag_key)
    if idx != -1:
        start = max(0, idx - 100)
        return text[start: start + max_chars].strip()
    return text[:max_chars].strip()

# ── Core drift detector (loosened) ───────────────────────────────────────────

def find_drift(text1: str, text2: str, proximity: int = 600):
    """
    Returns list of drift hits (can be multiple per pair).
    Each hit: {diag, keyword, rationale}
    Loosened vs original:
      - proximity 600 (was 300)
      - skips only truly_chronic (not all chronic)
      - checks ALL resolved keywords (not first match)
      - also checks for keyword BEFORE diag mention (bidirectional)
    """
    diagnoses1  = extract_diagnoses(text1)
    text2_lower = text2.lower()
    hits = []

    for diag in diagnoses1:
        if is_historical(diag) or is_truly_chronic(diag):
            continue
        diag_key = normalize(diag)
        if len(diag_key) < 4:
            continue
        if diag_key not in text2_lower:
            continue

        idx_diag = text2_lower.find(diag_key)

        for kw in RESOLVED_KEYWORDS:
            if kw not in text2_lower:
                continue
            # find ALL occurrences of keyword, not just first
            idx = 0
            while True:
                idx_kw = text2_lower.find(kw, idx)
                if idx_kw == -1:
                    break
                if abs(idx_diag - idx_kw) < proximity:
                    hits.append({
                        "diag": diag,
                        "diag_key": diag_key,
                        "keyword": kw,
                        "rationale": f"'{diag}' noted in note 1 appears '{kw}' in note 2.",
                    })
                    break  # one hit per (diag, kw) pair is enough
                idx = idx_kw + 1

    return hits

# ── Text augmentation ─────────────────────────────────────────────────────────

def augment_record(record: dict, aug_factor: int) -> list:
    """
    Generate up to aug_factor augmented copies of a drift record.
    Strategies:
      1. Swap resolved keyword with synonym
      2. Swap diagnosis surface form with synonym
      3. Combine both swaps
    """
    augmented = []
    input_text = record["input"]
    label = record["label"]
    diag = label.get("diag_key", "")
    kw   = label.get("keyword", "")

    variants = set()

    # Strategy 1: resolved keyword swap
    if kw in RESOLVED_SYNONYMS:
        for syn in RESOLVED_SYNONYMS[kw]:
            if syn != kw:
                new_input = input_text.replace(kw, syn, 1)
                if new_input != input_text:
                    variants.add(new_input)

    # Strategy 2: diagnosis surface form swap
    if diag in DIAGNOSIS_SYNONYMS:
        for syn in DIAGNOSIS_SYNONYMS[diag]:
            if syn != diag:
                new_input = input_text.replace(diag, syn, 1)
                if new_input != input_text:
                    variants.add(new_input)

    # Strategy 3: combine (kw swap + diag swap)
    if kw in RESOLVED_SYNONYMS and diag in DIAGNOSIS_SYNONYMS:
        kw_syn   = random.choice(RESOLVED_SYNONYMS[kw])
        diag_syn = random.choice(DIAGNOSIS_SYNONYMS[diag])
        new_input = input_text.replace(kw, kw_syn, 1).replace(diag, diag_syn, 1)
        if new_input != input_text:
            variants.add(new_input)

    # Pick up to aug_factor variants
    chosen = random.sample(list(variants), min(aug_factor, len(variants)))
    for v in chosen:
        aug_rec = copy.deepcopy(record)
        aug_rec["input"] = v
        aug_rec["augmented"] = True
        augmented.append(aug_rec)

    return augmented

# ── Load MIMIC data ───────────────────────────────────────────────────────────
print("Loading admissions...")
admissions = pd.read_csv(
    os.path.join(args.raw, "admissions.csv.gz"),
    compression="gzip",
    usecols=["subject_id", "hadm_id", "admittime"],
)
admissions["admittime"] = pd.to_datetime(admissions["admittime"])
admissions = admissions.sort_values(["subject_id", "admittime"])

print("Loading discharge notes (this may take ~1-2 min)...")
notes = pd.read_csv(
    os.path.join(args.raw, "discharge.csv.gz"),
    compression="gzip",
    usecols=["subject_id", "hadm_id", "text"],
)

# Filter: only notes likely to contain drift-relevant content
print("Filtering notes for drift keywords...")
mask  = notes["text"].apply(has_drift_keywords)
notes = notes[mask].copy()
print(f"Notes after filter: {len(notes):,} / {mask.shape[0]:,}")

# ── Index ─────────────────────────────────────────────────────────────────────
print("Indexing patients...")
notes_idx = notes.groupby("subject_id")
adm_idx   = admissions.groupby("subject_id")

multi_adm = admissions.groupby("subject_id").filter(lambda x: len(x) >= 2)
patient_ids = [
    pid for pid in multi_adm["subject_id"].unique()
    if pid in notes_idx.groups
]
random.shuffle(patient_ids)
print(f"Eligible patients: {len(patient_ids):,}")

# ── Mine drift pairs ──────────────────────────────────────────────────────────
real_examples  = []   # mined from MIMIC
aug_examples   = []   # augmented copies

print(f"\nMining drift pairs (proximity={args.proximity}, max_gap={args.max_gap})...")

for pid in tqdm(patient_ids, desc="Patients"):
    if len(real_examples) >= args.n:
        break

    try:
        pat_adms  = adm_idx.get_group(pid).sort_values("admittime")
        pat_notes = notes_idx.get_group(pid)
        hadm_ids  = pat_adms["hadm_id"].tolist()

        # Slide window with gap up to max_gap (not just consecutive)
        for i in range(len(hadm_ids) - 1):
            if len(real_examples) >= args.n:
                break

            for gap in range(1, min(args.max_gap + 1, len(hadm_ids) - i)):
                j = i + gap
                if j >= len(hadm_ids):
                    break

                h1 = hadm_ids[i]
                h2 = hadm_ids[j]

                rows1 = pat_notes[pat_notes["hadm_id"] == h1]["text"]
                rows2 = pat_notes[pat_notes["hadm_id"] == h2]["text"]

                if rows1.empty or rows2.empty:
                    continue

                text1 = str(rows1.iloc[0])
                text2 = str(rows2.iloc[0])

                if len(text1) < 100 or len(text2) < 100:
                    continue

                hits = find_drift(text1, text2, proximity=args.proximity)
                if not hits:
                    continue

                # Use first hit for the record label
                hit = hits[0]

                snippet1 = extract_drift_snippet(text1, hit["diag_key"])
                snippet2 = extract_drift_snippet(text2, hit["diag_key"])

                record = {
                    "subject_id": int(pid),
                    "hadm_pair":  [int(h1), int(h2)],
                    "admission_gap": gap,
                    "input": (
                        f"clinical contradiction detection:\n"
                        f"Note 1: {snippet1}\n"
                        f"Note 2: {snippet2}"
                    ),
                    "output": (
                        f"contradiction:True type:diagnosis_drift"
                    ),
                    "label": {
                        "contradiction": True,
                        "type": "diagnosis_drift",
                        "rationale": hit["rationale"],
                        "diag_key": hit["diag_key"],
                        "keyword": hit["keyword"],
                    },
                    "augmented": False,
                }
                real_examples.append(record)

                # Augment immediately if requested
                if args.augment:
                    aug = augment_record(record, args.aug_factor)
                    aug_examples.extend(aug)

                break  # one pair per (i,j) gap — don't double count

    except Exception:
        continue

print(f"\nReal drift examples mined: {len(real_examples)}")
print(f"Augmented copies generated: {len(aug_examples)}")
total = len(real_examples) + len(aug_examples)
print(f"Total drift examples: {total}")

if len(real_examples) < args.n and not args.augment:
    print(f"\nWARNING: Only mined {len(real_examples)} real examples (target {args.n}).")
    print("Re-run with --augment to multiply. Example:")
    print(f"  python scripts/generate_drift_data.py --n {args.n} --augment --aug-factor 4")

# ── Write output ──────────────────────────────────────────────────────────────
all_examples = real_examples + aug_examples
random.shuffle(all_examples)

with open(args.out, "w") as f:
    for rec in all_examples:
        f.write(json.dumps(rec) + "\n")

print(f"\nSaved {len(all_examples)} drift examples to {args.out}")
print("\nNext step — merge with existing dataset:")
print("  cat data/contradiction_dataset.jsonl data/drift_augmented.jsonl \\")
print("      > data/contradiction_dataset_v2.jsonl")
print("\nThen retrain type classifier:")
print("  python scripts/deberta_classifier.py --task type \\")
print("      --data data/contradiction_dataset_v2.jsonl")
print("\nDone.")