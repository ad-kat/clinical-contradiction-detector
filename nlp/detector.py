"""
detector.py
Cross-encounter contradiction detection for ClinicalContradiction.

Architecture (as of May 2026):
─────────────────────────────
  Stage 1 — DistilBERT classifier gate (~7ms/pair, CPU)
      ↓ confidence ≥ 0.60 → proceed
      ↓ confidence < 0.60 → skip this note pair (no contradiction)

  Stage 2 — LLM extraction (Groq/Llama-3.3-70b, ~1-3s/note)
      ↓ extracts structured facts: allergies, medications, diagnoses

  Stage 3 — Rule-based detectors
      ↓ ALLERGY_MEDICATION_CONFLICT — exact + drug-class matching
      ↓ DIAGNOSIS_DRIFT — resolved/negated diagnosis detection

  Stage 4 — ML severity scoring
      ↓ feature-weighted confidence score per contradiction
      ↓ maps score → HIGH / MEDIUM / LOW severity

The classifier is a student model distilled from the teacher pipeline
(Stage 2-4). Using it as a gate makes ~140x speedup real in production:
most note pairs never hit the Groq API.

Detector types:
  - ALLERGY_MEDICATION_CONFLICT
  - DIAGNOSIS_DRIFT
"""

from __future__ import annotations

import re
import logging
from itertools import combinations

from nlp.llm_extractor import extract_all
from nlp.classifier import get_classifier

logger = logging.getLogger(__name__)

# ── classifier gate config ────────────────────────────────────────────────────
# note pairs below this confidence are skipped (no LLM call made)
CLASSIFIER_GATE_THRESHOLD = 0.60

# when classifier is unavailable (e.g. model dir missing), fall through to
# full pipeline for every pair — degraded but functional
CLASSIFIER_AVAILABLE = None  # resolved lazily on first call


# chronic conditions that can't truly resolve — flag differently
CHRONIC_CONDITIONS: set[str] = {
    # metabolic
    "diabetes", "diabetes mellitus", "type 1 diabetes", "type 2 diabetes",
    "hypothyroidism", "hyperthyroidism", "obesity", "hyperlipidemia",
    "dyslipidemia", "hyperuricemia", "gout", "metabolic syndrome",
    # cardiovascular
    "hypertension", "heart failure", "chf", "coronary artery disease", "cad",
    "atrial fibrillation", "afib", "cardiomyopathy", "peripheral artery disease",
    "pad", "deep vein thrombosis", "dvt", "pulmonary hypertension",
    # pulmonary
    "copd", "chronic obstructive pulmonary disease", "asthma",
    "pulmonary fibrosis", "interstitial lung disease", "ild",
    "obstructive sleep apnea", "osa",
    # renal/hepatic
    "chronic kidney disease", "ckd", "end-stage renal disease", "esrd",
    "nephrotic syndrome", "cirrhosis", "hepatitis b", "hepatitis c", "hcv",
    "non-alcoholic fatty liver", "nafld", "nash",
    # neuro/psych
    "epilepsy", "seizure disorder", "multiple sclerosis", "ms",
    "parkinson", "alzheimer", "dementia", "bipolar", "schizophrenia",
    "major depressive disorder", "mdd", "ptsd", "anxiety disorder",
    "obsessive-compulsive disorder", "ocd", "adhd",
    # infectious/immunological
    "hiv", "aids", "tuberculosis", "tb",
    "rheumatoid arthritis", "ra", "lupus", "sle",
    "inflammatory bowel disease", "ibd", "crohn", "ulcerative colitis",
    "celiac", "ankylosing spondylitis", "psoriasis",
    # onco (treated, not cured)
    "cancer", "carcinoma", "lymphoma", "leukemia", "myeloma",
    # misc
    "chronic pain", "fibromyalgia", "osteoarthritis", "osteoporosis",
    "sickle cell", "hemophilia", "thalassemia",
}

HISTORICAL_PREFIXES: tuple[str, ...] = (
    "hx of", "history of", "h/o", "past history of",
    "prior history of", "previous history of", "pmh of",
    "past medical history of", "known history of",
)

ACTIVE_CONTEXT_PHRASES: tuple[str, ...] = (
    "currently", "active", "ongoing", "persistent", "poorly controlled",
    "well controlled", "managed with", "on treatment for", "continues to have",
    "presents with", "admitted for", "exacerbation of",
)

RESOLVED_KEYWORDS: list[str] = [
    "resolved", "no longer", "ruled out", "negative for",
    "denies", "no evidence of", "without", "absent", "cleared",
]


# ── normalisation helpers ─────────────────────────────────────────────────────

def normalize(text: str) -> str:
    return text.lower().strip()


def normalize_diagnosis(diagnosis: str) -> str:
    d = normalize(diagnosis)
    for prefix in HISTORICAL_PREFIXES:
        if d.startswith(prefix):
            d = d[len(prefix):].strip()
    return d


def is_chronic(diagnosis: str) -> bool:
    d = normalize(diagnosis)
    return any(c in d for c in CHRONIC_CONDITIONS)


def is_historical(diagnosis: str) -> bool:
    d = normalize(diagnosis)
    return any(d.startswith(prefix) for prefix in HISTORICAL_PREFIXES)


def context_confirms_active(diagnosis: str, note_text: str) -> bool:
    diag_key = normalize_diagnosis(diagnosis)
    text_lower = note_text.lower()
    for match in re.finditer(re.escape(diag_key), text_lower):
        start = max(0, match.start() - 100)
        end = min(len(text_lower), match.end() + 100)
        window = text_lower[start:end]
        if any(phrase in window for phrase in ACTIVE_CONTEXT_PHRASES):
            return True
    return False


# ── chronic filtering ─────────────────────────────────────────────────────────

def should_skip_for_drift(diagnosis: str, note_text: str) -> bool:
    if is_historical(diagnosis):
        return True
    if is_chronic(diagnosis):
        if not context_confirms_active(diagnosis, note_text):
            return True
    return False


def is_chronic_reappearance(diagnosis: str, later_notes: list[dict]) -> bool:
    diag_key = normalize_diagnosis(diagnosis)
    for note in later_notes:
        text_lower = note["text"].lower()
        if diag_key in text_lower and context_confirms_active(diagnosis, note["text"]):
            return True
    return False


# ── severity scoring ──────────────────────────────────────────────────────────

_W = {
    "allergy_exact_match":       0.40,
    "allergy_class_match":       0.30,
    "multiple_encounters_gap":   0.15,
    "allergy_in_problem_list":   0.10,
    "high_risk_drug_class":      0.15,
    "chronic_condition":         0.20,
    "reappears_after_resolved":  0.35,
    "keyword_strength":          0.20,
    "multi_encounter_drift":     0.15,
    "diagnosis_in_problem_list": 0.10,
}

HIGH_RISK_DRUG_CLASSES: dict[str, list[str]] = {
    "penicillin": [
        "amoxicillin", "ampicillin", "piperacillin", "nafcillin",
        "oxacillin", "dicloxacillin", "flucloxacillin", "augmentin",
        "amoxicillin-clavulanate", "piperacillin-tazobactam",
    ],
    "cephalosporin": [
        "cephalexin", "cefazolin", "ceftriaxone", "cefepime",
        "cefdinir", "cefuroxime", "ceftazidime",
    ],
    "sulfa": [
        "trimethoprim-sulfamethoxazole", "sulfamethoxazole", "bactrim",
        "sulfadiazine", "sulfasalazine",
    ],
    "nsaid": [
        "ibuprofen", "naproxen", "ketorolac", "meloxicam", "celecoxib",
        "indomethacin", "diclofenac", "aspirin",
    ],
    "opioid": [
        "morphine", "oxycodone", "hydrocodone", "fentanyl", "codeine",
        "tramadol", "hydromorphone", "methadone", "buprenorphine",
    ],
    "contrast": ["iodine", "contrast dye", "gadolinium", "omnipaque", "visipaque"],
    "ace inhibitor": [
        "lisinopril", "enalapril", "ramipril", "benazepril",
        "captopril", "quinapril", "perindopril",
    ],
}

KEYWORD_STRENGTH: dict[str, float] = {
    "ruled out":      1.0,
    "negative for":   0.9,
    "no evidence of": 0.85,
    "resolved":       0.75,
    "no longer":      0.70,
    "absent":         0.65,
    "cleared":        0.60,
    "denies":         0.50,
    "without":        0.40,
}


def _get_drug_class(drug_name: str) -> str | None:
    d = normalize(drug_name).split()[0]
    for cls, members in HIGH_RISK_DRUG_CLASSES.items():
        if d in members or any(m.startswith(d) for m in members):
            return cls
    return None


def _allergy_class_conflict(allergy: str, medication: str) -> bool:
    a_key = normalize(allergy).split()[0]
    m_cls = _get_drug_class(medication)
    if m_cls and a_key in m_cls:
        return True
    if a_key in HIGH_RISK_DRUG_CLASSES:
        meds_in_class = HIGH_RISK_DRUG_CLASSES[a_key]
        m_key = normalize(medication).split()[0]
        return any(m_key in m or m.startswith(m_key) for m in meds_in_class)
    return False


def score_allergy_conflict(conflict: dict, all_notes: list[dict]) -> tuple[float, str]:
    score = 0.0
    allergy = conflict.get("allergy", "")
    medication = conflict.get("medication", "")
    allergy_admission = conflict.get("allergy_noted_in")
    med_admission = conflict.get("medication_prescribed_in")

    if normalize(allergy) == normalize(medication.split()[0]):
        score += _W["allergy_exact_match"]
    if _allergy_class_conflict(allergy, medication):
        score += _W["allergy_class_match"]
    if allergy_admission and med_admission and allergy_admission != med_admission:
        score += _W["multiple_encounters_gap"]

    med_key = normalize(medication).split()[0]
    for note in all_notes:
        if note.get("hadm_id") == med_admission:
            text_lower = note["text"].lower()
            if "allerg" in text_lower and med_key in text_lower:
                score += _W["allergy_in_problem_list"]
                break

    if _get_drug_class(medication) is not None:
        score += _W["high_risk_drug_class"]

    score = min(score, 1.0)
    return round(score, 3), _score_to_severity(score, base="HIGH")


def score_diagnosis_drift(
    drift: dict,
    all_notes: list[dict],
    sorted_notes: list[dict],
) -> tuple[float, str]:
    score = 0.0
    diagnosis = drift.get("diagnosis", "")
    conflict_admission = drift.get("conflict_in")
    first_admission = drift.get("first_noted_in")
    keyword_used = drift.get("_keyword", "resolved")

    if is_chronic(diagnosis):
        score += _W["chronic_condition"]

    conflict_idx = next(
        (i for i, n in enumerate(sorted_notes) if n.get("hadm_id") == conflict_admission),
        len(sorted_notes),
    )
    later_notes = sorted_notes[conflict_idx + 1:]
    if is_chronic_reappearance(diagnosis, later_notes):
        score += _W["reappears_after_resolved"]

    kw_strength = KEYWORD_STRENGTH.get(keyword_used, 0.5)
    score += _W["keyword_strength"] * kw_strength

    if first_admission and conflict_admission:
        ids_between = [
            n["hadm_id"] for n in sorted_notes
            if n.get("hadm_id") not in (first_admission, conflict_admission)
        ]
        gap = len(set(ids_between))
        score += _W["multi_encounter_drift"] * min(gap / 3.0, 1.0)

    diag_key = normalize_diagnosis(diagnosis)
    for note in all_notes:
        if note.get("hadm_id") == first_admission:
            text_lower = note["text"].lower()
            section_match = re.search(
                r"(problem list|impression|assessment|diagnosis)[:\s]",
                text_lower
            )
            if section_match:
                window = text_lower[section_match.start():section_match.start() + 500]
                if diag_key in window:
                    score += _W["diagnosis_in_problem_list"]
                    break

    score = min(score, 1.0)
    return round(score, 3), _score_to_severity(score, base="MEDIUM")


def _score_to_severity(score: float, base: str) -> str:
    if score >= 0.70:
        return "HIGH"
    elif score >= 0.40:
        return "MEDIUM"
    else:
        return "LOW"


# ── Stage 1: classifier gate ──────────────────────────────────────────────────

def _classifier_gate(notes: list[dict]) -> list[dict]:
    """
    Run DistilBERT classifier on all note pairs.
    Return only the notes that belong to pairs where at least one pair
    suggests a contradiction (confidence >= threshold).

    This prevents Stage 2 (LLM extraction) from running on notes that
    the classifier is confident contain no contradictions.

    If the classifier is unavailable, returns all notes unchanged
    (graceful degradation to full pipeline).
    """
    global CLASSIFIER_AVAILABLE

    # resolve availability once
    if CLASSIFIER_AVAILABLE is None:
        clf = get_classifier()
        CLASSIFIER_AVAILABLE = clf.is_available()
        if not CLASSIFIER_AVAILABLE:
            logger.warning(
                "Classifier model not found at %s — running full pipeline on all notes",
                clf.model_dir,
            )

    if not CLASSIFIER_AVAILABLE:
        return notes  # degraded mode: process everything

    clf = get_classifier()
    sorted_notes = sorted(notes, key=lambda x: x.get("charttime") or "")

    if len(sorted_notes) < 2:
        return sorted_notes  # nothing to compare

    # check all ordered pairs; keep notes involved in any flagged pair
    flagged_hadm_ids: set = set()
    pair_results: list[dict] = []

    for note_a, note_b in combinations(sorted_notes, 2):
        try:
            result = clf.predict(note_a["text"], note_b["text"])
        except Exception as e:
            logger.warning("Classifier predict failed — disabling gate, falling back to full pipeline: %s", e)
            CLASSIFIER_AVAILABLE = False
            return notes
        pair_results.append({
            "hadm_a": note_a.get("hadm_id"),
            "hadm_b": note_b.get("hadm_id"),
            **result,
        })
        if result["is_contradiction"]:
            flagged_hadm_ids.add(note_a.get("hadm_id"))
            flagged_hadm_ids.add(note_b.get("hadm_id"))

    if not flagged_hadm_ids:
        logger.debug("Classifier gate: no contradictions detected — skipping LLM extraction")
        return []  # empty → detect_all_contradictions returns []

    kept = [n for n in sorted_notes if n.get("hadm_id") in flagged_hadm_ids]
    skipped = len(sorted_notes) - len(kept)
    if skipped:
        logger.info(
            "Classifier gate: kept %d/%d notes (skipped %d, saved ~%d Groq calls)",
            len(kept), len(sorted_notes), skipped, skipped,
        )
    return kept


# ── Stage 2: LLM extraction ───────────────────────────────────────────────────

def extract_all_notes(notes: list[dict]) -> list[dict]:
    """Run LLM extraction once per note and cache results on the note dict."""
    return [
        {**note, "_facts": extract_all(note["text"])}
        for note in notes
    ]


# ── Stage 3: rule-based detectors ────────────────────────────────────────────

def detect_allergy_medication_conflict(extracted: list[dict]) -> list[dict]:
    """
    Finds cases where a medication is prescribed despite a documented allergy.
    Includes drug-class matching (e.g. penicillin allergy + amoxicillin).
    """
    sorted_notes = sorted(extracted, key=lambda x: x.get("charttime") or "")

    allergy_sources: dict[str, dict] = {}
    for note in sorted_notes:
        for allergy in note["_facts"]["allergies"]:
            key = normalize(allergy)
            if key not in allergy_sources:
                allergy_sources[key] = {"hadm_id": note["hadm_id"], "raw": allergy}

    seen: set[tuple] = set()
    conflicts: list[dict] = []

    for note in sorted_notes:
        for med in note["_facts"]["medications"]:
            med_key = normalize(med.split()[0])
            for allergy_key, source in allergy_sources.items():
                exact_hit = allergy_key in med_key or med_key in allergy_key
                class_hit = _allergy_class_conflict(source["raw"], med)

                if not (exact_hit or class_hit):
                    continue

                dedup_key = (allergy_key, med_key)
                if dedup_key in seen:
                    continue
                seen.add(dedup_key)

                conflict = {
                    "type": "ALLERGY_MEDICATION_CONFLICT",
                    "severity": "HIGH",
                    "confidence": None,
                    "allergy": source["raw"],
                    "allergy_noted_in": source["hadm_id"],
                    "medication": med,
                    "medication_prescribed_in": note["hadm_id"],
                    "match_type": "class" if (class_hit and not exact_hit) else "exact",
                    "explanation": (
                        f"'{med}' was prescribed but '{source['raw']}' is listed as an allergy."
                        if exact_hit else
                        f"'{med}' belongs to the same drug class as documented allergy '{source['raw']}'."
                    ),
                }

                score, revised_severity = score_allergy_conflict(conflict, sorted_notes)
                conflict["confidence"] = score
                conflict["severity"] = revised_severity
                conflicts.append(conflict)

    return conflicts


def detect_diagnosis_drift(extracted: list[dict]) -> list[dict]:
    """
    Finds cases where a previously noted diagnosis is described as
    resolved/negated in a later encounter.
    """
    sorted_notes = sorted(extracted, key=lambda x: x.get("charttime") or "")

    seen_diagnoses: dict[str, dict] = {}
    for note in sorted_notes:
        for diagnosis in note["_facts"]["diagnoses"]:
            if should_skip_for_drift(diagnosis, note["text"]):
                continue
            key = normalize_diagnosis(diagnosis)
            if key not in seen_diagnoses:
                seen_diagnoses[key] = {"hadm_id": note["hadm_id"], "raw": diagnosis}

    seen: set[tuple] = set()
    drift_list: list[dict] = []

    for note in sorted_notes:
        text_lower = note["text"].lower()
        for key, source in seen_diagnoses.items():
            if note["hadm_id"] == source["hadm_id"]:
                continue
            for keyword, strength in KEYWORD_STRENGTH.items():
                if keyword in text_lower and key in text_lower:
                    dedup_key = (key, note["hadm_id"])
                    if dedup_key in seen:
                        continue
                    seen.add(dedup_key)

                    drift = {
                        "type": "DIAGNOSIS_DRIFT",
                        "severity": "MEDIUM",
                        "confidence": None,
                        "diagnosis": source["raw"],
                        "first_noted_in": source["hadm_id"],
                        "conflict_in": note["hadm_id"],
                        "resolution_keyword": keyword,
                        "_keyword": keyword,
                        "is_chronic": is_chronic(source["raw"]),
                        "explanation": (
                            f"'{source['raw']}' was previously noted but appears "
                            f"'{keyword}' in a later encounter."
                        ),
                    }

                    score, revised_severity = score_diagnosis_drift(
                        drift, sorted_notes, sorted_notes
                    )
                    drift["confidence"] = score
                    drift["severity"] = revised_severity
                    drift.pop("_keyword", None)
                    drift_list.append(drift)
                    break

    return drift_list


# ── main entry point ──────────────────────────────────────────────────────────

def detect_all_contradictions(notes: list[dict]) -> list[dict]:
    """
    Full pipeline: classifier gate → LLM extraction → rule-based detection → scoring.

    Stage 1 (classifier gate) filters note pairs that are unlikely to contain
    contradictions, saving ~140x latency vs running the LLM on everything.
    Stage 2-4 run only on notes the classifier flagged.
    """
    if not notes:
        return []

    # ── Stage 1: classifier gate ──────────────────────────────────────────────
    gated_notes = _classifier_gate(notes)
    if not gated_notes:
        return []  # classifier confident there are no contradictions

    # ── Stage 2: LLM extraction (only on gated notes) ────────────────────────
    extracted = extract_all_notes(gated_notes)

    # ── Stage 3 + 4: rule-based detection + severity scoring ─────────────────
    contradictions: list[dict] = []
    contradictions += detect_allergy_medication_conflict(extracted)
    contradictions += detect_diagnosis_drift(extracted)

    severity_rank = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    contradictions.sort(
        key=lambda c: (
            severity_rank.get(c.get("severity", "LOW"), 2),
            -(c.get("confidence") or 0.0),
        )
    )

    return contradictions