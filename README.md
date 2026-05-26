# ClinicalContradiction

**EHR Inconsistency Detection System · MIMIC-IV**

A clinical NLP system that detects cross-encounter inconsistencies in longitudinal Electronic Health Records (EHR) data — flagging patient safety risks like allergy-medication conflicts and diagnosis drift across hospital admissions.

🔗 **[Live Demo](https://clinical-contradiction-detector.onrender.com/dashboard)** · [GitHub](https://github.com/ad-kat/clinical-contradiction-detector) · [Model on HuggingFace](https://huggingface.co/ad-kat/clinical-contradiction-detector)

> ⚠️ The public demo runs on fully synthetic patients only, in compliance with MIMIC-IV DUA and HIPAA regulations. Real MIMIC-IV data is processed locally under PhysioNet credentialed access, obtained after completing CITI human subjects training.

---

## Problem

When patients have multiple hospital admissions, their records accumulate silent contradictions — a drug prescribed despite a documented allergy, a chronic diagnosis marked resolved then reappearing, conditions noted in one encounter never acknowledged in the next. These inconsistencies cause real harm and no automated system catches them at scale.

---

## What It Does

Given a patient's longitudinal discharge notes, ClinicalContradiction:

1. **Gates note pairs** using a fine-tuned DistilBERT classifier (~1.5ms) — pairs below confidence threshold skip the LLM entirely
2. **Extracts structured facts** — allergies, medications, and diagnoses — from free-text discharge summaries via Groq/Llama-3.3-70b (only on flagged pairs)
3. **Detects contradictions** across encounters:
   - `ALLERGY_MEDICATION_CONFLICT` (HIGH severity) — a drug is prescribed despite a documented allergy, including drug-class matching (e.g. penicillin allergy + amoxicillin)
   - `DIAGNOSIS_DRIFT` (MEDIUM severity) — a previously active condition is later negated or resolved without clinical justification
4. **Scores severity** using a feature-weighted confidence layer (hand-tuned logistic regression analog)
5. **Surfaces** findings via a FastAPI backend and dashboard

---

## Results

| Task | Model | F1 | Latency (avg) | Speedup vs Llama-3.3-70b |
|---|---|---|---|---|
| Binary (contradiction yes/no) | DistilBERT | **0.868** | 1.5 ms | ~140x |
| Type classification (3-class) | DistilBERT | **0.856** macro | 0.4 ms | ~150x |

Trained on 11,104 examples derived from real MIMIC-IV v3.1 data via knowledge distillation (145,914 patients, 331,793 discharge notes). Metrics are reproducible — run `python scripts/evaluate_classifier.py --task both` against the committed model weights.

**Per-class breakdown (type task, val set):**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| none | 0.91 | 0.94 | 0.92 | ~890 |
| allergy_medication | 0.89 | 0.87 | 0.88 | ~150 |
| diagnosis_drift | 0.78 | 0.73 | 0.75 | ~70 |

Type F1 improved from 0.629 (v1 dataset, 8,358 examples) to 0.856 after targeted augmentation of the underrepresented `diagnosis_drift` class using `data/drift_augmented.jsonl`.

---

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│                   DATA LAYER (local only)                │
│           MIMIC-IV discharge notes · 331K records        │
└────────────────────────────┬─────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────┐
│           STAGE 1 — DISTILBERT CLASSIFIER GATE           │
│         Fine-tuned on 11,104 distilled examples          │
│              ~1.5ms per pair · runs on CPU/GPU           │
│   confidence ≥ 0.60 → proceed   confidence < 0.60 → skip │
└────────────────────────────┬─────────────────────────────┘
                             │ (flagged pairs only)
                             ▼
┌──────────────────────────────────────────────────────────┐
│           STAGE 2 — LLM EXTRACTION (Groq/Llama)          │
│         Extracts allergies · medications · diagnoses     │
│            Only runs on classifier-flagged pairs         │
│              ~1-3s per note · Groq API call              │
└────────────────────────────┬─────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────┐
│            STAGE 3 — RULE-BASED DETECTORS                │
│   ALLERGY_MEDICATION_CONFLICT — exact + drug-class match │
│   DIAGNOSIS_DRIFT — chronic-aware negation detection     │
└────────────────────────────┬─────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────┐
│           STAGE 4 — SEVERITY SCORING                     │
│      Feature-weighted confidence → HIGH / MEDIUM / LOW   │
└────────────────────────────┬─────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────┐
│                    FASTAPI BACKEND                       │
│         PostgreSQL · REST endpoints · Docker             │
└───────────────┬──────────────────────┬───────────────────┘
                │                      │
                ▼                      ▼
   ┌─────────────────────┐  ┌──────────────────────────┐
   │   LOCAL DASHBOARD   │  │    PUBLIC DEMO (Render)  │
   │  real MIMIC-IV data │  │  synthetic patients only │
   └─────────────────────┘  └──────────────────────────┘
```

The classifier gate is the key architectural decision: the DistilBERT student model (distilled from the Groq/Llama teacher pipeline) screens all note pairs in ~1.5ms. Only pairs it flags as contradictions proceed to the expensive LLM extraction stage. This makes the ~140x speedup claim real in production — most note pairs never hit the Groq API.

---

## Model on HuggingFace

The fine-tuned DistilBERT classifier is hosted publicly on HuggingFace:

**[ad-kat/clinical-contradiction-detector](https://huggingface.co/ad-kat/clinical-contradiction-detector)**

HuggingFace hosting was necessary for two reasons:
1. The model weights (`model.safetensors`, 268MB) exceed GitHub's 100MB file size limit. While Git LFS handles this for the repo, HuggingFace is the standard distribution channel for ML models and makes the weights accessible to anyone without requiring git-lfs to be configured locally.
2. It enables future `from_pretrained("ad-kat/clinical-contradiction-detector")` loading directly in code — the standard pattern for sharing and reusing transformer models.

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification

tokenizer = AutoTokenizer.from_pretrained("ad-kat/clinical-contradiction-detector")
model = AutoModelForSequenceClassification.from_pretrained("ad-kat/clinical-contradiction-detector")
```

---

## Model Selection: From Flan-T5 to DeBERTa to DistilBERT

The final DistilBERT classifier is the result of two failed attempts with other architectures. This section documents the reasoning and failures honestly, since the pivot decisions are as technically meaningful as the final results.

### Attempt 1 — Flan-T5-small with LoRA (deprecated)

The initial design used `google/flan-t5-small` fine-tuned with LoRA (PEFT, r=8) for seq2seq contradiction classification. This failed for fundamental architectural reasons:

- Flan-T5 is a seq2seq model — it generates output tokens rather than computing a classification logit. This makes it fragile: the model must generate exactly `"contradiction:True type:allergy_medication"` to be considered correct. Any token deviation counts as wrong.
- On a GTX 1650 Ti (4GB VRAM), fp16 caused NaN loss throughout training due to the T5 architecture's sensitivity to mixed precision. Disabling fp16 made training prohibitively slow (~4+ hours) with no convergence.
- After 4 separate debugging attempts, the model collapsed to predicting `"none"` for every input — contradiction F1: 0.000.

The script is preserved at `scripts/finetune_flan_t5.py` for reference.

### Attempt 2 — DeBERTa-v3-small (abandoned)

`microsoft/deberta-v3-small` was the natural next choice — a discriminative encoder with state-of-the-art NLU performance. Its disentangled attention mechanism produces large intermediate activations that overflow in fp16 on the GTX 1650 Ti, and collapsed to predicting the majority class in fp32 regardless of learning rate, warmup schedule, gradient clipping, or class weighting. Three runs, identical failure curves.

### Final — DistilBERT (distilbert-base-uncased)

`distilbert-base-uncased` (66M parameters) is architecturally simpler than DeBERTa — standard dot-product attention is numerically stable in fp16 on any CUDA-capable GPU. Trained in ~100 min on GTX 1650 Ti.

**Trade-offs vs DeBERTa:** DeBERTa-v3-small would likely achieve F1 ~0.77-0.80 on this task on a GPU with ≥8GB VRAM — it was the right model on the wrong hardware.

**Trade-offs vs Groq/Llama-3.3-70b:** Llama has far higher recall on free-text and handles edge cases DistilBERT cannot. DistilBERT is ~140x faster and has zero API cost, making it viable as a screening gate for batch processing.

---

## Stack

| Layer | Technology |
|---|---|
| NLP / Extraction | spaCy, regex, Groq/Llama-3.3-70b |
| ML Classifier | DistilBERT (distilbert-base-uncased), PyTorch, HuggingFace Transformers |
| Backend | Python, FastAPI, SQLAlchemy |
| Database | PostgreSQL |
| Infrastructure | Docker, docker-compose, GitHub Actions CI |
| Deployment | Render.com (demo) · HuggingFace Hub (model weights) |

---

## Project Structure

```
clinical-contradiction-detector/
├── api/
│   └── main.py                        # FastAPI app — 8 endpoints + classifier warm-up
├── nlp/
│   ├── classifier.py                  # DistilBERT singleton loader + inference gate
│   ├── detector.py                    # 4-stage pipeline (gate → LLM → rules → scoring)
│   ├── extractor.py                   # Rule-based spaCy/regex extractor
│   └── llm_extractor.py               # Groq/Llama LLM extractor
├── scripts/
│   ├── evaluate_classifier.py         # Reproduces eval metrics from saved model weights
│   ├── generate_training_data.py      # Distillation dataset generator (MIMIC-IV local only)
│   ├── generate_drift_data.py         # Drift augmentation for underrepresented class
│   ├── deberta_classifier.py          # DistilBERT fine-tuning script
│   └── finetune_flan_t5.py            # DEPRECATED — kept for reference
├── data/
│   ├── contradiction_dataset.jsonl    # 8,358 examples (v1)
│   ├── contradiction_dataset_v2.jsonl # 11,104 examples (v2, used for final training)
│   └── drift_augmented.jsonl          # 2,746 augmented diagnosis_drift examples
├── models/
│   └── deberta-clinical/              # Final model weights + eval results (Git LFS)
│       ├── model.safetensors          # 268MB — tracked via Git LFS
│       ├── eval_results_binary.json   # F1=0.868, latency=1.5ms
│       └── eval_results_type.json     # F1=0.856 macro, latency=0.4ms
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## Quickstart (Demo Mode)

```bash
git clone https://github.com/ad-kat/clinical-contradiction-detector
cd clinical-contradiction-detector
docker-compose up --build
# Visit http://localhost:8000/dashboard
```

Demo mode runs with fully synthetic patients — no MIMIC-IV data required.

---

## Local Setup (Full MIMIC-IV Pipeline)

> Requires credentialed PhysioNet access and CITI certification.

### 1. Clone and install

```bash
git clone https://github.com/ad-kat/clinical-contradiction-detector
cd clinical-contradiction-detector
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Set up PostgreSQL

```bash
sudo service postgresql start
psql -U postgres -c "CREATE DATABASE clinical_contradiction;"
psql -U postgres -c "CREATE USER adri WITH PASSWORD 'yourpassword';"
psql -U postgres -c "GRANT ALL PRIVILEGES ON DATABASE clinical_contradiction TO adri;"
```

### 3. Configure environment

```bash
cp .env.example .env
# Fill in:
# DATABASE_URL=postgresql://adri:yourpassword@localhost/clinical_contradiction
# GROQ_API_KEY=your_groq_api_key
```

### 4. Download MIMIC-IV data

After signing the DUA, download into `data/raw/` from PhysioNet:

- `physionet.org/content/mimiciv/3.1/hosp/` → `admissions.csv.gz`, `patients.csv.gz`, `diagnoses_icd.csv.gz`, `prescriptions.csv.gz`
- `physionet.org/content/mimic-iv-note/2.2/note/` → `discharge.csv.gz`

### 5. Load, run, open

```bash
python scripts/load_data.py
uvicorn api.main:app --reload
# Visit http://127.0.0.1:8000/dashboard
```

---

## Reproducing Eval Metrics

```bash
# Reproduces eval_results_binary.json and eval_results_type.json from saved weights
python scripts/evaluate_classifier.py --task both
```

---

## Training the Classifier

```bash
# Generate training data (rule-based teacher labels note pairs — no Groq calls)
python scripts/generate_training_data.py --n 12000

# Train type classifier (none / allergy_medication / diagnosis_drift)
python scripts/deberta_classifier.py --task type
```

Runtime: ~100 min on GTX 1650 Ti (4GB VRAM).

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Service + classifier status |
| GET | `/stats` | Dataset statistics + classifier info |
| GET | `/classifier/info` | Model metadata + eval results |
| GET | `/patients` | List patients with discharge notes |
| POST | `/extract` | Extract facts from a single note |
| POST | `/detect` | Detect contradictions for a patient |
| POST | `/batch` | Batch contradiction detection (max 20 patients) |
| GET | `/dashboard` | Web dashboard UI |

---

## Example Output

```json
{
  "subject_id": 12345678,
  "notes_analyzed": 4,
  "contradictions_found": 2,
  "contradictions": [
    {
      "type": "ALLERGY_MEDICATION_CONFLICT",
      "severity": "HIGH",
      "confidence": 0.847,
      "allergy": "Penicillin",
      "allergy_noted_in": 11111111,
      "medication": "Amoxicillin 500mg PO TID",
      "medication_prescribed_in": 33333333,
      "match_type": "class",
      "explanation": "'Amoxicillin 500mg PO TID' belongs to the same drug class as documented allergy 'Penicillin'."
    },
    {
      "type": "DIAGNOSIS_DRIFT",
      "severity": "MEDIUM",
      "confidence": 0.612,
      "diagnosis": "Type 2 Diabetes Mellitus",
      "first_noted_in": 11111111,
      "conflict_in": 22222222,
      "resolution_keyword": "resolved",
      "is_chronic": true,
      "explanation": "'Type 2 Diabetes Mellitus' was previously noted but appears 'resolved' in a later encounter."
    }
  ]
}
```

---

## Known Limitations

The following issues are real and not fully resolved:

**Model deployment on Render:** The public demo does not run the DistilBERT classifier. Render's free tier has 512MB RAM — insufficient to load the 268MB model alongside the FastAPI process. The classifier gate is active only in local deployments. The Render demo falls back to the rule-based-only pipeline (no Stage 1 gate), which means the ~140x speedup does not apply to the live demo.

**Latency numbers are GPU-local:** The 1.5ms binary and 0.4ms type latencies were measured on a local GTX 1650 Ti. CPU inference (which is what most deployments without a GPU will use) is significantly slower — expect 15-30ms per pair on CPU. Still fast relative to Groq (~1-3s), but not 1.5ms.

**Classifier trained on synthetic-adjacent data:** The training data was generated by the rule-based pipeline labelling MIMIC-IV note pairs. The classifier learned to replicate the teacher's decisions, not ground-truth clinical labels. Performance on genuinely ambiguous contradictions that the rule-based system would also miss is unknown — and probably poor.

**No human label validation yet:** The planned clinical expert review (Dr. Anupam Mishra, KGMU) has not been completed. F1 metrics reflect held-out agreement with the teacher pipeline, not clinician-validated ground truth. This is the most significant scientific limitation of the project.

**Drug class coverage is incomplete:** The `HIGH_RISK_DRUG_CLASSES` dictionary in `detector.py` covers common classes (penicillins, cephalosporins, sulfa, NSAIDs, opioids) but misses many clinically relevant interactions. A production system would replace this with a proper drug interaction database (RxNorm, DrugBank).

---

## Dataset & Compliance

### MIMIC-IV

| Metric | Count |
|---|---|
| Patients | 145,914 |
| Discharge Notes | 331,793 |
| Admissions | 546,028 |
| Prescriptions | 20,292,611 |

### DUA & HIPAA Compliance

> ⚠️ The live dashboard cannot be deployed publicly with real MIMIC-IV data. The public Render deployment runs in Demo Mode only, using fully synthetic patient data.

> ⚠️ `data/contradiction_dataset.jsonl` and `data/contradiction_dataset_v2.jsonl` contain note text derived from MIMIC-IV discharge summaries. They are included in this repo because they contain no patient identifiers (the distillation pipeline strips PHI), but their use is still governed by the MIMIC-IV DUA. Do not redistribute.

**CITI certifications held:** Biomedical Research Investigators and Key Personnel · Social & Behavioral Research · Good Clinical Practice (all Apr 2026)

---

## Status

- [x] Real MIMIC-IV data pipeline (145K patients, 331K notes)
- [x] Dual-mode fact extraction (spaCy/regex + Groq/Llama-3.3-70b)
- [x] Allergy-medication conflict detection with drug-class matching (HIGH severity)
- [x] Diagnosis drift detection with chronic condition filtering (MEDIUM severity)
- [x] Knowledge distillation pipeline — rule-based teacher → DistilBERT student
- [x] DistilBERT classifier gate integrated into production pipeline
- [x] Binary F1: 0.868 · 1.5ms inference (GPU) · ~140x faster than LLM baseline
- [x] Type F1: 0.856 macro (3-class)
- [x] Eval metrics reproducible via `scripts/evaluate_classifier.py`
- [x] Model weights on HuggingFace Hub
- [x] FastAPI backend (8 endpoints) + PostgreSQL schema
- [x] Batch analysis (up to 20 patients per request)
- [x] Docker + docker-compose deployment
- [x] Public demo on Render (synthetic patients, HIPAA-compliant)
- [ ] Classifier running on Render (blocked by 512MB RAM limit on free tier)
- [ ] Clinical expert label validation (planned, Dr. Anupam Mishra, KGMU)
- [ ] Drug interaction database integration (currently hand-coded dict)

---

## Future Work

- **Classifier on Render:** Load weights from HuggingFace Hub at startup with `from_pretrained()` and quantize to int8 to fit within 512MB — reduces model size to ~70MB
- **Human label validation:** Manual review of ~100 model-flagged contradictions to establish ground-truth F1 and Cohen's kappa with clinician rater
- **Drug interaction database:** Replace `HIGH_RISK_DRUG_CLASSES` dict with RxNorm or DrugBank API lookup
- **Additional contradiction types:** Medication dosage conflicts, lab value contradictions, procedure duplication
- **DeBERTa-v3 on adequate hardware:** Would likely achieve F1 ~0.77-0.80; blocked by GTX 1650 Ti fp16 instability
- **Target venue:** AMIA Annual Symposium (clinical NLP track) or BioNLP Workshop @ ACL

---

## Acknowledgments

Claude (Anthropic) assisted with Git LFS configuration, HuggingFace Hub upload, knowledge distillation pipeline tutorial and discussion, and debugging the ML training loop.

---

## Author

**Adri Katyayan** · MS Computer Science, Stony Brook University
[LinkedIn](https://www.linkedin.com/in/adri-katyayan-21a0b2222/) · [GitHub](https://github.com/ad-kat) · [HuggingFace](https://huggingface.co/ad-kat) · adri.katyayan@stonybrook.edu