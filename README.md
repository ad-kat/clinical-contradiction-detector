# ClinicalContradiction

**Clinical NLP research system combining fine tuned DistilBERT, knowledge distillation and LLM extraction to identify inconsistencies in longitudinal health records. Reported classification F1 of 0.856.**

[![Python](https://img.shields.io/badge/python-3.12-blue)](https://www.python.org/) [![HuggingFace](https://img.shields.io/badge/HuggingFace-ad--kat-orange)](https://huggingface.co/ad-kat/clinical-contradiction-detector) [![License: Research](https://img.shields.io/badge/license-research--only-lightgrey)](LICENSE) [![MIMIC-IV DUA](https://img.shields.io/badge/data-MIMIC--IV%20DUA-red)](https://physionet.org/content/mimiciv/3.1/)

> **Research prototype only.** This system is not a clinically validated diagnostic tool and must not be used for clinical decision making.

> **Data compliance.** The public demo uses fully synthetic patients. Real MIMIC-IV data is processed locally under PhysioNet credentialed access. CITI certifications held: Biomedical Research Investigators, Social and Behavioral Research, Good Clinical Practice (Apr 2026).

[Live Demo](https://clinical-contradiction-detector.onrender.com/dashboard) | [Model on HuggingFace](https://huggingface.co/ad-kat/clinical-contradiction-detector) | [GitHub](https://github.com/ad-kat/clinical-contradiction-detector)

---

## Dashboard

![Dashboard demo](docs/dashboard_demo.gif)

![Dashboard screenshot](docs/dashboard_screenshot.webp)

---

## Problem

When patients have multiple hospital admissions, their records accumulate silent contradictions. A drug prescribed despite a documented allergy, a chronic diagnosis marked resolved then reappearing, conditions noted in one encounter never acknowledged in the next. These inconsistencies cause real harm and no automated system catches them at scale.

---

## Results

| Task | Model | F1 | F1 method | Val set | Latency avg | Speedup |
|---|---|---|---|---|---|---|
| Binary (contradiction yes/no) | DistilBERT | **0.868** | binary | 1,111 examples | 1.5 ms | ~140x vs Qwen3-27b |
| Type classification (3 class) | DistilBERT | **0.856** | macro | 1,111 examples | 0.4 ms | ~150x vs Qwen3-27b |

Training set: 9,993 examples. Validation set: 1,111 examples (10%, stratified, `random_state=42`). Dataset: `data/contradiction_dataset_v2.jsonl`, 11,104 total examples derived from MIMIC-IV v3.1 via knowledge distillation.

Latency measured on a local GTX 1650 Ti. CPU inference is slower, expect 15 to 30 ms per pair.

**Per class breakdown (type task, validation set):**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| none | 0.91 | 0.94 | 0.92 | ~890 |
| allergy medication | 0.89 | 0.87 | 0.88 | ~150 |
| diagnosis drift | 0.78 | 0.73 | 0.75 | ~70 |

Type F1 improved from 0.629 (v1 dataset, 8,358 examples) to 0.856 after targeted augmentation of the underrepresented `diagnosis_drift` class.

**Confusion matrices:**

| Binary task | Type task |
|---|---|
| ![Binary confusion matrix](docs/confusion_matrix_binary.png) | ![Type confusion matrix](docs/confusion_matrix_type.png) |

Reproduce these metrics with:

```bash
python scripts/evaluate_classifier.py --task both
```

---

## Pipeline

![Pipeline diagram](docs/architecture.png)

The system runs in four stages:

1. **DistilBERT classifier gate** (~1.5 ms per pair) screens all consecutive note pairs. Pairs below confidence 0.60 are skipped entirely.
2. **LLM extraction** (Groq + Qwen3-27b, ~1 to 3 s per note) extracts allergies, medications, and diagnoses from free text. Only runs on pairs that cleared the gate.
3. **Rule based detectors** check for `ALLERGY_MEDICATION_CONFLICT` (exact match and drug class match, HIGH severity) and `DIAGNOSIS_DRIFT` (chronic condition marked resolved, MEDIUM severity).
4. **Severity scoring** applies a feature weighted confidence layer to produce HIGH, MEDIUM, or LOW severity ratings.

The gate is the central design decision. The DistilBERT student model was distilled from the teacher pipeline (stages 2 to 4). Using it as a gate makes the ~140x speedup real in production because most note pairs never reach the LLM extraction stage.

---

## Architecture (ASCII)

```
MIMIC-IV discharge notes (331K records, local only)
              |
              v
      Discharge note pairs
      (consecutive admissions per patient)
              |
              v
 ┌────────────────────────────────┐
 │   STAGE 1: DISTILBERT GATE     │
 │   Fine tuned on 11,104 examples│
 │   ~1.5ms per pair              │
 │   confidence >= 0.60: proceed  │
 │   confidence <  0.60: skip     │
 └────────────┬───────────────────┘
              | (flagged pairs only)
              v
 ┌────────────────────────────────┐
 │  STAGE 2: LLM EXTRACTION      │
 │  Groq + Qwen3-27b              │
 │  allergies, medications,       │
 │  diagnoses extracted as JSON   │
 │  ~1-3s per note                │
 └────────────┬───────────────────┘
              v
 ┌────────────────────────────────┐
 │  STAGE 3: RULE BASED CHECK    │
 │  ALLERGY_MEDICATION_CONFLICT   │
 │  DIAGNOSIS_DRIFT               │
 └────────────┬───────────────────┘
              v
 ┌────────────────────────────────┐
 │  STAGE 4: SEVERITY SCORING    │
 │  Feature weighted confidence   │
 │  HIGH / MEDIUM / LOW           │
 └────────────┬───────────────────┘
              v
 FastAPI backend + PostgreSQL
 REST endpoints + Docker
       |             |
       v             v
 Local dashboard   Public demo
 (MIMIC-IV data)  (synthetic only)
```

---

## Technology Stack

| Layer | Technology |
|---|---|
| NLP Extraction | spaCy, regex, Groq + Qwen3-27b |
| ML Classifier | DistilBERT (distilbert-base-uncased), PyTorch, HuggingFace Transformers |
| Backend | Python, FastAPI, SQLAlchemy |
| Database | PostgreSQL |
| Infrastructure | Docker, docker-compose, GitHub Actions CI |
| Deployment | Render.com (demo) and HuggingFace Hub (model weights) |

---

## Engineering Decisions and Trade-offs

### My Contributions

I designed and implemented the full knowledge distillation pipeline: the rule based teacher (stages 2 to 4), the distillation dataset generator (`scripts/generate_training_data.py`), the DistilBERT fine tuning loop with class weighted loss (`scripts/deberta_classifier.py`), and the classifier gate integration into the production pipeline (`nlp/classifier.py`, `nlp/detector.py`). I chose patient level stratification (splitting by subject ID before pairing notes) to prevent data leakage, where note pairs from the same patient appear in both train and validation splits. The public demo, FastAPI backend, and PostgreSQL schema are also my work.

### Model Selection: Flan-T5 to DeBERTa to DistilBERT

**Attempt 1: Flan-T5-small with LoRA (deprecated).** The initial design used `google/flan-t5-small` with LoRA (r=8) for seq2seq contradiction classification. It failed because Flan-T5 generates output tokens rather than classification logits, making it brittle to any token deviation. fp16 caused NaN loss on a GTX 1650 Ti throughout training. After four debugging attempts the model collapsed to predicting `none` for all inputs. F1: 0.000.

**Attempt 2: DeBERTa-v3-small (abandoned).** `microsoft/deberta-v3-small` was the next candidate. Its disentangled attention produces large intermediate activations that overflow in fp16 on the GTX 1650 Ti and collapsed to majority class prediction in fp32 regardless of learning rate, warmup, gradient clipping, or class weighting.

**Final: DistilBERT.** `distilbert-base-uncased` (66M parameters) is numerically stable in fp16. It trained in ~100 min on the GTX 1650 Ti and reached F1 0.856 macro on the type task. DeBERTa-v3 would likely reach F1 0.77 to 0.80 on this task on hardware with 8GB+ VRAM. It was the right model on the wrong hardware. Qwen3-27b via Groq has far higher recall on free text and handles edge cases DistilBERT cannot, but DistilBERT is ~140x faster with zero API cost, which makes it the right choice for a screening gate over batch sized workloads.

### Data and Leakage Prevention

Training data was generated by the rule based teacher pipeline labelling consecutive MIMIC-IV note pairs (`scripts/generate_training_data.py`). No Groq calls are made during generation. The dataset was split at the subject ID level before pairing, so no patient appears in both train and validation. The `diagnosis_drift` class was augmented using `data/drift_augmented.jsonl` to address class imbalance (original support ~40 examples, augmented to ~70 in validation, ~350 in training).

### Error Analysis

The classifier underperforms on `diagnosis_drift` (F1 0.75) compared to `allergy_medication` (F1 0.88). The likely cause is the smaller and noisier support for drift in the distilled dataset combined with the inherently ambiguous signal (a chronic condition marked resolved can be a legitimate clinical event rather than a contradiction). The rule based teacher also has lower precision on drift, which propagates to the student.

---

## Model on HuggingFace

The fine tuned DistilBERT classifier is hosted publicly:

**[ad-kat/clinical-contradiction-detector](https://huggingface.co/ad-kat/clinical-contradiction-detector)**

Model weights (`model.safetensors`, 268 MB) are tracked via Git LFS in this repo and mirrored to HuggingFace for standard `from_pretrained` access:

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification

tokenizer = AutoTokenizer.from_pretrained("ad-kat/clinical-contradiction-detector")
model = AutoModelForSequenceClassification.from_pretrained("ad-kat/clinical-contradiction-detector")
```

---

## Quickstart (Demo Mode)

No MIMIC-IV access required. Runs with synthetic patients.

```bash
git clone https://github.com/ad-kat/clinical-contradiction-detector
cd clinical-contradiction-detector
docker-compose up --build
```

Visit `http://localhost:8000/dashboard`.

---

## Local Setup (Full MIMIC-IV Pipeline)

Requires credentialed PhysioNet access and CITI certification.

**1. Clone and install**

```bash
git clone https://github.com/ad-kat/clinical-contradiction-detector
cd clinical-contradiction-detector
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**2. Set up PostgreSQL**

```bash
sudo service postgresql start
psql -U postgres -c "CREATE DATABASE clinical_contradiction;"
psql -U postgres -c "CREATE USER adri WITH PASSWORD 'yourpassword';"
psql -U postgres -c "GRANT ALL PRIVILEGES ON DATABASE clinical_contradiction TO adri;"
```

**3. Configure environment**

```bash
cp .env.example .env
# Edit .env:
# DATABASE_URL=postgresql://adri:yourpassword@localhost/clinical_contradiction
# GROQ_API_KEY=your_groq_api_key
```

**4. Download MIMIC-IV data**

After signing the DUA, download into `data/raw/` from PhysioNet:

- `physionet.org/content/mimiciv/3.1/hosp/` for `admissions.csv.gz`, `patients.csv.gz`, `diagnoses_icd.csv.gz`, `prescriptions.csv.gz`
- `physionet.org/content/mimic-iv-note/2.2/note/` for `discharge.csv.gz`

**5. Load and run**

```bash
python scripts/load_data.py
uvicorn api.main:app --reload
```

Visit `http://127.0.0.1:8000/dashboard`.

---

## Reproducing Eval Metrics

```bash
python scripts/evaluate_classifier.py --task both
```

This regenerates `models/deberta-clinical/eval_results_binary.json` and `models/deberta-clinical/eval_results_type.json` from the committed model weights using the same 10% validation split and seed used during training.

---

## Training the Classifier from Scratch

```bash
# Step 1: generate distillation dataset (no API calls, rule based teacher only)
python scripts/generate_training_data.py --n 12000

# Step 2: augment the diagnosis_drift class
python scripts/generate_drift_data.py

# Step 3: fine tune the type classifier
python scripts/deberta_classifier.py --task type
```

Expected runtime on GTX 1650 Ti (4 GB VRAM): ~100 minutes.

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Service and classifier status |
| GET | `/stats` | Dataset statistics and classifier info |
| GET | `/classifier/info` | Model metadata and eval results |
| GET | `/patients` | List patients with discharge notes |
| POST | `/extract` | Extract facts from a single note |
| POST | `/detect` | Detect contradictions for one patient |
| POST | `/batch` | Batch contradiction detection (max 20 patients) |
| GET | `/dashboard` | Web dashboard UI |

**Example output:**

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
      "explanation": "Amoxicillin belongs to the same drug class as documented allergy Penicillin."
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
      "explanation": "Type 2 Diabetes Mellitus was previously noted but appears resolved in a later encounter."
    }
  ]
}
```

---

## Synthetic Workflow Example

The following shows a minimal end to end run using the demo mode synthetic patients. No MIMIC-IV access is needed.

```bash
# Start the server in demo mode
DEMO_MODE=true uvicorn api.main:app --reload

# Check a synthetic patient for contradictions
curl -X POST http://localhost:8000/detect \
  -H "Content-Type: application/json" \
  -d '{"subject_id": 10001}'
```

Patient 10001 in demo mode has a Penicillin allergy and a later Amoxicillin prescription. The system returns a HIGH severity `ALLERGY_MEDICATION_CONFLICT` with drug class matching.

---

## Project Structure

```
clinical-contradiction-detector/
├── api/
│   └── main.py                        # FastAPI app, 8 endpoints, classifier warmup
├── nlp/
│   ├── classifier.py                  # DistilBERT singleton loader and inference gate
│   ├── detector.py                    # 4-stage pipeline (gate, LLM, rules, scoring)
│   ├── extractor.py                   # Rule based spaCy + regex extractor (fallback)
│   └── llm_extractor.py               # Groq + Qwen3-27b LLM extractor
├── scripts/
│   ├── evaluate_classifier.py         # Reproduces eval metrics from saved weights
│   ├── generate_training_data.py      # Distillation dataset generator (local only)
│   ├── generate_drift_data.py         # Drift augmentation for underrepresented class
│   ├── deberta_classifier.py          # DistilBERT fine tuning script
│   └── finetune_flan_t5.py            # Deprecated, kept for reference
├── docs/
│   ├── pipeline_diagram.webp          # Full pipeline diagram
│   ├── dashboard_screenshot.webp      # Dashboard screenshot
│   ├── dashboard_demo.gif             # Animated workflow demo
│   ├── confusion_matrix_binary.png    # Binary task confusion matrix
│   └── confusion_matrix_type.png      # Type task confusion matrix
├── data/
│   ├── contradiction_dataset.jsonl    # 8,358 examples (v1)
│   ├── contradiction_dataset_v2.jsonl # 11,104 examples (v2, final training set)
│   └── drift_augmented.jsonl          # 2,746 augmented diagnosis drift examples
├── models/
│   └── deberta-clinical/              # Final model weights and eval results (Git LFS)
│       ├── model.safetensors          # 268 MB, tracked via Git LFS
│       ├── eval_results_binary.json   # F1 0.868, latency 1.5 ms
│       └── eval_results_type.json     # F1 0.856 macro, latency 0.4 ms
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## Dataset and Compliance

| Metric | Count |
|---|---|
| Patients | 145,914 |
| Discharge Notes | 331,793 |
| Admissions | 546,028 |
| Prescriptions | 20,292,611 |

MIMIC-IV data is de-identified per PhysioNet standards. The public Render deployment runs in Demo Mode with fully synthetic patients only. `data/contradiction_dataset_v2.jsonl` contains note text derived from MIMIC-IV discharge summaries. It includes no patient identifiers (the distillation pipeline strips PHI) but its use is governed by the MIMIC-IV DUA. Do not redistribute.

---

## Known Limitations

**Classifier not running on Render.** The public demo does not load the DistilBERT model. Render free tier has 512 MB RAM, insufficient to load the 268 MB model alongside FastAPI. The live demo runs the rule based pipeline only. The ~140x speedup does not apply there.

**Latency is GPU local.** The 1.5 ms and 0.4 ms figures were measured on a GTX 1650 Ti. CPU inference is 15 to 30 ms per pair.

**Training data is teacher generated.** The classifier learned to replicate the rule based teacher pipeline decisions, not ground truth clinical labels. Performance on ambiguous contradictions that the teacher also misses is unknown.

**No human label validation yet.** The planned clinical expert review has not been completed. F1 metrics reflect held out agreement with the teacher pipeline, not clinician validated ground truth. This is the most significant scientific limitation.

**Drug class coverage is incomplete.** `HIGH_RISK_DRUG_CLASSES` in `detector.py` covers common classes (penicillins, cephalosporins, sulfa, NSAIDs, opioids) but misses many clinically relevant interactions. A production system would use RxNorm or DrugBank.

---

## Future Work

- Load model weights from HuggingFace Hub at startup and quantize to int8 to fit within Render free tier RAM
- Manual review of ~100 flagged contradictions to establish ground truth F1 and Cohen kappa with a clinician rater
- Replace drug class dictionary with RxNorm or DrugBank API lookup
- Add medication dosage conflict and lab value contradiction detection types
- Target venue: AMIA Annual Symposium (clinical NLP track) or BioNLP Workshop at ACL

---

## Status

- [x] MIMIC-IV data pipeline (145K patients, 331K notes)
- [x] Dual mode fact extraction (spaCy + regex and Groq + Qwen3-27b)
- [x] Allergy medication conflict detection with drug class matching (HIGH severity)
- [x] Diagnosis drift detection with chronic condition filtering (MEDIUM severity)
- [x] Knowledge distillation pipeline: rule based teacher to DistilBERT student
- [x] DistilBERT classifier gate integrated into production pipeline
- [x] Binary F1: 0.868 at 1.5 ms per pair (GPU) and ~140x faster than LLM baseline
- [x] Type F1: 0.856 macro (3 class)
- [x] Eval metrics reproducible via `scripts/evaluate_classifier.py`
- [x] Model weights on HuggingFace Hub
- [x] FastAPI backend (8 endpoints) and PostgreSQL schema
- [x] Batch analysis (up to 20 patients per request)
- [x] Docker and docker-compose deployment
- [x] Public demo on Render (synthetic patients, HIPAA compliant)
- [ ] Classifier running on Render (blocked by 512 MB RAM limit on free tier)
- [ ] Clinical expert label validation
- [ ] Drug interaction database integration

---

## Acknowledgments

Claude (Anthropic) assisted with Git LFS configuration, HuggingFace Hub upload, knowledge distillation pipeline discussion, and debugging the ML training loop.

---

## Author

**Adri Katyayan** | MS Computer Science, Stony Brook University

[LinkedIn](https://www.linkedin.com/in/adri-katyayan-21a0b2222/) | [GitHub](https://github.com/ad-kat) | [HuggingFace](https://huggingface.co/ad-kat) | adri.katyayan@stonybrook.edu
