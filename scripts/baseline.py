"""
baseline.py
TF-IDF + Logistic Regression baseline for clinical contradiction detection.
Runs BOTH tasks (binary + type) in a single invocation.
Same data loading and 90/10 stratified split as deberta_classifier.py.

Usage:
    python scripts/baseline.py
    python scripts/baseline.py --data data/contradiction_dataset.jsonl
    python scripts/baseline.py --out models/baseline_results.json

Output:
    - Prints Table 1 (binary + type F1) to stdout
    - Saves JSON to --out path for paper/comparison
"""

import json
import time
import argparse
import os
import numpy as np
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, classification_report
from sklearn.pipeline import Pipeline

# ── Args ─────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data/contradiction_dataset.jsonl")
parser.add_argument("--out",  default="models/baseline_results.json")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

os.makedirs(os.path.dirname(args.out), exist_ok=True)

# ── Label maps (mirrors deberta_classifier.py exactly) ────────────────────────
BINARY_LABELS = {"False": 0, "True": 1}
TYPE_LABELS   = {"none": 0, "allergy_medication": 1, "diagnosis_drift": 2}

def parse_output(output_str: str):
    contradiction = "False"
    ctype = "none"
    try:
        contradiction = output_str.split("contradiction:")[1].split()[0].strip()
    except IndexError:
        pass
    try:
        ctype = output_str.split("type:")[1].strip().split()[0]
    except IndexError:
        pass
    return contradiction, ctype

# ── Load data (identical to deberta_classifier.py) ────────────────────────────
print("Loading dataset...")
data_binary = []
data_type   = []

with open(args.data) as f:
    for line in f:
        ex = json.loads(line.strip())
        if "input" not in ex or "output" not in ex:
            continue
        contradiction, ctype = parse_output(ex["output"])
        data_binary.append({
            "text":  ex["input"],
            "label": BINARY_LABELS.get(contradiction, 0),
        })
        data_type.append({
            "text":  ex["input"],
            "label": TYPE_LABELS.get(ctype, 0),
        })

print(f"Loaded {len(data_binary)} examples")
print(f"Binary label dist: {dict(Counter(d['label'] for d in data_binary))}")
print(f"Type label dist:   {dict(Counter(d['label'] for d in data_type))}")

# ── Split (same 90/10 stratified as deberta_classifier.py) ───────────────────
def split(data):
    return train_test_split(
        data, test_size=0.1, random_state=args.seed,
        stratify=[d["label"] for d in data]
    )

train_bin, val_bin   = split(data_binary)
train_type, val_type = split(data_type)

print(f"\nBinary — train: {len(train_bin)}  val: {len(val_bin)}")
print(f"Type   — train: {len(train_type)}  val: {len(val_type)}")

# ── TF-IDF + LogReg pipeline ──────────────────────────────────────────────────
def make_pipeline(class_weight="balanced"):
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),   # unigrams + bigrams
            max_features=50_000,
            sublinear_tf=True,    # log(1+tf) — helps on long clinical text
            min_df=2,
        )),
        ("clf", LogisticRegression(
            class_weight=class_weight,
            max_iter=1000,
            solver="lbfgs",
            C=1.0,
            random_state=args.seed,
        )),
    ])

# ── Run one task ──────────────────────────────────────────────────────────────
def run_task(task_name, train_data, val_data, label_names, f1_avg):
    print(f"\n{'='*55}")
    print(f"TASK: {task_name.upper()}")
    print(f"{'='*55}")

    X_train = [d["text"] for d in train_data]
    y_train = [d["label"] for d in train_data]
    X_val   = [d["text"] for d in val_data]
    y_val   = [d["label"] for d in val_data]

    pipe = make_pipeline()

    t0 = time.time()
    pipe.fit(X_train, y_train)
    train_time = time.time() - t0
    print(f"Train time: {train_time:.1f}s")

    # inference latency — per-sample
    latencies = []
    preds = []
    for text, true_label in zip(X_val, y_val):
        t_start = time.time()
        pred = pipe.predict([text])[0]
        latencies.append((time.time() - t_start) * 1000)
        preds.append(pred)

    avg_lat = np.mean(latencies)
    p95_lat = np.percentile(latencies, 95)

    f1 = f1_score(y_val, preds, average=f1_avg, zero_division=0)

    print(f"F1 ({f1_avg}): {f1:.3f}")
    print(f"Avg latency: {avg_lat:.2f} ms/sample")
    print(f"p95 latency: {p95_lat:.2f} ms/sample")
    print(f"\nClassification report:")
    print(classification_report(y_val, preds, target_names=label_names, zero_division=0))

    return {
        "task": task_name,
        "model": "tfidf_logreg",
        "tfidf_ngram": "(1,2)",
        "tfidf_max_features": 50000,
        "logreg_C": 1.0,
        "class_weight": "balanced",
        "train_examples": len(train_data),
        "val_examples": len(val_data),
        "f1": round(f1, 3),
        "f1_average": f1_avg,
        "avg_latency_ms": round(avg_lat, 3),
        "p95_latency_ms": round(p95_lat, 3),
        "train_time_s": round(train_time, 2),
    }

# ── Run both tasks ────────────────────────────────────────────────────────────
result_binary = run_task(
    "binary",
    train_bin, val_bin,
    label_names=["no_contradiction", "contradiction"],
    f1_avg="binary",
)

result_type = run_task(
    "type",
    train_type, val_type,
    label_names=["none", "allergy_medication", "diagnosis_drift"],
    f1_avg="macro",
)

# ── Table 1 summary ───────────────────────────────────────────────────────────
print(f"\n{'='*55}")
print("TABLE 1 — BASELINE vs DISTILBERT")
print(f"{'='*55}")
print(f"{'Model':<25} {'Binary F1':>10} {'Type F1 (macro)':>16}")
print(f"{'-'*55}")
print(f"{'TF-IDF + LogReg':<25} {result_binary['f1']:>10.3f} {result_type['f1']:>16.3f}")
print(f"{'DistilBERT (fine-tuned)':<25} {'0.731':>10} {'0.629':>16}")
print(f"{'Delta':<25} {0.731 - result_binary['f1']:>+10.3f} {0.629 - result_type['f1']:>+16.3f}")
print(f"{'='*55}")
print("Note: DistilBERT results from deberta_classifier.py eval run.")
print("Latency: DistilBERT ~7ms GPU | TF-IDF+LR ~Xms CPU (see above)")

# ── Save JSON ─────────────────────────────────────────────────────────────────
output = {
    "baseline_binary": result_binary,
    "baseline_type":   result_type,
    "distilbert_reference": {
        "binary_f1":       0.731,
        "binary_latency_ms": 7.1,
        "type_f1_macro":   0.629,
        "type_latency_ms": 6.7,
        "speedup_vs_groq": "~140x",
    },
}

with open(args.out, "w") as f:
    json.dump(output, f, indent=2)

print(f"\nResults saved to {args.out}")
print("Done.")