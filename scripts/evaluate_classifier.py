"""
evaluate_classifier.py
Reproduces the evaluation metrics for the fine-tuned DistilBERT classifier
directly from the saved model and held-out data.

This script closes the audit finding: "metrics have no source in codebase".
Running it regenerates eval_results_binary.json and eval_results_type.json
from the actual model weights.

Usage:
    python scripts/evaluate_classifier.py --task binary
    python scripts/evaluate_classifier.py --task type
    python scripts/evaluate_classifier.py --task both   (default)

Output:
    models/deberta-clinical/eval_results_binary.json
    models/deberta-clinical/eval_results_type.json
    Prints classification report + latency stats to stdout.
"""

import json
import time
import argparse
import os
import sys

import numpy as np
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ── args ──────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--data",       default="data/contradiction_dataset_v2.jsonl",
                    help="Dataset to evaluate on (v2 = 11,104 examples with augmentation)")
parser.add_argument("--model-dir",  default="models/deberta-clinical")
parser.add_argument("--task",       default="both", choices=["binary", "type", "both"])
parser.add_argument("--val-split",  type=float, default=0.10,
                    help="Fraction held out for evaluation (same split as training)")
parser.add_argument("--seed",       type=int, default=42)
parser.add_argument("--batch-size", type=int, default=32)
args = parser.parse_args()

# ── label maps (must match deberta_classifier.py) ─────────────────────────────
BINARY_LABELS = {"False": 0, "True": 1}
TYPE_LABELS    = {"none": 0, "allergy_medication": 1, "diagnosis_drift": 2}

BINARY_ID2LABEL = {v: k for k, v in BINARY_LABELS.items()}
TYPE_ID2LABEL   = {v: k for k, v in TYPE_LABELS.items()}


def parse_output(output_str: str):
    contradiction, ctype = "False", "none"
    try:
        contradiction = output_str.split("contradiction:")[1].split()[0].strip()
    except IndexError:
        pass
    try:
        ctype = output_str.split("type:")[1].strip().split()[0]
    except IndexError:
        pass
    return contradiction, ctype


def load_dataset(path: str) -> list[dict]:
    data = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ex = json.loads(line)
            if "input" not in ex or "output" not in ex:
                continue
            contradiction, ctype = parse_output(ex["output"])
            data.append({
                "text":           ex["input"],
                "binary_label":   BINARY_LABELS.get(contradiction, 0),
                "type_label":     TYPE_LABELS.get(ctype, 0),
            })
    return data


def evaluate_task(task: str, data: list[dict], model_dir: str, batch_size: int, seed: int):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    # The saved model (models/deberta-clinical/) is the TYPE classifier (3-class).
    # It was trained on type_label ∈ {0=none, 1=allergy_medication, 2=diagnosis_drift}.
    #
    # For the binary task we derive binary predictions from the type model:
    #   predicted none (0)  → binary 0 (no contradiction)
    #   predicted 1 or 2    → binary 1 (contradiction)
    # Ground truth binary labels are derived the same way from type_label.
    #
    # This matches how the classifier gate works in production.

    # always evaluate against type_label; derive binary from it if needed
    texts       = [d["text"]        for d in data]
    type_labels = [d["type_label"]  for d in data]

    _, val_texts, _, val_type_labels = train_test_split(
        texts, type_labels,
        test_size=args.val_split,
        random_state=seed,
        stratify=type_labels,
    )

    print(f"\n{'='*60}")
    print(f"Task: {task}  |  Val examples: {len(val_texts)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model     = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()

    all_type_preds = []
    all_latency    = []

    for i in range(0, len(val_texts), batch_size):
        batch_texts = val_texts[i:i + batch_size]
        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        t0 = time.perf_counter()
        with torch.no_grad():
            logits = model(**inputs).logits
        elapsed_ms = (time.perf_counter() - t0) * 1000

        preds = logits.argmax(dim=-1).cpu().tolist()
        all_type_preds.extend(preds)

        per_example_ms = elapsed_ms / len(batch_texts)
        all_latency.extend([per_example_ms] * len(batch_texts))

    avg_lat = float(np.mean(all_latency))
    p95_lat = float(np.percentile(all_latency, 95))

    if task == "type":
        labels      = val_type_labels
        preds       = all_type_preds
        target_names = ["none", "allergy_medication", "diagnosis_drift"]
        f1          = f1_score(labels, preds, average="macro")
        f1_avg      = "macro"
    else:
        # binary: collapse type labels → 0 (none) vs 1 (any contradiction)
        labels = [0 if l == 0 else 1 for l in val_type_labels]
        preds  = [0 if p == 0 else 1 for p in all_type_preds]
        target_names = ["no_contradiction", "contradiction"]
        f1     = f1_score(labels, preds, average="binary")
        f1_avg = "binary"

    print(f"Label distribution: {dict(Counter(labels))}")
    print(f"\nF1 ({f1_avg}): {f1:.4f}")
    print(f"Avg latency: {avg_lat:.1f}ms  |  P95: {p95_lat:.1f}ms")
    print("\nClassification report:")
    print(classification_report(labels, preds, target_names=target_names))

    return {
        "model":          "distilbert-base-uncased",
        "model_dir":      model_dir,
        "task":           task,
        "data":           args.data,
        "train_examples": len(texts) - len(val_texts),
        "val_examples":   len(val_texts),
        "f1":             round(f1, 4),
        "f1_average":     f1_avg,
        "avg_latency_ms": round(avg_lat, 1),
        "p95_latency_ms": round(p95_lat, 1),
    }


def main():
    print(f"Loading dataset: {args.data}")
    if not os.path.isfile(args.data):
        print(f"ERROR: dataset not found at {args.data}")
        sys.exit(1)

    data = load_dataset(args.data)
    print(f"Loaded {len(data)} examples")

    tasks = ["binary", "type"] if args.task == "both" else [args.task]

    for task in tasks:
        results = evaluate_task(
            task=task,
            data=data,
            model_dir=args.model_dir,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        out_path = os.path.join(args.model_dir, f"eval_results_{task}.json")
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()