"""
classifier.py
Singleton wrapper around the fine-tuned DistilBERT contradiction classifier.

The model is a 3-class sequence classifier trained via knowledge distillation:
  - Teacher: rule-based detector + Groq/Llama-3.3-70b extractor
  - Student: distilbert-base-uncased fine-tuned on ~11k distilled examples

Label mapping:
  0 → none               (no contradiction)
  1 → allergy_medication (allergy-medication conflict)
  2 → diagnosis_drift    (diagnosis appears resolved then reappears)

Binary F1:  0.868  @ 1.5ms avg latency
Type F1:    0.856  macro @ 0.4ms avg latency  (after drift augmentation)
Speedup:    ~140x vs Groq/Llama baseline

Usage:
    from nlp.classifier import get_classifier
    clf = get_classifier()
    result = clf.predict(note_text_a, note_text_b)
    # → {"label": "allergy_medication", "confidence": 0.91, "latency_ms": 7.2}
"""

from __future__ import annotations

import time
import os
import logging
from threading import Lock
from typing import Optional

logger = logging.getLogger(__name__)

# ── label map (must match training) ──────────────────────────────────────────
ID2LABEL = {
    0: "none",
    1: "allergy_medication",
    2: "diagnosis_drift",
}

MODEL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models", "deberta-clinical"
)

# confidence threshold: below this the classifier abstains (no contradiction)
DEFAULT_THRESHOLD = 0.60

# max chars fed to the model — truncation happens at tokenizer level anyway
# but we pre-truncate to avoid building massive strings
MAX_CHARS_PER_NOTE = 1500


class ContradictionClassifier:
    """
    Thin wrapper around the fine-tuned DistilBERT model.
    Load once, reuse everywhere. Thread-safe.
    """

    def __init__(self, model_dir: str = MODEL_DIR, threshold: float = DEFAULT_THRESHOLD):
        self.model_dir = model_dir
        self.threshold = threshold
        self._model = None
        self._tokenizer = None
        self._device = None
        self._lock = Lock()
        self._loaded = False

    def _load(self) -> None:
        """Lazy load — called on first predict() call or explicit warm_up()."""
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification

        logger.info(f"Loading classifier from {self.model_dir} ...")
        t0 = time.perf_counter()

        self._device = "cuda" if torch.cuda.is_available() else "cpu"

        # If model.safetensors is a Git LFS pointer (<10KB), fall back to HF Hub.
        safetensors_path = os.path.join(self.model_dir, "model.safetensors")
        is_lfs_pointer = os.path.isfile(safetensors_path) and os.path.getsize(safetensors_path) < 10_000
        load_from = "ad-kat/clinical-contradiction-detector" if is_lfs_pointer else self.model_dir
        if is_lfs_pointer:
            logger.warning("model.safetensors is a Git LFS pointer — loading from HuggingFace Hub")

        self._tokenizer = AutoTokenizer.from_pretrained(load_from)
        self._model = AutoModelForSequenceClassification.from_pretrained(load_from)
        self._model.to(self._device)
        self._model.eval()

        elapsed = (time.perf_counter() - t0) * 1000
        logger.info(f"Classifier loaded in {elapsed:.0f}ms on {self._device}")
        self._loaded = True

    def warm_up(self) -> None:
        """Explicitly load the model (call at API startup to avoid cold-start latency)."""
        with self._lock:
            if not self._loaded:
                self._load()

    def predict(self, text_a: str, text_b: str = "") -> dict:
        """
        Run inference on a note pair (or single note).

        Args:
            text_a: First note text (or the only note if no pair).
            text_b: Second note text (optional). Concatenated with [SEP].

        Returns:
            {
                "label":       "none" | "allergy_medication" | "diagnosis_drift",
                "label_id":    0 | 1 | 2,
                "confidence":  float (0.0–1.0),
                "is_contradiction": bool,
                "latency_ms":  float,
                "scores":      {"none": float, "allergy_medication": float, "diagnosis_drift": float}
            }
        """
        import torch

        with self._lock:
            if not self._loaded:
                self._load()

        # pre-truncate before tokenizing
        a = text_a[:MAX_CHARS_PER_NOTE]
        b = text_b[:MAX_CHARS_PER_NOTE] if text_b else ""

        t0 = time.perf_counter()

        inputs = self._tokenizer(
            a, b,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        )
        inputs = {k: v.to(self._device) for k, v in inputs.items()}

        with torch.no_grad():
            logits = self._model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()

        latency_ms = (time.perf_counter() - t0) * 1000

        label_id = int(max(range(len(probs)), key=lambda i: probs[i]))
        confidence = probs[label_id]
        label = ID2LABEL[label_id]

        return {
            "label":            label,
            "label_id":         label_id,
            "confidence":       round(confidence, 4),
            "is_contradiction": label_id != 0 and confidence >= self.threshold,
            "latency_ms":       round(latency_ms, 2),
            "scores": {
                "none":               round(probs[0], 4),
                "allergy_medication": round(probs[1], 4),
                "diagnosis_drift":    round(probs[2], 4),
            },
        }

    def predict_batch(self, pairs: list[tuple[str, str]]) -> list[dict]:
        """Run predict on multiple (text_a, text_b) pairs."""
        return [self.predict(a, b) for a, b in pairs]

    def is_available(self) -> bool:
        """Return True if the model directory exists and looks valid."""
        return (
            os.path.isdir(self.model_dir)
            and os.path.isfile(os.path.join(self.model_dir, "config.json"))
            and os.path.isfile(os.path.join(self.model_dir, "model.safetensors"))
        )


# ── singleton ─────────────────────────────────────────────────────────────────
_instance: Optional[ContradictionClassifier] = None
_instance_lock = Lock()


def get_classifier(
    model_dir: str = MODEL_DIR,
    threshold: float = DEFAULT_THRESHOLD,
) -> ContradictionClassifier:
    """
    Return the singleton classifier instance.
    Creates it on first call; subsequent calls return the same object.
    """
    global _instance
    with _instance_lock:
        if _instance is None:
            _instance = ContradictionClassifier(model_dir=model_dir, threshold=threshold)
    return _instance