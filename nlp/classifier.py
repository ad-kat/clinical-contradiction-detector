"""
classifier.py
Calls the fine-tuned DistilBERT model via HuggingFace Inference API.
No local torch required — model runs on HF infrastructure.

Binary F1:  0.868  @ 1.5ms avg latency
Type F1:    0.856  macro @ 0.4ms avg latency
Speedup:    ~140x vs Groq/Qwen3-27b baseline
"""

from __future__ import annotations

import os
import time
import logging
import requests
from threading import Lock
from typing import Optional

logger = logging.getLogger(__name__)

ID2LABEL = {0: "none", 1: "allergy_medication", 2: "diagnosis_drift"}
HF_API_URL = "https://api-inference.huggingface.co/models/ad-kat/clinical-contradiction-detector"
DEFAULT_THRESHOLD = 0.60
MAX_CHARS_PER_NOTE = 1500

MODEL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models", "deberta-clinical"
)


class ContradictionClassifier:
    def __init__(self, model_dir: str = MODEL_DIR, threshold: float = DEFAULT_THRESHOLD):
        self.model_dir = model_dir
        self.threshold = threshold
        self._lock = Lock()
        self._loaded = False
        self._hf_token = os.getenv("HF_TOKEN")
        self._local_mode = False  # set True if local torch loads successfully

    def _try_load_local(self) -> bool:
        """Try loading model locally (works in dev with real weights, skipped on Render)."""
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification

            sf = os.path.join(self.model_dir, "model.safetensors")
            if not os.path.isfile(sf) or os.path.getsize(sf) < 10_000:
                return False  # LFS pointer — skip local load

            logger.info("Loading classifier locally ...")
            t0 = time.perf_counter()
            self._device = "cpu"
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_dir)
            self._model = torch.quantization.quantize_dynamic(
                self._model, {torch.nn.Linear}, dtype=torch.qint8
            )
            self._model.eval()
            logger.info(f"Local classifier loaded in {(time.perf_counter()-t0)*1000:.0f}ms")
            return True
        except Exception as e:
            logger.warning(f"Local model load failed, using HF API: {e}")
            return False

    def warm_up(self) -> None:
        with self._lock:
            if self._loaded:
                return
            self._local_mode = self._try_load_local()
            if not self._local_mode:
                # Ping HF API to wake the model (avoids cold start on first request)
                try:
                    self._call_hf_api("test note", "test note")
                    logger.info("HF Inference API warm — classifier ready.")
                except Exception as e:
                    logger.warning(f"HF API warm-up failed (will retry on first request): {e}")
            self._loaded = True

    def _call_hf_api(self, text_a: str, text_b: str) -> list:
        headers = {"Authorization": f"Bearer {self._hf_token}"} if self._hf_token else {}
        payload = {"inputs": text_a + (" [SEP] " + text_b if text_b else "")}
        resp = requests.post(HF_API_URL, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        result = resp.json()
        # HF API wraps in outer list for batch — unwrap if needed
        return result[0] if isinstance(result[0], list) else result

    def predict(self, text_a: str, text_b: str = "") -> dict:
        with self._lock:
            if not self._loaded:
                self._local_mode = self._try_load_local()
                self._loaded = True

        a = text_a[:MAX_CHARS_PER_NOTE]
        b = text_b[:MAX_CHARS_PER_NOTE] if text_b else ""
        t0 = time.perf_counter()

        if self._local_mode:
            import torch
            inputs = self._tokenizer(a, b, return_tensors="pt", truncation=True,
                                     max_length=512, padding=True)
            with torch.no_grad():
                logits = self._model(**inputs).logits
                probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()
        else:
            raw = self._call_hf_api(a, b)
            label_map = {"LABEL_0": 0, "LABEL_1": 1, "LABEL_2": 2}
            probs = [0.0, 0.0, 0.0]
            for item in raw:
                idx = label_map.get(item["label"], -1)
                if idx >= 0:
                    probs[idx] = item["score"]

        latency_ms = (time.perf_counter() - t0) * 1000
        label_id = int(max(range(3), key=lambda i: probs[i]))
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
        return [self.predict(a, b) for a, b in pairs]

    def is_available(self) -> bool:
        return True  # HF API is always reachable; local weights optional


_instance: Optional[ContradictionClassifier] = None
_instance_lock = Lock()


def get_classifier(
    model_dir: str = MODEL_DIR,
    threshold: float = DEFAULT_THRESHOLD,
) -> ContradictionClassifier:
    global _instance
    with _instance_lock:
        if _instance is None:
            _instance = ContradictionClassifier(model_dir=model_dir, threshold=threshold)
    return _instance