"""Loads only newly generated artifacts; legacy model files are never imported."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from threading import RLock

import joblib
import numpy as np
import torch

from .models import build_model
from .calibration import softmax_scores
from .preprocessing import normalize_text, tokenize, Vocabulary, PREPROCESSING_VERSION


class Predictor:
    def __init__(self, artifact_dir: Path):
        self.artifact_dir = Path(artifact_dir).resolve()
        self._cache: dict[str, tuple] = {}
        self._lock = RLock()
        self._availability_error: str | None = None
        registry = self.artifact_dir / "registry.json"
        self.registry = json.loads(registry.read_text(encoding="utf-8")) if registry.is_file() else {"models": [], "selected_model_id": None}
        if self.registry.get("preprocessing_version", PREPROCESSING_VERSION) != PREPROCESSING_VERSION:
            raise RuntimeError("Model registry preprocessing version is incompatible")
        torch.set_num_threads(4)

    @property
    def selected_model_id(self) -> str | None:
        return self.registry.get("selected_model_id")

    @property
    def available(self) -> bool:
        selected = next((m for m in self.registry["models"] if m.get("status") == "ready" and m["id"] == self.selected_model_id), None)
        if selected is None:
            return False
        try:
            # Verify once when loaded; later requests reuse the immutable cache.
            self._load(selected)
            self._availability_error = None
            return True
        except Exception as exc:
            self._availability_error = str(exc)
            return False

    def list_models(self) -> list[dict]:
        return [{k: v for k, v in m.items() if k not in {"artifact_path", "files", "config"}}
                | {"selected": m["id"] == self.selected_model_id} for m in self.registry["models"]]

    def _safe_file(self, directory: Path, name: str, expected: str) -> Path:
        path = (directory / name).resolve()
        if not path.is_relative_to(self.artifact_dir) or not path.is_file():
            raise RuntimeError("Model artifact is missing or outside the artifact directory")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError("Model artifact integrity verification failed")
        return path

    def _load(self, metadata: dict) -> tuple:
        with self._lock:
            if metadata["id"] in self._cache:
                return self._cache[metadata["id"]]
            directory = (self.artifact_dir / metadata["artifact_path"]).resolve()
            if not directory.is_relative_to(self.artifact_dir):
                raise RuntimeError("Invalid model artifact path")
            files = {name: self._safe_file(directory, name, digest) for name, digest in metadata["files"].items()}
            # joblib is used only for this project's own hash-checked sklearn artifact.
            vectorizer = joblib.load(files["vectorizer.joblib"]) if "vectorizer.joblib" in files else None
            vocab = None
            if "vocabulary.json" in files:
                value = json.loads(files["vocabulary.json"].read_text(encoding="utf-8"))
                contract = value.get("feature_contract")
                configured = metadata["config"].get("feature_contract")
                if contract == "verity-isolated-word-hash-v1" and configured == contract:
                    from .word_hash_features import HashVocabulary
                    vocab = HashVocabulary(value)
                    if metadata["config"].get("vocab_size") != 44096:
                        raise RuntimeError("Word/hash embedding contract differs")
                elif contract is not None or configured is not None or value.get("hash_buckets", 0):
                    raise RuntimeError("Unrecognized or mismatched feature contract")
                else:
                    vocab = Vocabulary.from_dict(value)
            if metadata["architecture"] == "logistic_regression":
                model = joblib.load(files["model.joblib"])
            else:
                model = build_model(metadata["config"])
                model.load_state_dict(torch.load(files["weights.pt"], map_location="cpu", weights_only=True))
                model.eval()
            result = (model, vectorizer, vocab)
            self._cache[metadata["id"]] = result
            return result

    def predict(self, text: str, model_id: str | None = None) -> dict:
        start = time.perf_counter()
        if not isinstance(text, str) or not 3 <= len(text.strip()) <= 12000:
            raise ValueError("Text must contain 3 to 12,000 characters")
        tokens = tokenize(text)
        if not tokens or not any(any(c.isalnum() for c in t) for t in tokens):
            raise ValueError("Text must contain words or numbers")
        if not self.available:
            raise RuntimeError(self._availability_error or "Text model is not trained yet")
        chosen = model_id or self.selected_model_id
        metadata = next((m for m in self.registry["models"] if m["id"] == chosen and m.get("status") == "ready"), None)
        if metadata is None:
            raise ValueError(f"Unknown model: {chosen}")
        model, vectorizer, vocab = self._load(metadata)
        if metadata["architecture"] in {"cnn", "expanded_cnn"}:
            ids, details = vocab.encode(text)
            tensor = torch.tensor([ids], dtype=torch.long)
        else:
            # Sparse transform avoids creating a document-wide dense matrix.
            features = vectorizer.transform([text])
            vocabulary = vectorizer.vocabulary_
            details = {"token_count": len(tokens), "unknown_token_ratio": sum(t not in vocabulary for t in tokens) / len(tokens), "truncated": False}
            tensor = torch.from_numpy(features.toarray().astype(np.float32))
        if metadata["architecture"] == "logistic_regression":
            raw = model.predict_proba(features)[0]
            probabilities = np.zeros(metadata["config"]["num_classes"], dtype=float)
            probabilities[model.classes_.astype(int)] = raw
        else:
            with torch.inference_mode():
                logits = model(tensor)
                calibration = metadata.get("calibration")
                temperature = calibration["temperature"] if calibration else 1.0
                probabilities = softmax_scores(logits.numpy(), temperature)[0]
        label_id = int(np.argmax(probabilities))
        labels = metadata["labels"]
        calibration = metadata.get("calibration")
        calibrated = bool(calibration and calibration.get("method") == "temperature_scaling")
        warnings = ["This classifies Fakeddit title categories; it does not verify factual claims against evidence."]
        warnings.append("Scores were temperature-scaled on separate Fakeddit validation data; they are not probabilities that a claim is factually true." if calibrated else "Model scores are uncalibrated and must not be interpreted as factual certainty.")
        evidence = calibration.get("selective", {}).get("by_class", {}).get(str(label_id)) if calibrated else None
        threshold = evidence.get("threshold") if evidence else None
        score = float(probabilities[label_id])
        status, abstain, reason = "supported", False, "The score meets this category's validation-derived selective threshold. This remains a dataset classification."
        if not calibrated:
            status, abstain, reason = "low_confidence", True, "This historical model has no validated calibration or selective threshold; treat its label as tentative."
        elif threshold is None:
            status, abstain, reason = "low_confidence", True, "No score threshold for this category met the saved validation support/accuracy criterion. A high score alone does not support a classification."
        elif score < threshold:
            status, abstain, reason = "low_confidence", True, "The score does not meet a category threshold supported by the saved validation evidence; independent verification is needed."
        if details["unknown_token_ratio"] > .5:
            hashed = metadata["config"].get("feature_contract") == "verity-isolated-word-hash-v1"
            warnings.append("Many analyzed words are outside the explicit vocabulary and use hash fallback; they may include rare training words or hash collisions. This prediction may be unreliable." if hashed else "Many input words are outside the explicit vocabulary. Vocabulary absence does not prove absence from training; this prediction may be unreliable.")
            status, abstain, reason = "unfamiliar_input", True, ("More than half of analyzed words require hash fallback. This conservative vocabulary-coverage heuristic is not proof that those words were absent from training." if hashed else "More than half of the analyzed words are outside this model's vocabulary. This is an input heuristic, not a validated error probability.")
        if len(tokens) > 80:
            warnings.append("Training used short Reddit titles. Long articles may be outside the training distribution.")
            status, abstain, reason = "outside_training_scope", True, "This input exceeds 80 tokens; the model was trained on short Reddit titles."
        if details["truncated"]:
            warnings.append(f"Only the first {vocab.max_length} tokens were analyzed by this CNN.")
            status, abstain, reason = "outside_training_scope", True, f"This CNN analyzed only the first {vocab.max_length} tokens; its category score does not describe the complete input."
        return {
            "model_id": metadata["id"], "model_name": metadata["name"], "task": metadata["task"],
            "label": labels[str(label_id)], "label_id": label_id,
            "probabilities": [{"label": labels[str(i)], "label_id": i, "probability": float(p)} for i, p in enumerate(probabilities)],
            "model_score": score,
            "uncertainty": "low_vocabulary_coverage" if details["unknown_token_ratio"] > .5 else ("validation_calibrated_score" if calibrated else "uncalibrated_model_score"),
            "reliability": {"calibrated":calibrated, "temperature":calibration["temperature"] if calibrated else 1.,
                "status":status, "abstain":abstain, "reason":reason, "threshold":threshold,
                "validation_evidence":evidence},
            "warnings": warnings, "input": details, "latency_ms": round((time.perf_counter() - start) * 1000, 2),
        }
