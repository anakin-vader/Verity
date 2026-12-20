"""Verified image/fusion checkpoints, independent of the preserved text registry."""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from threading import BoundedSemaphore, RLock

import numpy as np
import torch

from .calibration import softmax_scores
from .labels import label_map
from .preprocessing import PREPROCESSING_VERSION, Vocabulary, tokenize
from tools.windows_io import read_bounded_bytes


def _finite(value, low=0., high=None):
    return (type(value) in (int, float) and math.isfinite(value) and value >= low
            and (high is None or value <= high))


def _validate_registry(registry):
    if not isinstance(registry, dict) or not isinstance(registry.get("models"), list):
        raise ValueError("Media registry structure is invalid.")
    if registry.get("preprocessing_version", PREPROCESSING_VERSION) != PREPROCESSING_VERSION:
        raise ValueError("Media preprocessing is incompatible.")
    ids = {}
    for entry in registry["models"]:
        if (not isinstance(entry, dict) or not isinstance(entry.get("id"), str) or not entry["id"]
                or not isinstance(entry.get("name"), str) or not entry["name"]
                or entry.get("modality") not in {"image", "multimodal"}
                or entry.get("task") not in {"binary", "six_class"}
                or not isinstance(entry.get("status"), str) or entry["id"] in ids):
            raise ValueError("Media model metadata is invalid or duplicated.")
        ids[entry["id"]] = entry
    for modality in ("image", "multimodal"):
        for task, suffix in (("binary", ""), ("six_class", "_six_class")):
            chosen = registry.get(f"selected_{modality}{suffix}_model_id")
            if chosen is not None and (not isinstance(chosen, str) or chosen not in ids
                    or ids[chosen]["modality"] != modality or ids[chosen]["task"] != task):
                raise ValueError("Selected media model does not match its modality/task.")
    return registry


class MediaPredictor:
    def __init__(self, artifact_dir: Path, *, allow_synthetic: bool = False):
        self.artifact_dir = Path(artifact_dir).resolve()
        path = self.artifact_dir / "media_registry.json"
        self.registry = {"models": []}
        self.allow_synthetic = allow_synthetic
        self._cache: dict[str, tuple] = {}
        self._lock = RLock()
        self._request_limit = BoundedSemaphore(2)
        self.errors: dict[str, str] = {}
        self._registry_path = path
        self._registry_stamp = object()  # First publication is checked through the same recovery path.
        self._registry_error: str | None = None
        try:
            self._refresh_registry()
        except RuntimeError:
            # Keep text serving and allow a later valid atomic publication to recover.
            pass

    def _stamp(self):
        try:
            stat = self._registry_path.stat()
            return stat.st_mtime_ns, stat.st_size, stat.st_ino, stat.st_ctime_ns
        except FileNotFoundError:
            return None

    def _refresh_registry(self):
        """Discover atomic deployments while the text application stays online."""
        with self._lock:
            stamp = None
            try:
                stamp = self._stamp()
                if stamp == self._registry_stamp:
                    if self._registry_error:
                        raise RuntimeError(self._registry_error)
                    return
                def reject_constant(value):
                    raise ValueError("Nonfinite media metadata is invalid.")
                registry = _validate_registry(json.loads(read_bounded_bytes(self._registry_path, max_bytes=2 * 1024 * 1024),
                    parse_constant=reject_constant) if stamp else {"models": []})
                if self._stamp() != stamp:
                    raise ValueError("Media registry changed while it was being read; retry after publication.")
            except (OSError, ValueError, TypeError) as exc:
                self._registry_error = f"New media deployment metadata could not be verified: {exc}"
                # Do not advertise a malformed replacement or reuse its cache.
                self._registry_stamp = stamp
                self._cache.clear()
                self.registry = {"models": []}
                raise RuntimeError(self._registry_error) from exc
            self.registry = registry
            self._registry_stamp = stamp
            self._registry_error = None
            self._cache.clear()

    def default_id(self, modality: str, task: str = "binary") -> str | None:
        self._refresh_registry()
        suffix = "_six_class" if task == "six_class" else ""
        return self.registry.get(f"selected_{modality}{suffix}_model_id")

    def _metadata(self, modality: str, model_id: str | None = None) -> dict:
        self._refresh_registry()
        if model_id is None:
            failures = []
            for task in ("binary", "six_class"):
                chosen = self.default_id(modality, task)
                if chosen is not None:
                    try:
                        entry = self._metadata(modality, chosen)
                        self._load(entry)
                        return entry
                    except (ValueError, RuntimeError) as exc:
                        failures.append(str(exc))
            if failures:
                raise RuntimeError("No selected media checkpoint could be verified: " + "; ".join(failures))
            raise RuntimeError("No verified media default is selected.")
        chosen = model_id
        entry = next((m for m in self.registry.get("models", []) if m.get("id") == chosen), None)
        if entry is None or entry.get("modality") != modality:
            raise ValueError(f"Unknown {modality} model: {chosen}")
        if entry.get("status") != "ready":
            raise RuntimeError("This media model has not passed deployment verification.")
        return entry

    def has_models(self, modality: str) -> bool:
        self._refresh_registry()
        return any(entry["modality"] == modality for entry in self.registry["models"])

    def available(self, modality: str) -> bool:
        try:
            self._refresh_registry()
            failures = []
            for task in ("binary", "six_class"):
                chosen = self.default_id(modality, task)
                if chosen:
                    try:
                        self._load(self._metadata(modality, chosen))
                        self.errors.pop(modality, None)
                        return True
                    except Exception as exc:
                        failures.append(str(exc))
            if failures:
                raise RuntimeError("; ".join(failures))
            self.errors.pop(modality, None)
            return False
        except Exception as exc:
            self.errors[modality] = str(exc)
            return False

    def list_models(self) -> list[dict]:
        try:
            self._refresh_registry()
        except RuntimeError:
            return []
        result = []
        for entry in self.registry["models"]:
            public = {k: v for k, v in entry.items() if k not in {"artifact_path", "files", "config"}}
            public["selected"] = entry["id"] == self.default_id(entry["modality"], entry["task"])
            if entry["status"] == "ready":
                try:
                    self._load(entry)
                except Exception:
                    public.update(status="unavailable", selected=False,
                                  availability_reason="Model artifacts or verification evidence could not be loaded.")
            result.append(public)
        return result

    def _load(self, entry: dict) -> tuple:
        try:
            return self._load_verified(entry)
        except RuntimeError:
            raise
        except Exception as exc:
            # Checkpoint, JSON and vocabulary failures describe deployment, not input.
            raise RuntimeError("Media artifacts could not be loaded or verified.") from exc

    def _load_verified(self, entry: dict) -> tuple:
        with self._lock:
            if entry["id"] in self._cache:
                return self._cache[entry["id"]]
            try:
                from PIL import Image  # noqa: F401 - require the actual decoder before advertising availability
            except ImportError as exc:
                raise RuntimeError("Image decoding needs Pillow; start the application with the existing GPU environment.") from exc
            if entry.get("source_kind") != "official_fakeddit_multimodal" and not self.allow_synthetic:
                raise RuntimeError("Synthetic or unverified datasets cannot become production media models.")
            verification = entry.get("verification", {})
            if (not isinstance(verification, dict) or verification.get("passed") is not True
                    or type(verification.get("cpu_inference_cases")) is not int or verification["cpu_inference_cases"] <= 0):
                raise RuntimeError("Media inference verification evidence is missing.")
            if entry.get("labels") != {str(key): value for key, value in label_map(entry["task"]).items()}:
                raise RuntimeError("Media label mapping does not match Fakeddit semantics.")
            if not isinstance(entry.get("artifact_path"), str) or not isinstance(entry.get("files"), dict):
                raise RuntimeError("Media artifact manifest is invalid.")
            directory = (self.artifact_dir / entry["artifact_path"]).resolve()
            if not directory.is_relative_to(self.artifact_dir):
                raise RuntimeError("Media artifacts must stay inside the application artifact directory.")
            files = {}
            for name, expected in entry["files"].items():
                if (not isinstance(name, str) or not isinstance(expected, str) or len(expected) != 64
                        or any(value not in "0123456789abcdef" for value in expected)):
                    raise RuntimeError("Media artifact hash manifest is invalid.")
                path = (directory / name).resolve()
                if not path.is_relative_to(directory) or not path.is_file():
                    raise RuntimeError("Media artifact missing or unsafe.")
                digest = hashlib.sha256()
                with path.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(chunk)
                if digest.hexdigest() != expected:
                    raise RuntimeError("Media artifact integrity verification failed.")
                files[name] = path
            if "weights.pt" not in files or "config.json" not in files:
                raise RuntimeError("Media checkpoint/configuration missing.")
            if not self.allow_synthetic:
                if ("verification.json" not in files or verification.get("sha256") != entry["files"]["verification.json"]
                        or not isinstance(verification.get("path"), str)
                        or (self.artifact_dir / verification["path"]).resolve() != files["verification.json"]):
                    raise RuntimeError("Media deployment lacks hashed CPU verification evidence.")
                proof = json.loads(files["verification.json"].read_text(encoding="utf-8"))
                if (not isinstance(proof, dict) or proof.get("passed") is not True
                        or type(proof.get("cpu_inference_cases")) is not int
                        or proof.get("cpu_inference_cases") != verification["cpu_inference_cases"]):
                    raise RuntimeError("Media CPU verification does not match its hashed evidence.")
            config = json.loads(files["config.json"].read_text(encoding="utf-8"))
            classes = 2 if entry["task"] == "binary" else 6
            if (not isinstance(config, dict) or config != entry.get("config") or config.get("modality") != entry["modality"]
                    or config.get("task") != entry["task"] or type(config.get("num_classes")) is not int or config["num_classes"] != classes
                    or type(config.get("image_size")) is not int or not 32 <= config["image_size"] <= 512):
                raise RuntimeError("Media configuration does not match its deployment manifest.")
            calibration = entry.get("calibration")
            if calibration is not None:
                if "calibration.json" not in files:
                    raise RuntimeError("Media calibration claim lacks its hashed evidence file.")
                recorded = json.loads(files["calibration.json"].read_text(encoding="utf-8"))
                if recorded != calibration:
                    raise RuntimeError("Media calibration does not match verified evidence.")
                self._validate_calibration(calibration, classes)
            from .image_models import build_image_model

            model = build_image_model(config)
            model.load_state_dict(torch.load(files["weights.pt"], map_location="cpu", weights_only=True))
            model.eval()
            vocab = Vocabulary.from_dict(json.loads(files["vocabulary.json"].read_text(encoding="utf-8"))) if "vocabulary.json" in files else None
            if entry["modality"] == "multimodal" and vocab is None:
                raise RuntimeError("Fusion vocabulary is missing.")
            if "calibration.json" in files and calibration is None:
                raise RuntimeError("Hashed media calibration is missing from deployment metadata.")
            result = (model, vocab, config)
            self._cache[entry["id"]] = result
            return result

    def _validate_calibration(self, calibration, classes):
        if (not isinstance(calibration, dict) or calibration.get("method") != "temperature_scaling"
                or not _finite(calibration.get("temperature")) or calibration["temperature"] <= 0
                or type(calibration.get("sample_count")) is not int or calibration["sample_count"] <= 0):
            raise RuntimeError("Media calibration metadata is invalid.")
        selective = calibration.get("selective")
        if not isinstance(selective, dict) or not isinstance(selective.get("by_class"), dict):
            raise RuntimeError("Media selective calibration evidence is invalid.")
        if not self.allow_synthetic and (calibration.get("source_split") != "official validation calibration partition"
                or selective.get("source_split") != "official validation tuning partition"):
            raise RuntimeError("Media calibration must use the separate official validation partitions.")
        if not self.allow_synthetic and (not _finite(selective.get("target_accuracy"), high=1.)
                or type(selective.get("minimum_support")) is not int or selective["minimum_support"] <= 0):
            raise RuntimeError("Media selective validation criteria are missing.")
        if set(selective["by_class"]) != {str(index) for index in range(classes)}:
            raise RuntimeError("Media selective classes do not match the checkpoint.")
        for evidence in selective["by_class"].values():
            if not isinstance(evidence, dict):
                raise RuntimeError("Media selective category evidence is invalid.")
            threshold = evidence.get("threshold")
            if threshold is not None and (not _finite(threshold, high=1.)
                    or type(evidence.get("sample_count")) is not int or evidence["sample_count"] <= 0
                    or any(not _finite(evidence.get(key), high=1.) for key in ("accuracy", "wilson_95_lower", "coverage"))):
                raise RuntimeError("Media supported threshold evidence is invalid.")
            if threshold is not None and (evidence["sample_count"] < selective.get("minimum_support", 1)
                    or evidence["wilson_95_lower"] < selective.get("target_accuracy", 0.)
                    or evidence["wilson_95_lower"] > evidence["accuracy"]):
                raise RuntimeError("Media threshold does not meet its saved validation criteria.")

    def predict(self, modality: str, image_base64: str | None, *, text: str | None = None,
                model_id: str | None = None, image_url: str | None = None) -> dict:
        # Bound concurrent decoded RGB buffers as well as model execution.
        with self._request_limit:
            return self._predict(modality, image_base64, text=text, model_id=model_id, image_url=image_url)

    def _predict(self, modality: str, image_base64: str | None, *, text: str | None = None,
                 model_id: str | None = None, image_url: str | None = None) -> dict:
        started = time.perf_counter()
        if image_url is not None:
            raise ValueError("Upload a local image. Remote image URLs are not fetched.")
        if image_base64 is None:
            raise ValueError("An image upload is required.")
        entry = self._metadata(modality, model_id)
        model, vocabulary, config = self._load(entry)
        # A text-only CPU installation need not have image decoding dependencies.
        from .upload_preprocessing import decode_upload, upload_tensor

        image, diagnostics = decode_upload(image_base64)
        image_size = image.size
        try:
            pixels = upload_tensor(image, config["image_size"]).unsqueeze(0)
        finally:
            image.close()
        details = {"token_count": 0, "unknown_token_ratio": 0., "truncated": False, **diagnostics}
        ids = None
        if modality == "multimodal":
            if not isinstance(text, str) or not 3 <= len(text.strip()) <= 12000 or not tokenize(text):
                raise ValueError("Provide a meaningful title with the associated image.")
            encoded, text_details = vocabulary.encode(text)
            ids = torch.tensor([encoded], dtype=torch.long)
            details.update(text_details)
        try:
            with self._lock, torch.inference_mode():
                logits = model(pixels, ids) if modality == "multimodal" else model(pixels)
        except Exception as exc:
            raise RuntimeError("Media model execution failed.") from exc
        expected_shape = (1, 1 if entry["task"] == "binary" else 6)
        if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != expected_shape or not torch.isfinite(logits).all():
            raise RuntimeError("The media model returned invalid or nonfinite outputs.")
        calibration = entry.get("calibration")
        calibrated = bool(calibration and calibration.get("method") == "temperature_scaling" and calibration.get("sample_count", 0) > 0)
        temperature = calibration["temperature"] if calibrated else 1.
        scores = softmax_scores(logits.numpy(), temperature)[0]
        if scores.shape != (2 if entry["task"] == "binary" else 6,) or not np.isfinite(scores).all():
            raise RuntimeError("The media model returned invalid category scores.")
        category = int(np.argmax(scores))
        evidence = calibration.get("selective", {}).get("by_class", {}).get(str(category)) if calibrated else None
        threshold = evidence.get("threshold") if evidence else None
        status, abstain = "supported", False
        reason = "The score meets this category's validation-derived selective threshold. This remains a dataset classification."
        if not calibrated:
            status, abstain = "low_confidence", True
            reason = "This model has no validated calibration and selective threshold; its category is tentative."
        elif threshold is None:
            status, abstain = "low_confidence", True
            reason = "No threshold qualified for this category in validation. A high score alone cannot support a classification."
        elif scores[category] < threshold:
            status, abstain = "low_confidence", True
            reason = "The category score is below its saved validation-derived selective threshold."
        if details["unknown_token_ratio"] > .5:
            status, abstain = "unfamiliar_input", True
            reason = "More than half the analyzed text tokens are unseen. This is a vocabulary heuristic, not a validated error probability."
        if details["truncated"]:
            status, abstain = "outside_training_scope", True
            reason = f"Only the first {vocabulary.max_length} text tokens were analyzed. The category score does not describe the full text."
        if min(image_size) < 32:
            status, abstain = "outside_training_scope", True
            reason = "This image is very small; resizing cannot recover detail. This is an input-quality heuristic."
        warnings_list = ["This predicts weakly supervised Fakeddit categories; it does not verify claims or whether an image is authentic.",
                         "Fakeddit categories do not identify AI-generated versus human-created images.",
                         "Category scores are not probabilities that a factual claim is true.",
                         "Unfamiliar sources, events and manipulated images can still produce incorrect classifications."]
        return {"model_id": entry["id"], "model_name": entry["name"], "modality": modality, "task": entry["task"],
                "label": entry["labels"][str(category)], "label_id": category,
                "probabilities": [{"label_id": i, "label": entry["labels"][str(i)], "probability": float(score)} for i, score in enumerate(scores)],
                "model_score": float(scores[category]), "uncertainty": "validation_calibrated_score" if calibrated else "uncalibrated_model_score",
                "warnings": warnings_list, "input": details, "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                "reliability": {"calibrated": calibrated, "temperature": temperature, "status": status, "abstain": abstain,
                                "reason": reason, "threshold": threshold, "validation_evidence": evidence}}
