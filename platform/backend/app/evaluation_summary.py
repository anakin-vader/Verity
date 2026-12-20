"""Bounded public aggregate contract; no raw titles, paths or dataset access."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .labels import label_map
from tools.windows_io import read_bounded_bytes


def summary_hash(value: dict) -> str:
    return hashlib.sha256(json.dumps({key: item for key, item in value.items() if key != "integrity_sha256"},
        sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _score(value):
    return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1


def _count(value):
    return type(value) is int and value >= 0


def _digest(value):
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def validate_summary(value):
    if (not isinstance(value, dict) or value.get("schema_version") != 1 or value.get("available") is not True
            or value.get("scope") != "Matched official Fakeddit cohorts; category classification, not factual verification"
            or value.get("integrity_sha256") != summary_hash(value)):
        raise ValueError("Evaluation summary integrity/contract is invalid")
    for role in ("evaluation", "test"):
        cohort = value.get("cohorts", {}).get(role, {})
        if not _count(cohort.get("sample_count")) or cohort["sample_count"] == 0 or not _digest(cohort.get("id_sha256")):
            raise ValueError("Evaluation cohort evidence is missing")
    if value["cohorts"]["evaluation"]["id_sha256"] == value["cohorts"]["test"]["id_sha256"]:
        raise ValueError("Evaluation and test cohorts must remain distinct")
    if set(value.get("tasks", {})) != {"binary", "six_class"}:
        raise ValueError("Evaluation tasks are invalid")
    identifiers = set()
    for task, section in value["tasks"].items():
        labels = {str(key): item for key, item in label_map(task).items()}
        if section.get("labels") != labels or not isinstance(section.get("models"), list) or not section["models"]:
            raise ValueError("Evaluation label mapping is invalid")
        for model in section["models"]:
            if (model.get("task") != task or model.get("modality") not in {"text", "image", "multimodal"}
                    or not isinstance(model.get("name"), str) or not model["name"]
                    or not isinstance(model.get("id"), str) or model["id"] in identifiers
                    or type(model.get("experimental")) is not bool):
                raise ValueError("Evaluation model identity is invalid")
            identifiers.add(model["id"])
            if task == "six_class" and model["modality"] == "image" and model["experimental"] is not True:
                raise ValueError("Six-class image results must remain experimental")
            quality = model.get("quality", {})
            if (not isinstance(quality.get("tier"), str) or not isinstance(quality.get("limitations"), list)
                    or any(not isinstance(item, str) or not item for item in quality["limitations"])):
                raise ValueError("Evaluation quality evidence is invalid")
            metrics = model.get("metrics", {})
            if any(not _score(metrics.get(key)) for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "ece")):
                raise ValueError("Evaluation scores must be finite fractions")
            if metrics.get("sample_count") != value["cohorts"]["test"]["sample_count"]:
                raise ValueError("Model evaluation sample counts differ")
            classes = len(labels)
            matrix = metrics.get("confusion_matrix")
            per_class = metrics.get("per_class", {})
            if (not isinstance(matrix, list) or len(matrix) != classes
                    or any(not isinstance(row, list) or len(row) != classes or any(not _count(x) for x in row) for row in matrix)
                    or sum(sum(row) for row in matrix) != metrics["sample_count"] or set(per_class) != set(labels)):
                raise ValueError("Evaluation confusion matrix or class support is invalid")
            for key, item in per_class.items():
                if (any(not _score(item.get(field)) for field in ("precision", "recall", "f1-score"))
                        or item.get("support") != sum(matrix[int(key)])):
                    raise ValueError("Evaluation per-class metrics are inconsistent")
    return value


def read_summary(path: Path):
    try:
        value = json.loads(read_bounded_bytes(path, max_bytes=2 * 1024 * 1024),
                           parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
        return validate_summary(value)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"available": False, "scope": "Saved matched-cohort evaluation is unavailable; inference availability is independent",
                "source": "verified saved evaluation artifacts", "cohorts": {}, "tasks": {}}
