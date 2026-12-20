"""Validation-only score calibration and selective classification evidence."""
from __future__ import annotations
import math
import numpy as np
import torch

def softmax_scores(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    if logits.ndim not in {1, 2} or not len(logits) or not np.isfinite(logits).all():
        raise ValueError("Logits must be nonempty finite one- or two-dimensional values")
    if logits.ndim == 1 or logits.shape[1] == 1:
        logits = np.column_stack((np.zeros(len(logits)), logits.reshape(-1)))
    shifted = logits / temperature
    shifted -= shifted.max(axis=1, keepdims=True)
    scores = np.exp(shifted)
    return scores / scores.sum(axis=1, keepdims=True)

def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Fit a single positive scalar on a dedicated calibration subset only."""
    logits = np.asarray(logits)
    softmax_scores(logits)  # Validate shape and finite values before optimization.
    if logits.ndim == 1 or logits.shape[1] == 1:
        logits = np.column_stack((np.zeros(len(logits)), logits.reshape(-1)))
    x = torch.tensor(logits, dtype=torch.float64)
    labels = np.asarray(labels)
    if not np.isfinite(labels).all() or not np.equal(labels,np.floor(labels)).all():
        raise ValueError("Calibration labels must be finite integer class IDs")
    y = torch.tensor(labels, dtype=torch.long)
    if y.ndim != 1 or len(y) != len(x) or y.min() < 0 or y.max() >= x.shape[1]:
        raise ValueError("Calibration labels must match logits and valid class IDs")
    log_temperature = torch.zeros((), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temperature], lr=.1, max_iter=60, line_search_fn="strong_wolfe")
    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(x / log_temperature.exp().clamp(.2, 10), y)
        loss.backward()
        return loss
    optimizer.step(closure)
    fitted = float(log_temperature.detach().exp().clamp(.2, 10))
    raw = torch.nn.functional.cross_entropy(x, y).item()
    calibrated = torch.nn.functional.cross_entropy(x / fitted, y).item()
    return fitted if calibrated <= raw else 1.0

def expected_calibration_error(labels, probabilities, bins: int = 15) -> float:
    scores = np.asarray(probabilities)
    confidence = scores.max(axis=1)
    correct = (scores.argmax(axis=1) == labels)
    result = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for index in range(bins):
        mask = (confidence > edges[index]) & (confidence <= edges[index + 1])
        if mask.any(): result += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(result)

def wilson_lower(correct: int, total: int, z: float = 1.96) -> float:
    if not total: return 0.0
    p = correct / total
    return float((p + z*z/(2*total) - z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))) / (1+z*z/total))

def selective_thresholds(labels, probabilities, target_accuracy=.85, minimum_support=100) -> dict:
    """A supported score threshold per predicted category, using tuning data."""
    labels = np.asarray(labels)
    scores = np.asarray(probabilities)
    prediction, confidence = scores.argmax(axis=1), scores.max(axis=1)
    evidence = {}
    for category in range(scores.shape[1]):
        chosen = None
        for threshold in np.arange(.5, .991, .025):
            mask = (prediction == category) & (confidence >= threshold)
            count = int(mask.sum())
            correct = int((prediction[mask] == labels[mask]).sum())
            if count >= minimum_support and wilson_lower(correct, count) >= target_accuracy:
                chosen = {"threshold": round(float(threshold), 3), "sample_count": count,
                          "accuracy": correct/count, "wilson_95_lower": wilson_lower(correct,count),
                          "coverage": count/len(labels)}
                break
        evidence[str(category)] = chosen or {"threshold": None, "sample_count": 0,
                                            "reason": "No tested threshold met the validation support/accuracy criterion"}
    return {"target_accuracy": target_accuracy, "minimum_support": minimum_support,
            "source_split": "official validation tuning partition", "by_class": evidence}

def paired_macro_f1_interval(labels, candidate_predictions, previous_predictions, num_classes=2, seed=42, repetitions=500) -> dict:
    from sklearn.metrics import f1_score
    labels = np.asarray(labels)
    candidate_predictions = np.asarray(candidate_predictions)
    previous_predictions = np.asarray(previous_predictions)
    generator = np.random.default_rng(seed)
    delta = []
    for _ in range(repetitions):
        indices = generator.integers(0, len(labels), len(labels))
        delta.append(f1_score(labels[indices], candidate_predictions[indices], labels=list(range(num_classes)), average="macro", zero_division=0)
                     - f1_score(labels[indices], previous_predictions[indices], labels=list(range(num_classes)), average="macro", zero_division=0))
    return {"lower_95": float(np.quantile(delta,.025)), "upper_95": float(np.quantile(delta,.975)),
            "bootstrap_repetitions": repetitions, "seed": seed, "scope": "paired unique-title samples; does not account for event/source clustering"}
