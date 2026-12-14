"""Multiclass metrics computed from saved probabilities."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def confusion(y_true: np.ndarray, y_pred: np.ndarray, classes: int = 4) -> np.ndarray:
    matrix = np.zeros((classes, classes), dtype=int)
    np.add.at(matrix, (y_true, y_pred), 1)
    return matrix


def per_class(matrix: np.ndarray) -> list[dict]:
    """One-vs-rest precision, sensitivity, specificity and F1 per class."""
    total = matrix.sum()
    rows = []
    for k in range(len(matrix)):
        tp = matrix[k, k]
        fn = matrix[k].sum() - tp
        fp = matrix[:, k].sum() - tp
        tn = total - tp - fn - fp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({
            "class_index": k, "precision": float(precision), "sensitivity": float(recall),
            "specificity": float(tn / (tn + fp)) if tn + fp else 0.0, "f1": float(f1),
            "support": int(tp + fn),
        })
    return rows


def summarise(matrix: np.ndarray) -> dict:
    rows = per_class(matrix)
    support = np.array([r["support"] for r in rows])
    out = {"accuracy": float(np.trace(matrix) / matrix.sum())}
    for key in ("precision", "sensitivity", "specificity", "f1"):
        values = np.array([r[key] for r in rows])
        out[f"macro_{key}"] = float(values.mean())
        out[f"weighted_{key}"] = float((values * support).sum() / support.sum())
    # single-label multiclass: micro precision = micro recall = micro F1 = accuracy
    out["micro_f1"] = out["accuracy"]
    out["balanced_accuracy"] = out["macro_sensitivity"]
    return out


def metrics_from_probabilities(y_true: np.ndarray, prob: np.ndarray) -> dict:
    matrix = confusion(y_true, prob.argmax(axis=1), prob.shape[1])
    out = summarise(matrix)
    aucs = [
        float(roc_auc_score(y_true == k, prob[:, k]))
        if 0 < (y_true == k).sum() < len(y_true) else float("nan")
        for k in range(prob.shape[1])
    ]
    out["macro_auc"] = float(np.mean(aucs))
    out["auc_per_class"] = aucs
    out["per_class"] = per_class(matrix)
    out["confusion_matrix"] = matrix.tolist()
    return out


def bootstrap_ci(y_true, prob, metric: str = "accuracy", resamples: int = 2000, seed: int = 42,
                 groups=None):
    """Percentile 95 % interval. Resamples whole groups when given, otherwise single images."""
    rng = np.random.default_rng(seed)
    pred = prob.argmax(axis=1)
    ids = np.arange(len(y_true)) if groups is None else np.asarray(groups)
    members = [np.flatnonzero(ids == g) for g in np.unique(ids)]
    values = []
    for _ in range(resamples):
        chosen = rng.integers(0, len(members), len(members))
        idx = np.concatenate([members[i] for i in chosen])
        values.append(summarise(confusion(y_true[idx], pred[idx], prob.shape[1]))[metric])
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)
