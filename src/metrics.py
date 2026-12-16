"""Unified evaluation metrics matching Paper Table 1 (AUROC, AUPRC, F1, Brier, C-index)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def harrell_c_index(
    event_times: np.ndarray,
    event_observed: np.ndarray,
    risk_scores: np.ndarray,
) -> float:
    """Compute Harrell's Concordance Index (C-index) for right-censored survival data.

    Higher risk_score indicates higher hazard / shorter expected time-to-event.
    """
    times = np.asarray(event_times, dtype=float)
    events = np.asarray(event_observed, dtype=int)
    scores = np.asarray(risk_scores, dtype=float)

    concordant = 0.0
    permissible = 0.0
    n = len(times)
    for i in range(n):
        if events[i] != 1:
            continue
        for j in range(n):
            if i == j:
                continue
            if times[i] < times[j]:
                permissible += 1.0
                if scores[i] > scores[j]:
                    concordant += 1.0
                elif scores[i] == scores[j]:
                    concordant += 0.5
            elif times[i] == times[j] and events[j] == 0:
                permissible += 1.0
                if scores[i] > scores[j]:
                    concordant += 1.0
                elif scores[i] == scores[j]:
                    concordant += 0.5

    if permissible == 0:
        return 0.5
    return float(concordant / permissible)


def find_optimal_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Select probability threshold maximizing F1 on training/out-of-fold probabilities."""
    prec, rec, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5
    f1s = 2.0 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-8)
    best_idx = int(np.argmax(f1s))
    return float(np.clip(thresholds[best_idx], 0.15, 0.85))


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute Accuracy, Precision, Recall, AUROC, AUPRC, F1-score, and Brier Score."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    y_pred = (y_prob >= threshold).astype(int)

    return {
        "Accuracy (%)": float(accuracy_score(y_true, y_pred) * 100.0),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "AUROC": float(roc_auc_score(y_true, y_prob)),
        "AUPRC": float(average_precision_score(y_true, y_prob)),
        "F1-score": float(f1_score(y_true, y_pred, zero_division=0)),
        "Brier score": float(brier_score_loss(y_true, y_prob)),
    }
