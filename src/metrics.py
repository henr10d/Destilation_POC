"""
Evaluation metrics: accuracy, per-class accuracy, confusion matrix, forgetting score.
"""

import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score


def compute_accuracy(y_true: list, y_pred: list) -> float:
    """Overall accuracy."""
    return accuracy_score(y_true, y_pred)


def compute_per_class_accuracy(y_true: list, y_pred: list, num_classes: int) -> dict:
    """Per-class accuracy. Returns dict class_idx -> accuracy."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    per_class = {}
    for c in range(num_classes):
        mask = y_true == c
        if mask.sum() > 0:
            per_class[c] = (y_pred[mask] == y_true[mask]).mean()
        else:
            per_class[c] = 0.0
    return per_class


def compute_confusion_matrix(y_true: list, y_pred: list, num_classes: int) -> np.ndarray:
    """Confusion matrix (num_classes x num_classes)."""
    return confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))


def forgetting_score(acc_before: float, acc_after: float) -> float:
    """
    Forgetting = drop in performance on old domain after fine-tuning.
    Positive value means we forgot.
    """
    return acc_before - acc_after


def adaptation_gain(acc_before: float, acc_after: float) -> float:
    """
    Adaptation gain = improvement on new domain after fine-tuning.
    """
    return acc_after - acc_before
