"""Evaluation metrics: macro-F1, balanced accuracy, per-class recall (numpy only).

Because the test set keeps the natural class distribution (nv = 67 %), plain
accuracy is not reported. Classes with no true sample (recall) or no true and no
predicted sample (F1) are undefined and left out of the averages; on the test
set all seven classes are present, so this only matters for tiny validation sets.
"""
from __future__ import annotations

import numpy as np

from .splits import CLASSES


def confusion_matrix(y_true, y_pred, num_classes: int = len(CLASSES)) -> np.ndarray:
    """Rows = true class, columns = predicted class."""
    y_true, y_pred = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def compute_metrics(y_true, y_pred, class_names=CLASSES) -> dict:
    """Return macro_f1, balanced_acc, accuracy (for reference), recall_<class>, and the confusion matrix.

    ``y_pred`` are class indices; if you have logits use ``logits.argmax(1)`` first.
    """
    n = len(class_names)
    cm = confusion_matrix(y_true, y_pred, n)
    tp = np.diag(cm).astype(float)
    support = cm.sum(1).astype(float)      # true samples per class
    predicted = cm.sum(0).astype(float)    # predicted samples per class
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.where(support > 0, tp / support, np.nan)
        f1 = np.where(support + predicted > 0, 2 * tp / (support + predicted), np.nan)
    out = {
        "macro_f1": float(np.nanmean(f1)),
        "balanced_acc": float(np.nanmean(recall)),
        "accuracy": float(tp.sum() / cm.sum()),
        "confusion_matrix": cm,
    }
    for name, r in zip(class_names, recall):
        out[f"recall_{name}"] = float(r)
    return out
