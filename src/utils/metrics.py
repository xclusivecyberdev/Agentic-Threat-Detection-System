"""Evaluation metric helpers."""
import numpy as np
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, f1_score, accuracy_score,
)


def compute_metrics(y_true, y_pred, y_proba=None, class_names=None):
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "report": classification_report(y_true, y_pred,
                                        target_names=class_names, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
    }
    if y_proba is not None:
        try:
            metrics["roc_auc"] = roc_auc_score(
                y_true, y_proba, multi_class="ovr", average="macro")
        except Exception:
            metrics["roc_auc"] = None
    return metrics
