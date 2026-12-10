"""Security Evaluation Metrics Suite for Threat and Anomaly Detection.

Implements standard classification metrics alongside cybersecurity-specific operational
evaluations (Precision@K for Security Operations Center analyst alert triage).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_precision_at_k(
    y_true: Union[pd.Series, np.ndarray, list[int]],
    y_scores: Union[pd.Series, np.ndarray, list[float]],
    k: Optional[int] = None,
    ratio: Optional[float] = 0.01,
) -> tuple[float, int, float]:
    """Calculate Precision@K for ranked threat alerts against an analyst budget.

    In a Security Operations Center (SOC), human security analysts have fixed
    daily review bandwidth. Precision@K evaluates how many of the top-K highest
    scoring alerts were confirmed threats.

    Args:
        y_true: Ground-truth binary labels (1=threat, 0=normal).
        y_scores: Continuous anomaly/threat scores (higher = more suspicious).
        k: Explicit integer count of top alerts to inspect.
        ratio: Fraction of total events representing analyst review budget (default 1%).
               Used when k is None.

    Returns:
        Tuple of (precision_at_k, actual_k, baseline_prevalence).

    Raises:
        ValueError: If y_true and y_scores length mismatch or inputs are empty.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_scores_arr = np.asarray(y_scores, dtype=float)

    n_samples = len(y_true_arr)
    if n_samples == 0:
        raise ValueError("Cannot calculate Precision@K on empty arrays.")
    if len(y_scores_arr) != n_samples:
        raise ValueError(
            f"Length mismatch: y_true ({n_samples}) vs y_scores ({len(y_scores_arr)})."
        )

    # Determine K
    if k is not None:
        target_k = int(k)
    elif ratio is not None:
        # Standard rounding behavior for ratio
        target_k = max(1, int(math.floor(ratio * n_samples)))
    else:
        target_k = max(1, int(math.floor(0.01 * n_samples)))

    # Clamp K between 1 and n_samples
    actual_k = max(1, min(target_k, n_samples))

    # Stable descending sort by score (break ties by original index)
    ranked_indices = np.argsort(-y_scores_arr, kind="mergesort")[:actual_k]

    top_k_labels = y_true_arr[ranked_indices]
    true_positives = int(np.sum(top_k_labels == 1))
    prec_at_k = float(true_positives / actual_k)

    # Random-ranking baseline is the prevalence of threats across all eligible events
    total_threats = int(np.sum(y_true_arr == 1))
    baseline_prevalence = float(total_threats / n_samples)

    return prec_at_k, actual_k, baseline_prevalence


def compute_binary_confusion_matrix(
    y_true: Union[pd.Series, np.ndarray, list[int]],
    y_pred: Union[pd.Series, np.ndarray, list[int]],
    labels: Tuple[int, int] = (0, 1),
) -> np.ndarray:
    """Compute confusion matrix explicitly enforcing expected binary labels [0, 1].

    Guarantees a consistent 2x2 shape even when y_true and y_pred contain
    only a single class (e.g. all 0s or all 1s).

    Args:
        y_true: Ground truth binary labels.
        y_pred: Predicted binary labels.
        labels: Tuple of expected binary labels (default: (0, 1)).

    Returns:
        2x2 numpy array: [[TN, FP], [FN, TP]].
    """
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    return confusion_matrix(y_t, y_p, labels=list(labels))


def compute_security_metrics(
    y_true: Union[pd.Series, np.ndarray, list[int]],
    y_pred: Union[pd.Series, np.ndarray, list[int]],
    y_scores: Optional[Union[pd.Series, np.ndarray, list[float]]] = None,
    model_name: str = "ThreatModel",
    operational_threshold: Optional[float] = None,
    analyst_budget_ratio: float = 0.01,
) -> dict[str, Any]:
    """Compute comprehensive performance and operational SOC triage metrics.

    Args:
        y_true: Ground truth binary targets {0, 1}.
        y_pred: Binary predictions {0, 1}.
        y_scores: Optional continuous threat scores (higher = more anomalous).
        model_name: Identifier for model reporting.
        operational_threshold: Decision threshold used to map scores to predictions.
        analyst_budget_ratio: Review budget ratio for Precision@K (default 1%).

    Returns:
        Structured dictionary of performance metrics.
    """
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    n_total = len(y_t)

    # Explicit labels [0, 1] ensures 2x2 shape across single-class inputs
    cm = compute_binary_confusion_matrix(y_t, y_p, labels=(0, 1))
    tn, fp, fn, tp = cm.ravel()

    acc = float(accuracy_score(y_t, y_p))

    # Calculate balanced accuracy safely without triggering scikit-learn single-class warnings
    if len(np.unique(y_t)) > 1:
        b_acc = float(balanced_accuracy_score(y_t, y_p))
    else:
        # For single-class ground truth, balanced accuracy defaults to the class recall (accuracy)
        b_acc = acc

    prec = float(precision_score(y_t, y_p, zero_division=0))
    rec = float(recall_score(y_t, y_p, zero_division=0))
    f1 = float(f1_score(y_t, y_p, zero_division=0))

    # Specificity = TN / (TN + FP)
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    # False Positive Rate = FP / (FP + TN)
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    result: dict[str, Any] = {
        "model_name": model_name,
        "sample_count": n_total,
        "operational_threshold": operational_threshold,
        "confusion_matrix": {
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
            "raw_matrix": cm.tolist(),
        },
        "classification_metrics": {
            "accuracy": acc,
            "balanced_accuracy": b_acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "specificity": specificity,
            "false_positive_rate": fpr,
        },
        "per_class": {
            "normal_class_0": {
                "support": int(tn + fp),
                "precision": float(tn / (tn + fn)) if (tn + fn) > 0 else 0.0,
                "recall": specificity,
                "f1": float(2 * tn / (2 * tn + fp + fn)) if (2 * tn + fp + fn) > 0 else 0.0,
            },
            "threat_class_1": {
                "support": int(tp + fn),
                "precision": prec,
                "recall": rec,
                "f1": f1,
            },
        },
    }

    # Threshold-independent ranking metrics (ROC-AUC & PR-AUC)
    if y_scores is not None:
        y_s = np.asarray(y_scores, dtype=float)
        # Check if true labels contain at least 2 classes
        if len(np.unique(y_t)) > 1:
            try:
                result["ranking_metrics"] = {
                    "roc_auc": float(roc_auc_score(y_t, y_s)),
                    "pr_auc": float(average_precision_score(y_t, y_s)),
                }
            except Exception:
                result["ranking_metrics"] = {"roc_auc": None, "pr_auc": None}
        else:
            result["ranking_metrics"] = {"roc_auc": None, "pr_auc": None}

        # Precision@K evaluations
        p_at_1pct, k_1pct, baseline_prev = compute_precision_at_k(
            y_true=y_t,
            y_scores=y_s,
            ratio=analyst_budget_ratio,
        )
        p_at_5pct, k_5pct, _ = compute_precision_at_k(
            y_true=y_t,
            y_scores=y_s,
            ratio=0.05,
        )

        result["soc_operational_metrics"] = {
            "test_threat_prevalence": baseline_prev,
            "random_baseline_precision": baseline_prev,
            "precision_at_1pct": {
                "budget_ratio": analyst_budget_ratio,
                "alerts_investigated_k": k_1pct,
                "precision": p_at_1pct,
                "lift_over_random": float(p_at_1pct / baseline_prev) if baseline_prev > 0 else 0.0,
            },
            "precision_at_5pct": {
                "budget_ratio": 0.05,
                "alerts_investigated_k": k_5pct,
                "precision": p_at_5pct,
                "lift_over_random": float(p_at_5pct / baseline_prev) if baseline_prev > 0 else 0.0,
            },
        }

    return result
