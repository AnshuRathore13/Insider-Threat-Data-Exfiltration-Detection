"""Unit tests for security metrics and SOC alert triage evaluations."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.metrics import (
    compute_binary_confusion_matrix,
    compute_precision_at_k,
    compute_security_metrics,
)


def test_precision_at_k_standard() -> None:
    """Verify Precision@K with clear top scores."""
    # 10 samples, 3 true threats (at indices 0, 1, 4)
    y_true = np.array([1, 1, 0, 0, 1, 0, 0, 0, 0, 0])
    # Scores: index 0 (0.95), index 1 (0.90), index 2 (0.85), index 4 (0.80)
    y_scores = np.array([0.95, 0.90, 0.85, 0.10, 0.80, 0.05, 0.02, 0.01, 0.01, 0.01])

    # For K=2: top 2 indices are 0 and 1 -> both true threats -> Precision@2 = 1.0
    p2, k2, prev = compute_precision_at_k(y_true, y_scores, k=2)
    assert k2 == 2
    assert p2 == 1.0
    assert prev == 0.3  # 3 / 10

    # For K=3: top 3 indices are 0, 1, 2 -> 2 threats, 1 false alarm -> Precision@3 = 2/3
    p3, k3, _ = compute_precision_at_k(y_true, y_scores, k=3)
    assert k3 == 3
    assert abs(p3 - (2 / 3)) < 1e-6


def test_precision_at_k_ratio_and_rounding() -> None:
    """Verify ratio-based K calculation with 100 samples."""
    y_true = np.zeros(100, dtype=int)
    y_true[:5] = 1  # 5% prevalence
    y_scores = np.linspace(0.0, 1.0, 100)  # Ascending, so index 99 is highest score

    # Ratio 0.01 -> K = max(1, floor(0.01 * 100)) = 1
    p_1pct, k_1pct, prev = compute_precision_at_k(y_true, y_scores, ratio=0.01)
    assert k_1pct == 1
    assert prev == 0.05


def test_precision_at_k_edge_cases() -> None:
    """Verify edge cases: empty input, length mismatch, K > N clamping."""
    # Empty inputs raise ValueError
    with pytest.raises(ValueError) as exc:
        compute_precision_at_k([], [])
    assert "Cannot calculate Precision@K on empty" in str(exc.value)

    # Length mismatch raises ValueError
    with pytest.raises(ValueError) as exc:
        compute_precision_at_k([1, 0], [0.5])
    assert "Length mismatch" in str(exc.value)

    # K larger than sample count clamps to N
    y_true = np.array([1, 0, 0])
    y_scores = np.array([0.9, 0.2, 0.1])
    p, k, _ = compute_precision_at_k(y_true, y_scores, k=50)
    assert k == 3
    assert abs(p - (1 / 3)) < 1e-6


def test_compute_security_metrics_complete() -> None:
    """Verify confusion matrix and security classification metrics."""
    y_true = np.array([1, 1, 0, 0, 0])
    y_pred = np.array([1, 0, 0, 1, 0])
    y_scores = np.array([0.9, 0.4, 0.2, 0.7, 0.1])

    # TP: 1 (idx 0), FN: 1 (idx 1), FP: 1 (idx 3), TN: 2 (idx 2, 4)
    metrics = compute_security_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_scores=y_scores,
        model_name="TestDetector",
    )

    cm = metrics["confusion_matrix"]
    assert cm["true_positives"] == 1
    assert cm["false_negatives"] == 1
    assert cm["false_positives"] == 1
    assert cm["true_negatives"] == 2

    cls_m = metrics["classification_metrics"]
    assert cls_m["accuracy"] == 3 / 5  # 0.60
    assert cls_m["recall"] == 1 / 2  # 0.50
    assert cls_m["precision"] == 1 / 2  # 0.50

    rank_m = metrics["ranking_metrics"]
    assert rank_m["roc_auc"] is not None
    assert rank_m["pr_auc"] is not None


def test_metrics_single_class_target_handled() -> None:
    """Verify metrics handle corner case of single class gracefully without crashing or warnings.

    Ensures confusion-matrix calculations explicitly pass expected binary labels [0, 1]
    so that the matrix remains a consistent 2x2 shape even when y_true/y_pred contain only one class.
    """
    y_all_zeros = np.zeros(10, dtype=int)
    y_pred = np.zeros(10, dtype=int)
    y_scores = np.random.RandomState(42).rand(10)

    # Verify direct helper produces 2x2 matrix
    cm_direct = compute_binary_confusion_matrix(y_all_zeros, y_pred, labels=(0, 1))
    assert cm_direct.shape == (2, 2)
    assert cm_direct[0, 0] == 10
    assert cm_direct[0, 1] == 0
    assert cm_direct[1, 0] == 0
    assert cm_direct[1, 1] == 0

    metrics = compute_security_metrics(
        y_true=y_all_zeros,
        y_pred=y_pred,
        y_scores=y_scores,
    )

    # Verify confusion matrix dictionary and raw 2x2 matrix
    cm_dict = metrics["confusion_matrix"]
    assert cm_dict["true_negatives"] == 10
    assert cm_dict["false_positives"] == 0
    assert cm_dict["false_negatives"] == 0
    assert cm_dict["true_positives"] == 0
    assert np.asarray(cm_dict["raw_matrix"]).shape == (2, 2)

    # Verify balanced accuracy is 1.0 without warnings
    assert metrics["classification_metrics"]["balanced_accuracy"] == 1.0
    assert metrics["ranking_metrics"]["roc_auc"] is None


def test_confusion_matrix_shape_single_class_all_ones() -> None:
    """Verify confusion matrix remains 2x2 when input contains only positive class (all 1s)."""
    y_all_ones = np.ones(8, dtype=int)
    y_pred = np.ones(8, dtype=int)

    cm = compute_binary_confusion_matrix(y_all_ones, y_pred, labels=(0, 1))
    assert cm.shape == (2, 2)
    assert cm[0, 0] == 0  # TN
    assert cm[0, 1] == 0  # FP
    assert cm[1, 0] == 0  # FN
    assert cm[1, 1] == 8  # TP

    metrics = compute_security_metrics(y_true=y_all_ones, y_pred=y_pred)
    assert np.asarray(metrics["confusion_matrix"]["raw_matrix"]).shape == (2, 2)
    assert metrics["confusion_matrix"]["true_positives"] == 8
    assert metrics["confusion_matrix"]["true_negatives"] == 0
    assert metrics["classification_metrics"]["balanced_accuracy"] == 1.0

