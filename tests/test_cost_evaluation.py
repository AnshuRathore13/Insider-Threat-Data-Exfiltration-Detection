"""Unit tests for security cost modeling, cost-optimal thresholding, and Precision@K curves."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.cost_evaluation import (
    DualLayerEnsembleScorer,
    SecurityCostConfig,
    compute_security_cost,
    evaluate_cost_curve_over_thresholds,
    evaluate_precision_recall_at_k_curve,
    tune_cost_optimal_threshold,
)


def test_security_cost_computation_and_savings() -> None:
    """Verify TP/FP/FN cost arithmetic and baseline savings."""
    cfg = SecurityCostConfig(fp_triage_cost=50.0, fn_breach_cost=10000.0, tp_response_cost=100.0)
    # 1 TP (idx 0), 1 FN (idx 1), 1 FP (idx 2), 2 TN (idx 3, 4)
    y_true = np.array([1, 1, 0, 0, 0])
    y_pred = np.array([1, 0, 1, 0, 0])

    res = compute_security_cost(y_true, y_pred, cfg)
    assert res["counts"]["true_positives"] == 1
    assert res["counts"]["false_negatives"] == 1
    assert res["counts"]["false_positives"] == 1
    assert res["counts"]["true_negatives"] == 2

    bd = res["cost_breakdown"]
    # Total = 1*50 + 1*10000 + 1*100 = 10150
    assert bd["total_security_cost"] == pytest.approx(10150.0)
    # Baseline = 2 threats * 10000 = 20000
    assert bd["baseline_no_detection_cost"] == pytest.approx(20000.0)
    assert bd["net_savings"] == pytest.approx(9850.0)


def test_security_cost_validation_errors() -> None:
    """Verify invalid cost configs and mismatched inputs raise ValueError."""
    with pytest.raises(ValueError):
        SecurityCostConfig(fp_triage_cost=-10.0)

    with pytest.raises(ValueError):
        compute_security_cost([], [])

    with pytest.raises(ValueError):
        compute_security_cost([1, 0], [1])


def test_cost_optimal_threshold_prefers_lower_cutoff_under_high_fn_cost() -> None:
    """When FN cost dwarfs FP cost, threshold tuning should lower cutoff to catch threats."""
    y_val = np.array([0, 0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.35, 0.45, 0.55, 0.90])

    high_fn_cfg = SecurityCostConfig(fp_triage_cost=10.0, fn_breach_cost=20000.0, tp_response_cost=50.0)
    res = tune_cost_optimal_threshold(
        y_val,
        scores,
        cost_config=high_fn_cfg,
        threshold_candidates=[0.30, 0.50, 0.70],
    )
    # At 0.50: catches both threats (TP=2, FN=0, FP=0) -> min cost = 100
    assert res["selected_threshold"] == pytest.approx(0.50)
    assert res["min_validation_security_cost"] == pytest.approx(100.0)


def test_precision_recall_at_k_curve_bounds_and_monotonic_recall() -> None:
    """Verify Recall@K increases monotonically with budget and metrics stay bounded in [0, 1]."""
    y_true = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0] * 10)  # 100 events, 30 threats
    rng = np.random.RandomState(42)
    # Correlated scores
    scores = y_true * 0.6 + rng.uniform(0.0, 0.5, size=100)

    curve = evaluate_precision_recall_at_k_curve(
        y_true,
        scores,
        budget_ratios=[0.05, 0.10, 0.20, 0.50],
    )
    assert len(curve) == 4
    recalls = [pt["recall_at_k"] for pt in curve]
    assert all(recalls[i] <= recalls[i + 1] for i in range(len(recalls) - 1))
    assert all(0.0 <= pt["precision_at_k"] <= 1.0 for pt in curve)
    assert all(0.0 <= pt["recall_at_k"] <= 1.0 for pt in curve)


def test_evaluate_cost_curve_over_thresholds() -> None:
    """Verify cost curve sweep returns expected fields across thresholds."""
    y_true = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.3, 0.7, 0.9])
    curve = evaluate_cost_curve_over_thresholds(y_true, scores, n_points=5)
    assert len(curve) == 5
    assert all("total_security_cost" in pt and "threshold" in pt for pt in curve)


def test_dual_layer_ensemble_scorer_clipping_and_blending() -> None:
    """Verify ensemble min-max calibration uses reference bounds and clips test scores to [0, 1]."""
    ens = DualLayerEnsembleScorer(xgb_weight=0.75)
    ens.fit_normalizer(np.array([0.4, 0.5, 0.6]))

    xgb_probs = np.array([0.8, 0.2])
    iso_test = np.array([0.7, 0.3])  # Outside reference [0.4, 0.6] -> clips to [1.0, 0.0]
    blended = ens.score(xgb_probs, iso_test)

    assert blended[0] == pytest.approx(0.75 * 0.8 + 0.25 * 1.0)
    assert blended[1] == pytest.approx(0.75 * 0.2 + 0.25 * 0.0)
