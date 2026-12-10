"""Cost-Sensitive Security Evaluation and Multi-Budget Precision@K Analysis.

Provides operational cybersecurity evaluation metrics beyond standard accuracy:
1. Security Cost Modeling: Quantifies asymmetric financial/operational impact of
   False Negatives (missed data breaches) vs. False Positives (analyst triage).
2. Cost-Optimal Threshold Tuning: Tunes decision thresholds on validation data
   to minimize expected security loss.
3. Multi-Budget Precision@K / Recall@K / Lift@K: Measures alert quality and threat
   capture rate across realistic Tier-1 SOC investigation bandwidths.
4. Dual-Layer Ensemble Scoring: Combines supervised XGBoost probabilities with
   calibrated unsupervised Isolation Forest anomaly scores.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from src.evaluation.metrics import compute_binary_confusion_matrix, compute_precision_at_k


@dataclass(frozen=True)
class SecurityCostConfig:
    """Asymmetric cybersecurity cost matrix configuration (in USD).

    Defaults reflect typical enterprise SOC economics:
    - Investigating a false positive alert costs ~$50 in Tier-1/Tier-2 analyst time.
    - Containing a true positive incident costs ~$150 in response/remediation effort.
    - Missing a true insider exfiltration event (False Negative) incurs ~$15,000
      in IP loss, incident forensics, and regulatory exposure.
    """

    fp_triage_cost: float = 50.0
    fn_breach_cost: float = 15000.0
    tp_response_cost: float = 150.0
    currency: str = "USD"

    def __post_init__(self) -> None:
        if self.fp_triage_cost < 0 or self.fn_breach_cost < 0 or self.tp_response_cost < 0:
            raise ValueError("Security cost parameters must be non-negative.")


def compute_security_cost(
    y_true: Union[pd.Series, np.ndarray, Sequence[int]],
    y_pred: Union[pd.Series, np.ndarray, Sequence[int]],
    cost_config: Optional[SecurityCostConfig] = None,
) -> dict[str, Any]:
    """Compute total security cost, baseline breach exposure, and net savings.

    Args:
        y_true: Ground-truth binary labels (0=normal, 1=threat).
        y_pred: Binary model predictions (0=normal, 1=threat).
        cost_config: Asymmetric cost configuration; uses default SecurityCostConfig if None.

    Returns:
        Dictionary detailing TP/FP/FN/TN counts, cost breakdown, baseline no-detection
        exposure, net savings, and percentage risk reduction.
    """
    cfg = cost_config or SecurityCostConfig()
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)

    if len(y_t) == 0:
        raise ValueError("Cannot compute security cost on empty arrays.")
    if len(y_t) != len(y_p):
        raise ValueError(f"Length mismatch: y_true ({len(y_t)}) vs y_pred ({len(y_p)}).")

    cm = compute_binary_confusion_matrix(y_t, y_p, labels=(0, 1))
    tn, fp, fn, tp = (int(x) for x in cm.ravel())

    fp_cost_total = float(fp * cfg.fp_triage_cost)
    fn_cost_total = float(fn * cfg.fn_breach_cost)
    tp_cost_total = float(tp * cfg.tp_response_cost)
    total_cost = fp_cost_total + fn_cost_total + tp_cost_total

    total_threats = tp + fn
    baseline_no_detection_cost = float(total_threats * cfg.fn_breach_cost)
    net_savings = baseline_no_detection_cost - total_cost
    cost_reduction_pct = (
        float((net_savings / baseline_no_detection_cost) * 100.0)
        if baseline_no_detection_cost > 0
        else 0.0
    )

    return {
        "currency": cfg.currency,
        "cost_config": asdict(cfg),
        "counts": {
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "true_negatives": tn,
            "total_events": len(y_t),
            "total_threats": total_threats,
        },
        "cost_breakdown": {
            "false_positive_triage_cost": fp_cost_total,
            "false_negative_breach_cost": fn_cost_total,
            "true_positive_response_cost": tp_cost_total,
            "total_security_cost": total_cost,
            "baseline_no_detection_cost": baseline_no_detection_cost,
            "net_savings": net_savings,
            "cost_reduction_pct": cost_reduction_pct,
            "cost_per_event": float(total_cost / len(y_t)),
        },
    }


def evaluate_precision_recall_at_k_curve(
    y_true: Union[pd.Series, np.ndarray, Sequence[int]],
    y_scores: Union[pd.Series, np.ndarray, Sequence[float]],
    budget_ratios: Optional[Sequence[float]] = None,
    cost_config: Optional[SecurityCostConfig] = None,
) -> list[dict[str, Any]]:
    """Evaluate Precision@K, Recall@K, Lift@K, and triage economics across SOC budgets.

    Args:
        y_true: Ground-truth binary labels (0=normal, 1=threat).
        y_scores: Continuous threat scores (higher = higher risk).
        budget_ratios: Fractions of total events reviewed by SOC analysts.
        cost_config: Optional cost matrix to compute cost if top-K alerts are actioned.

    Returns:
        List of evaluation dicts ordered by budget_ratio ascending.
    """
    cfg = cost_config or SecurityCostConfig()
    y_t = np.asarray(y_true, dtype=int)
    y_s = np.asarray(y_scores, dtype=float)

    n_samples = len(y_t)
    if n_samples == 0:
        raise ValueError("Cannot evaluate Precision@K curve on empty arrays.")
    if len(y_s) != n_samples:
        raise ValueError(f"Length mismatch: y_true ({n_samples}) vs y_scores ({len(y_s)}).")

    ratios = list(budget_ratios) if budget_ratios is not None else [
        0.005,
        0.01,
        0.02,
        0.03,
        0.05,
        0.075,
        0.10,
        0.15,
    ]
    total_threats = int(np.sum(y_t == 1))
    ranked_indices = np.argsort(-y_s, kind="mergesort")

    results: list[dict[str, Any]] = []
    for ratio in ratios:
        if not (0.0 < ratio <= 1.0):
            raise ValueError(f"Budget ratio must be in (0, 1], got {ratio}.")

        p_at_k, k_count, baseline_prev = compute_precision_at_k(
            y_true=y_t,
            y_scores=y_s,
            ratio=float(ratio),
        )
        top_k_idx = ranked_indices[:k_count]
        preds_at_k = np.zeros(n_samples, dtype=int)
        preds_at_k[top_k_idx] = 1

        tp_at_k = int(np.sum(y_t[top_k_idx] == 1))
        fp_at_k = k_count - tp_at_k
        recall_at_k = float(tp_at_k / total_threats) if total_threats > 0 else 0.0
        f1_at_k = (
            float(2 * p_at_k * recall_at_k / (p_at_k + recall_at_k))
            if (p_at_k + recall_at_k) > 0
            else 0.0
        )
        lift_at_k = float(p_at_k / baseline_prev) if baseline_prev > 0 else 0.0

        cost_info = compute_security_cost(y_t, preds_at_k, cfg)

        results.append({
            "budget_ratio": float(ratio),
            "budget_pct": float(ratio * 100.0),
            "k": int(k_count),
            "tp_at_k": tp_at_k,
            "fp_at_k": fp_at_k,
            "precision_at_k": p_at_k,
            "recall_at_k": recall_at_k,
            "f1_at_k": f1_at_k,
            "lift_at_k": lift_at_k,
            "baseline_prevalence": baseline_prev,
            "total_security_cost": cost_info["cost_breakdown"]["total_security_cost"],
            "net_savings": cost_info["cost_breakdown"]["net_savings"],
        })

    return results


def tune_cost_optimal_threshold(
    y_val: Union[pd.Series, np.ndarray, Sequence[int]],
    val_scores: Union[pd.Series, np.ndarray, Sequence[float]],
    cost_config: Optional[SecurityCostConfig] = None,
    threshold_candidates: Optional[Sequence[float]] = None,
) -> dict[str, Any]:
    """Select decision threshold on validation data minimizing total security cost.

    Args:
        y_val: Validation binary labels.
        val_scores: Validation continuous scores (higher = higher risk).
        cost_config: Security cost matrix configuration.
        threshold_candidates: Explicit thresholds to evaluate; defaults to 60 quantile/linear steps.

    Returns:
        Dictionary containing optimal threshold, minimum validation cost, and full sweep curve.
    """
    cfg = cost_config or SecurityCostConfig()
    y_v = np.asarray(y_val, dtype=int)
    scores_v = np.asarray(val_scores, dtype=float)

    if len(y_v) == 0:
        raise ValueError("Validation labels cannot be empty.")
    if len(y_v) != len(scores_v):
        raise ValueError("Length mismatch between y_val and val_scores.")

    if threshold_candidates is None:
        s_min = float(np.min(scores_v))
        s_max = float(np.max(scores_v))
        if math.isclose(s_min, s_max):
            candidates = [s_min]
        else:
            # Blend quantiles (captures dense score regions) and linear grid
            quantiles = np.quantile(scores_v, np.linspace(0.50, 0.995, 40))
            linear = np.linspace(s_min, s_max, 40)
            candidates = sorted(set(float(x) for x in np.concatenate([quantiles, linear])))
    else:
        candidates = sorted(set(float(x) for x in threshold_candidates))

    best_threshold = candidates[0]
    best_cost = float("inf")
    sweep: list[dict[str, Any]] = []

    for thresh in candidates:
        preds = (scores_v >= thresh).astype(int)
        cost_res = compute_security_cost(y_v, preds, cfg)
        total_cost = cost_res["cost_breakdown"]["total_security_cost"]
        counts = cost_res["counts"]

        tp, fp, fn = counts["true_positives"], counts["false_positives"], counts["false_negatives"]
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        sweep.append({
            "threshold": float(thresh),
            "total_security_cost": total_cost,
            "net_savings": cost_res["cost_breakdown"]["net_savings"],
            "false_positives": fp,
            "false_negatives": fn,
            "true_positives": tp,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        })

        if total_cost < best_cost:
            best_cost = total_cost
            best_threshold = float(thresh)

    return {
        "selected_threshold": best_threshold,
        "min_validation_security_cost": best_cost,
        "cost_config": asdict(cfg),
        "candidate_count": len(sweep),
        "sweep": sweep,
    }


def evaluate_cost_curve_over_thresholds(
    y_true: Union[pd.Series, np.ndarray, Sequence[int]],
    y_scores: Union[pd.Series, np.ndarray, Sequence[float]],
    cost_config: Optional[SecurityCostConfig] = None,
    n_points: int = 60,
) -> list[dict[str, Any]]:
    """Evaluate security cost across threshold range on a dataset for plotting."""
    cfg = cost_config or SecurityCostConfig()
    y_t = np.asarray(y_true, dtype=int)
    scores = np.asarray(y_scores, dtype=float)

    s_min, s_max = float(np.min(scores)), float(np.max(scores))
    thresholds = [s_min] if math.isclose(s_min, s_max) else list(np.linspace(s_min, s_max, n_points))

    curve: list[dict[str, Any]] = []
    for thresh in thresholds:
        preds = (scores >= thresh).astype(int)
        cost_res = compute_security_cost(y_t, preds, cfg)
        bd = cost_res["cost_breakdown"]
        cnt = cost_res["counts"]
        curve.append({
            "threshold": float(thresh),
            "total_security_cost": bd["total_security_cost"],
            "fp_triage_cost": bd["false_positive_triage_cost"],
            "fn_breach_cost": bd["false_negative_breach_cost"],
            "net_savings": bd["net_savings"],
            "false_positives": cnt["false_positives"],
            "false_negatives": cnt["false_negatives"],
            "true_positives": cnt["true_positives"],
        })
    return curve


class DualLayerEnsembleScorer:
    """Defense-in-depth ensemble blending supervised XGBoost and unsupervised Isolation Forest.

    Isolation Forest scores are normalized strictly using reference training/validation
    bounds (never test-set bounds) via clipped min-max scaling into [0, 1] before
    blending with XGBoost posterior probabilities:
        ensemble_score = xgb_weight * xgb_prob + (1 - xgb_weight) * iso_norm
    """

    def __init__(self, xgb_weight: float = 0.80) -> None:
        if not (0.0 <= xgb_weight <= 1.0):
            raise ValueError(f"xgb_weight must be in [0, 1], got {xgb_weight}.")
        self.xgb_weight = float(xgb_weight)
        self.iso_min: Optional[float] = None
        self.iso_max: Optional[float] = None
        self.operational_threshold: float = 0.5

    def fit_normalizer(self, iso_reference_scores: Union[np.ndarray, Sequence[float]]) -> DualLayerEnsembleScorer:
        """Fit min-max scaling bounds strictly on training/validation Isolation Forest scores."""
        arr = np.asarray(iso_reference_scores, dtype=float)
        if len(arr) == 0:
            raise ValueError("Reference scores cannot be empty.")
        self.iso_min = float(np.min(arr))
        self.iso_max = float(np.max(arr))
        return self

    def normalize_iso_scores(self, iso_scores: Union[np.ndarray, Sequence[float]]) -> np.ndarray:
        """Scale Isolation Forest scores into [0, 1] using fitted reference bounds."""
        if self.iso_min is None or self.iso_max is None:
            raise RuntimeError("Call fit_normalizer before normalizing scores.")
        arr = np.asarray(iso_scores, dtype=float)
        denom = self.iso_max - self.iso_min
        if denom <= 1e-12:
            return np.zeros_like(arr, dtype=float)
        scaled = (arr - self.iso_min) / denom
        return np.clip(scaled, 0.0, 1.0)

    def score(
        self,
        xgb_probs: Union[np.ndarray, Sequence[float]],
        iso_scores: Union[np.ndarray, Sequence[float]],
    ) -> np.ndarray:
        """Compute blended ensemble threat scores in [0, 1]."""
        xgb_arr = np.asarray(xgb_probs, dtype=float)
        iso_norm = self.normalize_iso_scores(iso_scores)
        if len(xgb_arr) != len(iso_norm):
            raise ValueError("Length mismatch between xgb_probs and iso_scores.")
        return self.xgb_weight * xgb_arr + (1.0 - self.xgb_weight) * iso_norm
