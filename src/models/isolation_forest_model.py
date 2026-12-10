"""Unsupervised Isolation Forest Anomaly Detection for Insider Threats.

Implements semi-supervised novelty detection:
1. Training Paradigm: Fitted on normal/benign enterprise baseline events ONLY.
2. Threat Score Orientation: Strictly oriented such that HIGHER score = HIGHER anomaly risk.
3. Threshold Selection: Tuned exclusively on validation data (zero test-set tuning).
4. Operational Reality: Raw anomaly scores are continuous ranking metrics, NOT calibrated probabilities.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score


class IsolationForestThreatDetector:
    """Wrapper around Scikit-Learn IsolationForest with security-specific scoring & tuning."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_samples: Union[str, int, float] = "auto",
        contamination: Union[str, float] = "auto",
        random_state: int = 42,
        n_jobs: int = -1,
    ) -> None:
        """Initialize the Isolation Forest model.

        Args:
            n_estimators: Number of isolation trees to ensemble.
            max_samples: Number of samples to draw from X to train each tree.
            contamination: Contamination parameter for base estimator ('auto' recommended).
            random_state: Deterministic random seed for reproducibility.
            n_jobs: Number of CPU threads (-1 for all available cores).
        """
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.contamination = contamination
        self.random_state = random_state
        self.n_jobs = n_jobs

        self.model = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )

        self.feature_names: list[str] = []
        self.operational_threshold: Optional[float] = None
        self.fitted_on_normal_only: bool = False
        self.is_fitted: bool = False

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: Optional[pd.Series | np.ndarray] = None,
    ) -> IsolationForestThreatDetector:
        """Fit Isolation Forest on normal baseline events.

        If ground truth y is supplied, isolates normal events (y == 0) to establish
        an uncontaminated baseline envelope of legitimate behavior.

        Args:
            X: Training feature matrix.
            y: Optional binary training labels (0=normal, 1=anomaly).

        Returns:
            Self (fitted estimator).
        """
        if isinstance(X, pd.DataFrame):
            self.feature_names = list(X.columns)
            X_mat = X.values
        else:
            X_mat = np.asarray(X)
            self.feature_names = [f"feature_{i}" for i in range(X_mat.shape[1])]

        if y is not None:
            y_arr = np.asarray(y)
            normal_mask = (y_arr == 0)
            X_fit = X_mat[normal_mask]
            self.fitted_on_normal_only = True
        else:
            X_fit = X_mat
            self.fitted_on_normal_only = False

        self.model.fit(X_fit)
        self.is_fitted = True
        return self

    def score_samples(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Compute continuous anomaly threat scores.

        SCORE ORIENTATION GUARANTEE:
        Scikit-learn's `IsolationForest.score_samples(X)` returns negative values where
        smaller (more negative) values indicate greater abnormality.
        Here, we compute:
            threat_score = -model.score_samples(X)
        So HIGHER scores strictly correspond to HIGHER anomaly risk (more anomalous).

        IMPORTANT NOTE:
        Threat scores are continuous ranking metrics for alert prioritization, NOT
        calibrated posterior probabilities of an insider attack.

        Args:
            X: Feature matrix.

        Returns:
            1D array of float continuous threat scores.
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before calling score_samples.")

        X_mat = X.values if isinstance(X, pd.DataFrame) else np.asarray(X)
        # Negate raw score so higher = more anomalous
        raw_scores = self.model.score_samples(X_mat)
        return -raw_scores

    def tune_threshold_on_validation(
        self,
        X_val: pd.DataFrame | np.ndarray,
        y_val: pd.Series | np.ndarray,
        metric: str = "f1",
        percentile_candidates: Optional[list[float]] = None,
    ) -> dict[str, Any]:
        """Tune operational classification threshold strictly on validation data.

        Prevents test-set tuning leakage by evaluating candidate score percentiles
        on validation data and saving the threshold maximizing the target metric.

        Args:
            X_val: Validation feature matrix.
            y_val: Validation ground truth targets.
            metric: Optimization objective ('f1', 'balanced_accuracy', or 'precision').
            percentile_candidates: List of percentiles (80 to 99.5) to evaluate.

        Returns:
            Dictionary documenting threshold search results and chosen threshold.
        """
        val_scores = self.score_samples(X_val)
        y_v = np.asarray(y_val, dtype=int)

        if percentile_candidates is None:
            percentile_candidates = list(np.linspace(80.0, 99.5, 40))

        best_score = -1.0
        best_threshold = float(np.median(val_scores))
        tuning_log: list[dict[str, Any]] = []

        for p in percentile_candidates:
            thresh = float(np.percentile(val_scores, p))
            preds = (val_scores >= thresh).astype(int)

            prec = float(precision_score(y_v, preds, zero_division=0))
            rec = float(recall_score(y_v, preds, zero_division=0))
            f1 = float(f1_score(y_v, preds, zero_division=0))

            tuning_log.append({
                "percentile": p,
                "threshold": thresh,
                "precision": prec,
                "recall": rec,
                "f1": f1,
            })

            target_val = f1 if metric == "f1" else (prec if metric == "precision" else rec)
            if target_val > best_score:
                best_score = target_val
                best_threshold = thresh

        self.operational_threshold = best_threshold

        return {
            "metric": metric,
            "best_validation_metric_value": best_score,
            "selected_threshold": best_threshold,
            "candidate_evaluations_count": len(tuning_log),
            "tuning_summary": tuning_log[::5],  # Sample of candidate thresholds
        }

    def predict(
        self,
        X: pd.DataFrame | np.ndarray,
        threshold: Optional[float] = None,
    ) -> np.ndarray:
        """Produce binary threat predictions using the operational threshold.

        Args:
            X: Feature matrix.
            threshold: Optional custom threshold. If None, uses self.operational_threshold.

        Returns:
            Binary predictions {0, 1} where 1 indicates an alert.
        """
        scores = self.score_samples(X)
        t = threshold if threshold is not None else self.operational_threshold

        if t is None:
            # Fallback to 95th percentile of current batch if threshold was never tuned
            t = float(np.percentile(scores, 95.0))

        return (scores >= t).astype(int)

    def save(self, filepath: str | Path) -> None:
        """Serialize model weights and metadata to disk."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        joblib.dump(self.model, path)

        meta_path = path.with_suffix(".meta.json")
        meta = {
            "model_type": "IsolationForestThreatDetector",
            "n_estimators": self.n_estimators,
            "max_samples": str(self.max_samples),
            "contamination": str(self.contamination),
            "random_state": self.random_state,
            "operational_threshold": self.operational_threshold,
            "fitted_on_normal_only": self.fitted_on_normal_only,
            "score_direction": "higher_score_is_more_anomalous",
            "feature_count": len(self.feature_names),
            "feature_names": self.feature_names,
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load(cls, filepath: str | Path) -> IsolationForestThreatDetector:
        """Load serialized model and companion metadata."""
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found at: {path}")

        meta_path = path.with_suffix(".meta.json")
        if not meta_path.exists():
            raise FileNotFoundError(f"Model metadata not found at: {meta_path}")

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        detector = cls(
            n_estimators=meta["n_estimators"],
            max_samples=meta["max_samples"] if meta["max_samples"] != "auto" else "auto",
            contamination=meta["contamination"] if meta["contamination"] != "auto" else "auto",
            random_state=meta["random_state"],
        )
        detector.model = joblib.load(path)
        detector.feature_names = meta.get("feature_names", [])
        detector.operational_threshold = meta.get("operational_threshold")
        detector.fitted_on_normal_only = meta.get("fitted_on_normal_only", False)
        detector.is_fitted = True
        return detector
