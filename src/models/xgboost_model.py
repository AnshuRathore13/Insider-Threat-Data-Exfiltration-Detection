"""Supervised XGBoost Threat Classifier for Insider Threat Detection.

Trains gradient boosted decision trees to classify security events using:
1. Binary Objective: `binary:logistic` predicting `is_anomaly`.
2. Imbalance Mitigation: Automatic `scale_pos_weight` calculation based on the training prevalence ratio.
3. Model Selection: Early stopping on validation PR-AUC (`aucpr`) to prevent overfitting.
4. Operational Calibration: Threshold selection tuned exclusively on validation data.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
import xgboost as xgb


class XGBoostThreatClassifier:
    """Supervised gradient boosting threat classifier with class-imbalance safeguards."""

    def __init__(
        self,
        n_estimators: int = 150,
        max_depth: int = 4,
        learning_rate: float = 0.08,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        scale_pos_weight: Union[str, float] = "auto",
        random_state: int = 42,
        n_jobs: int = -1,
    ) -> None:
        """Initialize the XGBoost classifier.

        Args:
            n_estimators: Maximum number of boosting rounds.
            max_depth: Maximum tree depth for base learners.
            learning_rate: Step size shrinkage (eta) to prevent overfitting.
            subsample: Subsample ratio of training instances.
            colsample_bytree: Subsample ratio of columns when constructing each tree.
            scale_pos_weight: Balance of positive/negative weights. 'auto' computes
                              (num_negatives / num_positives) from training labels.
            random_state: Deterministic random seed for reproducibility.
            n_jobs: Number of parallel threads.
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.scale_pos_weight_param = scale_pos_weight
        self.scale_pos_weight: float = 1.0
        self.random_state = random_state
        self.n_jobs = n_jobs

        self.model: Optional[xgb.XGBClassifier] = None
        self.feature_names: list[str] = []
        self.operational_threshold: float = 0.5
        self.best_iteration: Optional[int] = None
        self.is_fitted: bool = False

    def fit(
        self,
        X_train: pd.DataFrame | np.ndarray,
        y_train: pd.Series | np.ndarray,
        X_val: Optional[pd.DataFrame | np.ndarray] = None,
        y_val: Optional[pd.Series | np.ndarray] = None,
        early_stopping_rounds: int = 15,
    ) -> XGBoostThreatClassifier:
        """Fit the gradient boosting classifier with early stopping on validation PR-AUC.

        Args:
            X_train: Training features.
            y_train: Binary training labels (0=benign, 1=threat).
            X_val: Optional validation features for early stopping.
            y_val: Optional validation labels for early stopping.
            early_stopping_rounds: Patience for validation PR-AUC improvements.

        Returns:
            Self (fitted estimator).
        """
        if isinstance(X_train, pd.DataFrame):
            self.feature_names = list(X_train.columns)
            X_tr = X_train.values
        else:
            X_tr = np.asarray(X_train)
            self.feature_names = [f"feature_{i}" for i in range(X_tr.shape[1])]

        y_tr = np.asarray(y_train, dtype=int)

        # Handle Class Imbalance via scale_pos_weight
        if self.scale_pos_weight_param == "auto":
            n_neg = int(np.sum(y_tr == 0))
            n_pos = int(np.sum(y_tr == 1))
            self.scale_pos_weight = float(n_neg / n_pos) if n_pos > 0 else 1.0
        else:
            self.scale_pos_weight = float(self.scale_pos_weight_param)

        self.model = xgb.XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            scale_pos_weight=self.scale_pos_weight,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            eval_metric="aucpr",  # Target PR-AUC for imbalanced threats
            early_stopping_rounds=early_stopping_rounds if (X_val is not None and y_val is not None) else None,
        )

        eval_set = None
        if X_val is not None and y_val is not None:
            X_v = X_val.values if isinstance(X_val, pd.DataFrame) else np.asarray(X_val)
            y_v = np.asarray(y_val, dtype=int)
            eval_set = [(X_v, y_v)]

        self.model.fit(
            X_tr,
            y_tr,
            eval_set=eval_set,
            verbose=False,
        )

        if hasattr(self.model, "best_iteration") and self.model.best_iteration is not None:
            self.best_iteration = int(self.model.best_iteration)

        self.is_fitted = True
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict posterior probabilities of threat class (1).

        Args:
            X: Feature matrix.

        Returns:
            1D array of float probabilities P(is_anomaly=1 | X).
        """
        if not self.is_fitted or self.model is None:
            raise RuntimeError("Model must be fitted before predict_proba.")

        X_mat = X.values if isinstance(X, pd.DataFrame) else np.asarray(X)
        proba_2d = self.model.predict_proba(X_mat)
        return proba_2d[:, 1]

    def tune_threshold_on_validation(
        self,
        X_val: pd.DataFrame | np.ndarray,
        y_val: pd.Series | np.ndarray,
        metric: str = "f1",
        threshold_candidates: Optional[list[float]] = None,
    ) -> dict[str, Any]:
        """Tune operational probability decision threshold on validation data.

        Because scale_pos_weight shifts raw probability estimates, searching
        for the optimal operational cutoff on validation data maximizes detection yield.

        Args:
            X_val: Validation features.
            y_val: Validation labels.
            metric: Optimization objective ('f1' or 'precision').
            threshold_candidates: List of float thresholds (e.g. 0.1 to 0.9).

        Returns:
            Dictionary documenting threshold evaluation results and optimal threshold.
        """
        val_probs = self.predict_proba(X_val)
        y_v = np.asarray(y_val, dtype=int)

        if threshold_candidates is None:
            threshold_candidates = list(np.linspace(0.1, 0.9, 41))

        best_score = -1.0
        best_threshold = 0.5
        tuning_log: list[dict[str, Any]] = []

        for thresh in threshold_candidates:
            preds = (val_probs >= thresh).astype(int)
            prec = float(precision_score(y_v, preds, zero_division=0))
            rec = float(recall_score(y_v, preds, zero_division=0))
            f1 = float(f1_score(y_v, preds, zero_division=0))

            tuning_log.append({
                "threshold": round(thresh, 3),
                "precision": prec,
                "recall": rec,
                "f1": f1,
            })

            target_val = f1 if metric == "f1" else prec
            if target_val > best_score:
                best_score = target_val
                best_threshold = float(thresh)

        self.operational_threshold = best_threshold

        return {
            "metric": metric,
            "best_validation_metric_value": best_score,
            "selected_threshold": best_threshold,
            "candidate_evaluations_count": len(tuning_log),
            "tuning_summary": tuning_log[::5],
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
            Binary predictions {0, 1}.
        """
        probs = self.predict_proba(X)
        t = threshold if threshold is not None else self.operational_threshold
        return (probs >= t).astype(int)

    def save(self, filepath: str | Path) -> None:
        """Save model using native XGBoost JSON format and companion metadata."""
        if not self.is_fitted or self.model is None:
            raise RuntimeError("Cannot save an unfitted model.")

        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Save model in native robust JSON format
        json_model_path = path.with_suffix(".json")
        self.model.save_model(json_model_path)

        meta_path = path.with_suffix(".meta.json")
        meta = {
            "model_type": "XGBoostThreatClassifier",
            "model_format": "xgboost_json",
            "model_file": json_model_path.name,
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "scale_pos_weight": self.scale_pos_weight,
            "operational_threshold": self.operational_threshold,
            "best_iteration": self.best_iteration,
            "feature_count": len(self.feature_names),
            "feature_names": self.feature_names,
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load(cls, filepath: str | Path) -> XGBoostThreatClassifier:
        """Load model from native XGBoost JSON format and companion metadata."""
        path = Path(filepath)
        meta_path = path.with_suffix(".meta.json")
        if not meta_path.exists():
            raise FileNotFoundError(f"Model metadata not found at: {meta_path}")

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        classifier = cls(
            n_estimators=meta["n_estimators"],
            max_depth=meta["max_depth"],
            learning_rate=meta["learning_rate"],
            scale_pos_weight=meta["scale_pos_weight"],
        )

        json_model_path = path.parent / meta["model_file"]
        if not json_model_path.exists():
            raise FileNotFoundError(f"XGBoost JSON file not found at: {json_model_path}")

        classifier.model = xgb.XGBClassifier()
        classifier.model.load_model(json_model_path)
        classifier.feature_names = meta.get("feature_names", [])
        classifier.operational_threshold = meta.get("operational_threshold", 0.5)
        classifier.best_iteration = meta.get("best_iteration")
        classifier.is_fitted = True
        return classifier
