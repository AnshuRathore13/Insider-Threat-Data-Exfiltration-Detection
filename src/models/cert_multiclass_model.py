"""Four-Class XGBoost Threat Classifier and Validated Ensemble for CMU-CERT r4.2.

Implements genuine multi-class classification (`objective="multi:softprob"`, `num_class=4`)
across:
    0: Normal
    1: Scenario 1 - Data Exfiltration
    2: Scenario 2 - Intellectual Property Theft
    3: Scenario 3 - IT Sabotage

Also provides a strictly separated `CERTDualLayerEnsemble` that keeps:
    - XGBoost class probabilities (4-vector summing to 1.0)
    - XGBoost overall threat probability (`1.0 - P(Normal)`)
    - Independent Isolation Forest anomaly score (fitted on normal training data only)
    - Final validated alert-priority score (`w * P_xgb(threat) + (1 - w) * iso_norm`)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.utils.class_weight import compute_sample_weight
import xgboost as xgb

from src.data.cert_r42_ingest import SCENARIO_NAMES


class CERTMultiClassXGBoost:
    """Four-class gradient boosted classifier with training-only imputation and class weighting."""

    def __init__(
        self,
        n_estimators: int = 250,
        max_depth: int = 5,
        learning_rate: float = 0.06,
        subsample: float = 0.85,
        colsample_bytree: float = 0.85,
        class_weight_mode: str = "balanced",
        weight_power: float = 1.0,
        random_state: int = 42,
        n_jobs: int = -1,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.class_weight_mode = class_weight_mode
        self.weight_power = float(weight_power)
        self.random_state = random_state
        self.n_jobs = n_jobs

        self.imputer = SimpleImputer(strategy="median")
        self.model: Optional[xgb.XGBClassifier] = None
        self.feature_names: list[str] = []
        self.class_weights_summary: dict[str, float] = {}
        self.best_iteration: Optional[int] = None
        self.is_fitted: bool = False

    def _compute_training_weights(self, y_tr: np.ndarray) -> np.ndarray:
        """Compute balanced sample weights from training labels only."""
        if self.class_weight_mode == "none":
            weights = np.ones(len(y_tr), dtype=float)
        else:
            raw_balanced = compute_sample_weight(class_weight="balanced", y=y_tr)
            if self.weight_power != 1.0:
                weights = np.power(raw_balanced, self.weight_power)
            else:
                weights = raw_balanced

        self.class_weights_summary = {
            str(int(cls)): float(np.mean(weights[y_tr == cls]))
            for cls in sorted(np.unique(y_tr))
        }
        return weights

    def fit(
        self,
        X_train: Union[pd.DataFrame, np.ndarray],
        y_train: Union[pd.Series, np.ndarray],
        X_val: Optional[Union[pd.DataFrame, np.ndarray]] = None,
        y_val: Optional[Union[pd.Series, np.ndarray]] = None,
        early_stopping_rounds: int = 25,
    ) -> CERTMultiClassXGBoost:
        """Fit 4-class XGBoost strictly using training statistics and validation early stopping."""
        if isinstance(X_train, pd.DataFrame):
            self.feature_names = list(X_train.columns)
            X_tr_raw = X_train.values.astype(float)
        else:
            X_tr_raw = np.asarray(X_train, dtype=float)
            self.feature_names = [f"feature_{i}" for i in range(X_tr_raw.shape[1])]

        y_tr = np.asarray(y_train, dtype=int)
        if not set(np.unique(y_tr)).issubset({0, 1, 2, 3}):
            raise ValueError(f"Expected classes subset of {{0,1,2,3}}, got {np.unique(y_tr)}")

        # Fit preprocessing strictly on training split
        X_tr = self.imputer.fit_transform(X_tr_raw)
        sample_weights = self._compute_training_weights(y_tr)

        use_val = X_val is not None and y_val is not None
        self.model = xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=4,
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            eval_metric=["mlogloss", "merror"],
            early_stopping_rounds=early_stopping_rounds if use_val else None,
        )

        eval_set = None
        if use_val:
            X_v_raw = X_val.values.astype(float) if isinstance(X_val, pd.DataFrame) else np.asarray(X_val, dtype=float)
            X_v = self.imputer.transform(X_v_raw)
            y_v = np.asarray(y_val, dtype=int)
            eval_set = [(X_v, y_v)]

        self.model.fit(
            X_tr,
            y_tr,
            sample_weight=sample_weights,
            eval_set=eval_set,
            verbose=False,
        )

        if hasattr(self.model, "best_iteration") and self.model.best_iteration is not None:
            self.best_iteration = int(self.model.best_iteration)

        self.is_fitted = True
        return self

    def transform_features(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Apply training-fitted imputer cleanly to any feature matrix."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before transforming features.")
        if isinstance(X, pd.DataFrame) and self.feature_names:
            X_mat = X[self.feature_names].values.astype(float)
        elif isinstance(X, pd.DataFrame):
            X_mat = X.values.astype(float)
        else:
            X_mat = np.asarray(X, dtype=float)
        return self.imputer.transform(X_mat)

    def predict_proba(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Predict 4-class probability matrix of shape (n_samples, 4)."""
        if not self.is_fitted or self.model is None:
            raise RuntimeError("Model must be fitted before predict_proba.")
        X_clean = self.transform_features(X)
        probs = np.asarray(self.model.predict_proba(X_clean), dtype=float)
        if probs.ndim != 2 or probs.shape[1] != 4:
            raise RuntimeError(f"Expected (N, 4) probability matrix, got shape {probs.shape}.")
        row_sums = probs.sum(axis=1)
        if not np.allclose(row_sums, 1.0, atol=1e-4):
            raise RuntimeError(f"Probability vectors do not sum to 1.0 (max dev={np.max(np.abs(row_sums - 1.0))}).")
        return probs

    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Predict class IDs {0, 1, 2, 3} via argmax over 4-class probabilities."""
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1).astype(int)

    def predict_structured(self, X: Union[pd.DataFrame, np.ndarray]) -> pd.DataFrame:
        """Return full 7-field prediction DataFrame required by downstream triage & reporting."""
        probs = self.predict_proba(X)
        pred_ids = np.argmax(probs, axis=1).astype(int)
        return pd.DataFrame({
            "predicted_class_id": pred_ids,
            "predicted_scenario_name": [SCENARIO_NAMES[int(c)] for c in pred_ids],
            "prob_normal": probs[:, 0],
            "prob_scenario_1": probs[:, 1],
            "prob_scenario_2": probs[:, 2],
            "prob_scenario_3": probs[:, 3],
            "overall_threat_probability": 1.0 - probs[:, 0],
        })

    def save(self, filepath: str | Path) -> None:
        """Save XGBoost model (JSON), imputer (joblib), and metadata (meta.json)."""
        if not self.is_fitted or self.model is None:
            raise RuntimeError("Cannot save an unfitted model.")
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        json_path = path.with_suffix(".json")
        self.model.save_model(json_path)

        imputer_path = path.with_suffix(".imputer.joblib")
        joblib.dump(self.imputer, imputer_path)

        meta_path = path.with_suffix(".meta.json")
        meta = {
            "model_type": "CERTMultiClassXGBoost",
            "objective": "multi:softprob",
            "num_class": 4,
            "model_file": json_path.name,
            "imputer_file": imputer_path.name,
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "class_weight_mode": self.class_weight_mode,
            "weight_power": self.weight_power,
            "class_weights_summary": self.class_weights_summary,
            "best_iteration": self.best_iteration,
            "random_state": self.random_state,
            "feature_count": len(self.feature_names),
            "feature_names": self.feature_names,
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load(cls, filepath: str | Path) -> CERTMultiClassXGBoost:
        """Load saved 4-class XGBoost classifier, imputer, and metadata."""
        path = Path(filepath)
        meta_path = path.with_suffix(".meta.json")
        if not meta_path.exists():
            raise FileNotFoundError(f"Metadata file not found: {meta_path}")
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        obj = cls(
            n_estimators=meta["n_estimators"],
            max_depth=meta["max_depth"],
            learning_rate=meta["learning_rate"],
            subsample=meta.get("subsample", 0.85),
            colsample_bytree=meta.get("colsample_bytree", 0.85),
            class_weight_mode=meta.get("class_weight_mode", "balanced"),
            weight_power=meta.get("weight_power", 1.0),
            random_state=meta.get("random_state", 42),
        )
        obj.model = xgb.XGBClassifier()
        obj.model.load_model(path.with_suffix(".json"))
        obj.imputer = joblib.load(path.parent / meta["imputer_file"])
        obj.feature_names = meta["feature_names"]
        obj.class_weights_summary = meta.get("class_weights_summary", {})
        obj.best_iteration = meta.get("best_iteration")
        obj.is_fitted = True
        return obj


class CERTDualLayerEnsemble:
    """Validated alert-priority ensemble combining P_xgb(threat) and calibrated IsoForest.

    Mathematical Definition:
        1. `iso_norm = clip((iso_score - iso_low) / (iso_high - iso_low), 0.0, 1.0)`
           where `iso_low` (1st percentile) and `iso_high` (99th percentile) are fitted
           strictly on training Isolation Forest scores.
        2. `final_alert_priority_score = xgb_weight * xgb_overall_threat_prob + (1 - xgb_weight) * iso_norm`
    """

    def __init__(self, xgb_weight: float = 0.85) -> None:
        if not (0.0 <= xgb_weight <= 1.0):
            raise ValueError(f"xgb_weight must be in [0, 1], got {xgb_weight}")
        self.xgb_weight = float(xgb_weight)
        self.iso_low: Optional[float] = None
        self.iso_high: Optional[float] = None

    def fit_normalizer(self, iso_train_scores: np.ndarray) -> CERTDualLayerEnsemble:
        """Fit robust 1st–99th percentile scaling bounds strictly on training scores."""
        arr = np.asarray(iso_train_scores, dtype=float)
        if len(arr) == 0:
            raise ValueError("Cannot fit normalizer on empty array.")
        self.iso_low = float(np.percentile(arr, 1.0))
        self.iso_high = float(np.percentile(arr, 99.0))
        return self

    def normalize_iso(self, iso_scores: np.ndarray) -> np.ndarray:
        """Normalize Isolation Forest scores into [0, 1] using training bounds."""
        if self.iso_low is None or self.iso_high is None:
            raise RuntimeError("Call fit_normalizer before normalizing scores.")
        arr = np.asarray(iso_scores, dtype=float)
        denom = self.iso_high - self.iso_low
        if denom <= 1e-12:
            return np.zeros_like(arr, dtype=float)
        return np.clip((arr - self.iso_low) / denom, 0.0, 1.0)

    def score(
        self,
        xgb_overall_threat_prob: np.ndarray,
        iso_scores: np.ndarray,
    ) -> np.ndarray:
        """Compute distinct final alert-priority score in [0, 1]."""
        xgb_arr = np.asarray(xgb_overall_threat_prob, dtype=float)
        iso_norm = self.normalize_iso(iso_scores)
        if len(xgb_arr) != len(iso_norm):
            raise ValueError("Length mismatch between xgb_overall_threat_prob and iso_scores.")
        return self.xgb_weight * xgb_arr + (1.0 - self.xgb_weight) * iso_norm
