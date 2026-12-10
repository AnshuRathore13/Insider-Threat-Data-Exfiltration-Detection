"""SHAP (SHapley Additive exPlanations) Explainability for Insider Threat Detection.

Provides exact TreeSHAP global feature attribution and per-alert SOC triage
explanations for both:
1. Supervised XGBoost Threat Classifier (log-odds margin attributions).
2. Unsupervised Isolation Forest Detector (path-length deficit attributions,
   oriented so positive SHAP values strictly indicate higher anomaly risk).

All explanations strictly exclude ground-truth labels and raw identifiers from
feature inputs, producing human-readable risk narratives ready for Phase 5 SOC UI.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble._iforest import _average_path_length

from src.models.isolation_forest_model import IsolationForestThreatDetector
from src.models.xgboost_model import XGBoostThreatClassifier


# Human-readable SOC descriptions for engineered features
FEATURE_DESCRIPTIONS: dict[str, str] = {
    "hour_of_day": "Hour of day (0-23)",
    "day_of_week": "Day of week (0=Mon, 6=Sun)",
    "is_weekend": "Weekend activity flag",
    "is_after_hours": "After-hours activity flag (outside 08:00-18:00)",
    "log_bytes_transferred": "Log-scaled transfer volume ln(1 + bytes)",
    "is_sensitive_file": "Target asset classified sensitive/confidential",
    "action_delete": "Action type: file deletion",
    "action_download": "Action type: file download",
    "action_modify": "Action type: file modification",
    "action_preview": "Action type: file preview",
    "action_read": "Action type: file read",
    "action_upload": "Action type: file upload",
    "action_write": "Action type: file write",
    "dest_cloud_drive": "Destination: corporate cloud drive",
    "dest_external_email": "Destination: external email attachment",
    "dest_internal_server": "Destination: internal server",
    "dest_local_storage": "Destination: local workstation storage",
    "dest_personal_cloud": "Destination: unauthorized personal cloud",
    "dest_usb_drive": "Destination: removable USB drive",
    "dept_engineering": "Department: Engineering",
    "dept_finance": "Department: Finance",
    "dept_hr": "Department: Human Resources",
    "dept_it_admin": "Department: IT Admin",
    "dept_legal": "Department: Legal",
    "dept_marketing": "Department: Marketing",
    "dept_sales": "Department: Sales",
    "user_prior_event_count": "User prior historical event count",
    "user_prior_distinct_files": "User prior distinct files accessed (7-day rolling)",
    "user_prior_sensitive_count": "User prior sensitive file accesses",
    "user_prior_total_bytes": "User prior cumulative bytes transferred",
    "user_prior_mean_bytes": "User historical average transfer size",
    "user_bytes_deviation": "Transfer volume Z-score vs. user baseline",
    "user_unusual_hour_ratio": "User historical off-hours access ratio",
    "graph_user_degree": "Graph: distinct files historically accessed by user",
    "graph_file_degree": "Graph: distinct users historically accessing this file",
    "graph_destination_degree": "Graph: distinct users using this destination channel",
    "graph_user_sensitive_files": "Graph: distinct sensitive files accessed by user",
    "graph_user_sensitive_ratio": "Graph: ratio of sensitive assets in user history",
    "graph_user_access_diversity": "Graph: cross-department file access diversity",
    "graph_user_degree_centrality": "Graph: normalized user degree centrality",
}


def describe_feature(feature_name: str) -> str:
    """Return a readable description for an engineered feature name."""
    return FEATURE_DESCRIPTIONS.get(feature_name, feature_name.replace("_", " ").capitalize())


def _extract_scalar_expected_value(expected_val: Any) -> float:
    """Safely convert SHAP expected_value (scalar or 1-element array) to float."""
    arr = np.asarray(expected_val, dtype=float).ravel()
    if len(arr) == 0:
        return 0.0
    if len(arr) == 2:
        # Binary classifier returning [neg_class, pos_class]
        return float(arr[1])
    return float(arr[0])


def _normalize_shap_array(shap_vals: Any) -> np.ndarray:
    """Normalize SHAP output across versions into a 2D array (n_samples, n_features)."""
    if isinstance(shap_vals, list):
        # Some tree explainers return [neg_shap, pos_shap]
        arr = np.asarray(shap_vals[-1], dtype=float)
    else:
        arr = np.asarray(shap_vals, dtype=float)

    if arr.ndim == 3 and arr.shape[-1] == 2:
        arr = arr[:, :, 1]
    elif arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


class ThreatExplainer:
    """Unified TreeSHAP explainer for XGBoost and Isolation Forest threat models."""

    def __init__(
        self,
        model_wrapper: Union[XGBoostThreatClassifier, IsolationForestThreatDetector],
        feature_names: Optional[Sequence[str]] = None,
    ) -> None:
        """Initialize TreeSHAP explainer for a fitted threat detection wrapper.

        Args:
            model_wrapper: Fitted XGBoostThreatClassifier or IsolationForestThreatDetector.
            feature_names: Optional explicit list of feature names matching columns.

        Raises:
            RuntimeError: If model_wrapper is not fitted.
            TypeError: If model_wrapper is an unsupported type.
        """
        if not getattr(model_wrapper, "is_fitted", False):
            raise RuntimeError("Model wrapper must be fitted before creating ThreatExplainer.")

        self.model_wrapper = model_wrapper
        self.feature_names = list(
            feature_names if feature_names is not None else model_wrapper.feature_names
        )

        if isinstance(model_wrapper, XGBoostThreatClassifier):
            if model_wrapper.model is None:
                raise RuntimeError("XGBoost model instance is missing.")
            self.model_kind = "xgboost"
            self.explainer = shap.TreeExplainer(model_wrapper.model)
            self._iso_norm_c: Optional[float] = None
            self.raw_expected_depth: Optional[float] = None
        elif isinstance(model_wrapper, IsolationForestThreatDetector):
            self.model_kind = "isolation_forest"
            self.explainer = shap.TreeExplainer(model_wrapper.model)
            # Raw TreeExplainer on IsolationForest explains average path length E(h(x)).
            # Shorter path length => higher anomaly risk: s(x) = 2^(-E(h(x)) / c(n)).
            # Dividing by -c(n) flips orientation so positive SHAP = higher anomaly risk.
            max_samples_val = float(model_wrapper.model.max_samples_)
            self._iso_norm_c = float(_average_path_length(np.array([max_samples_val]))[0])
            self.raw_expected_depth = _extract_scalar_expected_value(self.explainer.expected_value)
        else:
            raise TypeError(
                f"Unsupported model type: {type(model_wrapper).__name__}. "
                "Expected XGBoostThreatClassifier or IsolationForestThreatDetector."
            )

    @property
    def base_value(self) -> float:
        """Expected baseline output in the explainer's target space.

        Queried dynamically because SHAP TreeExplainer for XGBoost populates
        `explainer.expected_value` lazily on the first `shap_values()` call.
        """
        raw_exp = _extract_scalar_expected_value(self.explainer.expected_value)
        if self.model_kind == "isolation_forest":
            assert self._iso_norm_c is not None and self._iso_norm_c > 0
            return -raw_exp / self._iso_norm_c
        return raw_exp

    def _prepare_matrix(self, X: Union[pd.DataFrame, np.ndarray]) -> Tuple[np.ndarray, list[str]]:
        if isinstance(X, pd.DataFrame):
            cols = list(X.columns) if not self.feature_names else self.feature_names
            mat = X[cols].values if all(c in X.columns for c in cols) else X.values
            return np.asarray(mat, dtype=float), cols
        mat = np.asarray(X, dtype=float)
        if mat.ndim == 1:
            mat = mat.reshape(1, -1)
        cols = (
            self.feature_names
            if len(self.feature_names) == mat.shape[1]
            else [f"feature_{i}" for i in range(mat.shape[1])]
        )
        return mat, cols

    def compute_shap_values(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Compute risk-oriented TreeSHAP matrix (n_samples, n_features).

        For XGBoost: values are exact log-odds contributions (positive = increases threat log-odds).
        For Isolation Forest: values are negated normalized path-length contributions
            (-shap_depth / c(n)), so positive = shortens tree path = increases anomaly risk.
        """
        mat, _ = self._prepare_matrix(X)
        raw_shap = _normalize_shap_array(self.explainer.shap_values(mat))

        if self.model_kind == "isolation_forest":
            assert self._iso_norm_c is not None and self._iso_norm_c > 0
            return -raw_shap / self._iso_norm_c
        return raw_shap

    def verify_additivity(self, X: Union[pd.DataFrame, np.ndarray], atol: float = 1e-4) -> dict[str, Any]:
        """Verify mathematical additivity: base_value + sum(shap_values) == model output."""
        mat, _ = self._prepare_matrix(X)
        shap_vals = self.compute_shap_values(mat)
        reconstructed = self.base_value + shap_vals.sum(axis=1)

        if self.model_kind == "xgboost":
            assert isinstance(self.model_wrapper, XGBoostThreatClassifier)
            assert self.model_wrapper.model is not None
            raw_margin = self.model_wrapper.model.predict(mat, output_margin=True)
            max_abs_diff = float(np.max(np.abs(reconstructed - raw_margin)))
            target_space = "log_odds_margin"
        else:
            assert isinstance(self.model_wrapper, IsolationForestThreatDetector)
            # Reconstructed = -E(h(x))/c(n); therefore 2^(reconstructed) == threat_score
            reconstructed_scores = np.power(2.0, reconstructed)
            actual_scores = self.model_wrapper.score_samples(mat)
            max_abs_diff = float(np.max(np.abs(reconstructed_scores - actual_scores)))
            target_space = "normalized_path_exponent_to_threat_score"

        return {
            "model_kind": self.model_kind,
            "target_space": target_space,
            "max_abs_diff": max_abs_diff,
            "passed": bool(max_abs_diff <= atol),
        }

    def explain_global(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Optional[Union[pd.Series, np.ndarray, Sequence[int]]] = None,
        top_n: int = 15,
    ) -> dict[str, Any]:
        """Compute global feature importance summary ranked by mean |SHAP|."""
        mat, cols = self._prepare_matrix(X)
        shap_vals = self.compute_shap_values(mat)

        mean_abs = np.mean(np.abs(shap_vals), axis=0)
        mean_signed = np.mean(shap_vals, axis=0)

        y_arr = np.asarray(y, dtype=int) if y is not None else None
        threat_mask = (y_arr == 1) if y_arr is not None and np.any(y_arr == 1) else None
        normal_mask = (y_arr == 0) if y_arr is not None and np.any(y_arr == 0) else None

        records: list[dict[str, Any]] = []
        for idx, feat in enumerate(cols):
            entry: dict[str, Any] = {
                "feature": feat,
                "description": describe_feature(feat),
                "mean_abs_shap": float(mean_abs[idx]),
                "mean_shap": float(mean_signed[idx]),
            }
            if threat_mask is not None:
                entry["mean_shap_on_threats"] = float(np.mean(shap_vals[threat_mask, idx]))
                entry["mean_abs_shap_on_threats"] = float(np.mean(np.abs(shap_vals[threat_mask, idx])))
            if normal_mask is not None:
                entry["mean_shap_on_normal"] = float(np.mean(shap_vals[normal_mask, idx]))
            records.append(entry)

        records.sort(key=lambda r: r["mean_abs_shap"], reverse=True)
        total_importance = sum(r["mean_abs_shap"] for r in records)
        for r in records:
            r["importance_share_pct"] = (
                float((r["mean_abs_shap"] / total_importance) * 100.0)
                if total_importance > 0
                else 0.0
            )

        return {
            "model_kind": self.model_kind,
            "sample_count": int(mat.shape[0]),
            "base_value": float(self.base_value),
            "top_features": records[:top_n],
            "all_features": records,
        }

    def explain_instance(
        self,
        X_row: Union[pd.DataFrame, pd.Series, np.ndarray],
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Generate a local TreeSHAP explanation and SOC narrative for a single event."""
        if isinstance(X_row, pd.Series):
            row_df = X_row.to_frame().T
            mat, cols = self._prepare_matrix(row_df)
        else:
            mat, cols = self._prepare_matrix(X_row)

        if mat.shape[0] != 1:
            raise ValueError(f"explain_instance expects exactly 1 row, got {mat.shape[0]}.")

        shap_vec = self.compute_shap_values(mat)[0]
        feat_vals = mat[0]

        if self.model_kind == "xgboost":
            assert isinstance(self.model_wrapper, XGBoostThreatClassifier)
            score = float(self.model_wrapper.predict_proba(mat)[0])
            pred = int(self.model_wrapper.predict(mat)[0])
            score_label = "threat_probability"
        else:
            assert isinstance(self.model_wrapper, IsolationForestThreatDetector)
            score = float(self.model_wrapper.score_samples(mat)[0])
            pred = int(self.model_wrapper.predict(mat)[0])
            score_label = "anomaly_score"

        drivers: list[dict[str, Any]] = []
        for idx, feat in enumerate(cols):
            sv = float(shap_vec[idx])
            fv = float(feat_vals[idx])
            direction = "increases_risk" if sv > 0 else ("reduces_risk" if sv < 0 else "neutral")
            drivers.append({
                "feature": feat,
                "description": describe_feature(feat),
                "feature_value": fv,
                "shap_value": sv,
                "abs_shap": abs(sv),
                "direction": direction,
            })

        drivers_by_abs = sorted(drivers, key=lambda d: d["abs_shap"], reverse=True)
        risk_increasers = [d for d in sorted(drivers, key=lambda d: d["shap_value"], reverse=True) if d["shap_value"] > 0]
        risk_reducers = [d for d in sorted(drivers, key=lambda d: d["shap_value"]) if d["shap_value"] < 0]

        narratives: list[str] = []
        for d in drivers_by_abs[:top_k]:
            sign = "+" if d["shap_value"] >= 0 else ""
            impact_phrase = "elevated risk" if d["shap_value"] > 0 else "lowered risk"
            narratives.append(
                f"{d['description']} ({d['feature']}={d['feature_value']:.3g}) -> {impact_phrase} ({sign}{d['shap_value']:.3f})"
            )

        return {
            "model_kind": self.model_kind,
            "score_label": score_label,
            "score": score,
            "predicted_alert": pred,
            "base_value": float(self.base_value),
            "shap_sum": float(np.sum(shap_vec)),
            "top_drivers": drivers_by_abs[:top_k],
            "top_risk_increasers": risk_increasers[:top_k],
            "top_risk_reducers": risk_reducers[:top_k],
            "narrative_reasons": narratives,
            "all_shap_values": [float(v) for v in shap_vec],
            "feature_values": [float(v) for v in feat_vals],
            "feature_names": cols,
        }

    def explain_top_ranked_alerts(
        self,
        X: pd.DataFrame,
        y_true: Optional[Union[pd.Series, np.ndarray]] = None,
        meta_df: Optional[pd.DataFrame] = None,
        top_k_alerts: int = 15,
        top_n_drivers: int = 5,
    ) -> list[dict[str, Any]]:
        """Explain the top-K highest-risk events ranked by the model."""
        if len(X) == 0:
            return []

        if self.model_kind == "xgboost":
            assert isinstance(self.model_wrapper, XGBoostThreatClassifier)
            scores = self.model_wrapper.predict_proba(X)
        else:
            assert isinstance(self.model_wrapper, IsolationForestThreatDetector)
            scores = self.model_wrapper.score_samples(X)

        k_actual = min(top_k_alerts, len(X))
        ranked_indices = np.argsort(-scores, kind="mergesort")[:k_actual]

        y_arr = np.asarray(y_true, dtype=int) if y_true is not None else None
        alerts: list[dict[str, Any]] = []

        for rank, row_idx in enumerate(ranked_indices, start=1):
            explanation = self.explain_instance(X.iloc[[int(row_idx)]], top_k=top_n_drivers)
            alert_card: dict[str, Any] = {
                "rank": rank,
                "row_index": int(row_idx),
                "score": explanation["score"],
                "predicted_alert": explanation["predicted_alert"],
                "top_drivers": explanation["top_drivers"],
                "narrative_reasons": explanation["narrative_reasons"],
            }
            if y_arr is not None:
                alert_card["actual_is_anomaly"] = int(y_arr[int(row_idx)])
            if meta_df is not None and int(row_idx) < len(meta_df):
                meta_row = meta_df.iloc[int(row_idx)]
                for key in ("event_id", "user_id", "file_id", "timestamp", "anomaly_scenario"):
                    if key in meta_row.index:
                        val = meta_row[key]
                        alert_card[key] = None if pd.isna(val) else str(val)
            alerts.append(alert_card)

        return alerts
