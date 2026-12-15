"""Four-Class TreeSHAP Explainability for CMU-CERT r4.2 Insider Threat Models.

Handles multi-class TreeSHAP attributions `(n_samples, n_features, 4)` across:
    0: Normal
    1: Scenario 1 - Data Exfiltration
    2: Scenario 2 - Intellectual Property Theft
    3: Scenario 3 - IT Sabotage

Provides:
- Exact per-class TreeSHAP additivity verification (`base_value[c] + sum_j shap[i,j,c] == margin[i,c]`).
- Global overall & class-specific feature importance rankings.
- Individual user-day explanations showing why a record was assigned its predicted
  scenario (positive margin drivers for that scenario vs. competing classes).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
import shap

from src.data.cert_r42_ingest import SCENARIO_NAMES
from src.models.cert_multiclass_model import CERTMultiClassXGBoost


def normalize_multiclass_shap_values(shap_vals: Any, num_classes: int = 4) -> np.ndarray:
    """Normalize TreeSHAP multi-class output into shape (n_samples, n_features, num_classes)."""
    if isinstance(shap_vals, list):
        if len(shap_vals) != num_classes:
            raise ValueError(f"Expected {num_classes} class arrays, got {len(shap_vals)}")
        arr = np.stack([np.asarray(v, dtype=float) for v in shap_vals], axis=-1)
    else:
        arr = np.asarray(shap_vals, dtype=float)
        if arr.ndim == 2 and num_classes == 1:
            arr = arr[:, :, np.newaxis]
    if arr.ndim != 3 or arr.shape[2] != num_classes:
        raise ValueError(f"Unexpected multi-class SHAP shape: {arr.shape}")
    return arr


class CERTMultiClassExplainer:
    """Multi-class TreeSHAP explainer for CERTMultiClassXGBoost."""

    def __init__(self, classifier: CERTMultiClassXGBoost) -> None:
        if not classifier.is_fitted or classifier.model is None:
            raise RuntimeError("CERTMultiClassXGBoost must be fitted before creating explainer.")
        self.classifier = classifier
        self.feature_names = list(classifier.feature_names)
        self.explainer = shap.TreeExplainer(classifier.model)

    @property
    def base_values(self) -> np.ndarray:
        """Expected baseline log-odds vector of shape (4,), read dynamically after shap_values()."""
        raw = np.asarray(self.explainer.expected_value, dtype=float).ravel()
        if len(raw) != 4:
            # Before first shap_values() call in shap 0.46, expected_value can be uninitialized
            return np.zeros(4, dtype=float)
        return raw

    def compute_shap_values(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Return multi-class SHAP tensor of shape (n_samples, n_features, 4)."""
        X_clean = self.classifier.transform_features(X)
        raw_shap = self.explainer.shap_values(X_clean)
        return normalize_multiclass_shap_values(raw_shap, num_classes=4)

    def verify_additivity(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        atol: float = 1e-4,
    ) -> dict[str, Any]:
        """Verify exact multi-class TreeSHAP additivity against raw XGBoost margins."""
        assert self.classifier.model is not None
        X_clean = self.classifier.transform_features(X)
        shap_3d = self.compute_shap_values(X)
        bases = self.base_values
        reconstructed = bases[np.newaxis, :] + shap_3d.sum(axis=1)  # (N, 4)
        raw_margins = np.asarray(self.classifier.model.predict(X_clean, output_margin=True), dtype=float)

        per_class_max_diff = {}
        for cls_id in range(4):
            diff_c = float(np.max(np.abs(reconstructed[:, cls_id] - raw_margins[:, cls_id])))
            per_class_max_diff[SCENARIO_NAMES[cls_id]] = diff_c

        max_overall = float(np.max(np.abs(reconstructed - raw_margins)))
        return {
            "max_abs_diff_overall": max_overall,
            "per_class_max_abs_diff": per_class_max_diff,
            "passed": bool(max_overall <= atol),
        }

    def explain_global(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        top_n: int = 15,
    ) -> dict[str, Any]:
        """Compute overall and class-specific global feature importance."""
        shap_3d = self.compute_shap_values(X)  # (N, F, 4)
        mean_abs_per_class = np.mean(np.abs(shap_3d), axis=0)  # (F, 4)
        mean_abs_overall = np.mean(mean_abs_per_class, axis=1)  # (F,)

        overall_records = []
        for idx, feat in enumerate(self.feature_names):
            overall_records.append({
                "feature": feat,
                "mean_abs_shap_overall": float(mean_abs_overall[idx]),
                "mean_abs_shap_normal": float(mean_abs_per_class[idx, 0]),
                "mean_abs_shap_scenario_1": float(mean_abs_per_class[idx, 1]),
                "mean_abs_shap_scenario_2": float(mean_abs_per_class[idx, 2]),
                "mean_abs_shap_scenario_3": float(mean_abs_per_class[idx, 3]),
            })
        overall_records.sort(key=lambda r: r["mean_abs_shap_overall"], reverse=True)

        per_class_top: dict[str, list[dict[str, Any]]] = {}
        for cls_id in range(4):
            cls_recs = [
                {
                    "feature": feat,
                    "mean_abs_shap": float(mean_abs_per_class[idx, cls_id]),
                    "mean_signed_shap": float(np.mean(shap_3d[:, idx, cls_id])),
                }
                for idx, feat in enumerate(self.feature_names)
            ]
            cls_recs.sort(key=lambda r: r["mean_abs_shap"], reverse=True)
            per_class_top[SCENARIO_NAMES[cls_id]] = cls_recs[:top_n]

        return {
            "sample_count": int(shap_3d.shape[0]),
            "base_values": {SCENARIO_NAMES[c]: float(self.base_values[c]) for c in range(4)},
            "overall_top_features": overall_records[:top_n],
            "overall_all_features": overall_records,
            "class_specific_top_features": per_class_top,
        }

    def explain_user_day(
        self,
        X_row: Union[pd.DataFrame, pd.Series, np.ndarray],
        target_class_id: Optional[int] = None,
        top_k: int = 8,
    ) -> dict[str, Any]:
        """Explain an individual user-day record for its predicted (or chosen) scenario."""
        if isinstance(X_row, pd.Series):
            row_df = X_row.to_frame().T
        elif isinstance(X_row, np.ndarray):
            arr = X_row.reshape(1, -1) if X_row.ndim == 1 else X_row
            row_df = pd.DataFrame(arr, columns=self.feature_names)
        else:
            row_df = X_row

        if len(row_df) != 1:
            raise ValueError(f"explain_user_day expects 1 row, got {len(row_df)}.")

        X_clean = self.classifier.transform_features(row_df)
        probs = self.classifier.predict_proba(row_df)[0]
        pred_cls = int(np.argmax(probs))
        explain_cls = pred_cls if target_class_id is None else int(target_class_id)

        shap_3d = self.compute_shap_values(row_df)  # (1, F, 4)
        cls_shap = shap_3d[0, :, explain_cls]
        feat_vals = X_clean[0]

        drivers: list[dict[str, Any]] = []
        for idx, feat in enumerate(self.feature_names):
            sv = float(cls_shap[idx])
            fv = float(feat_vals[idx])
            drivers.append({
                "feature": feat,
                "feature_value": fv,
                "shap_value": sv,
                "abs_shap": abs(sv),
                "direction": "increases_class_log_odds" if sv > 0 else ("decreases_class_log_odds" if sv < 0 else "neutral"),
            })
        drivers_sorted = sorted(drivers, key=lambda d: d["abs_shap"], reverse=True)

        narratives = [
            f"`{d['feature']}` = {d['feature_value']:.3g} -> {'+' if d['shap_value'] >= 0 else ''}{d['shap_value']:.3f} log-odds toward {SCENARIO_NAMES[explain_cls]}"
            for d in drivers_sorted[:top_k]
        ]

        return {
            "predicted_class_id": pred_cls,
            "predicted_scenario_name": SCENARIO_NAMES[pred_cls],
            "explained_class_id": explain_cls,
            "explained_scenario_name": SCENARIO_NAMES[explain_cls],
            "probabilities": {SCENARIO_NAMES[c]: float(probs[c]) for c in range(4)},
            "overall_threat_probability": float(1.0 - probs[0]),
            "base_value": float(self.base_values[explain_cls]),
            "top_drivers": drivers_sorted[:top_k],
            "narrative_reasons": narratives,
            "all_shap_values": [float(v) for v in cls_shap],
            "feature_values": [float(v) for v in feat_vals],
            "feature_names": self.feature_names,
        }
