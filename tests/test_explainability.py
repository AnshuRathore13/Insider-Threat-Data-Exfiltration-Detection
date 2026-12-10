"""Unit tests for TreeSHAP model explainability and visualization utilities."""

from __future__ import annotations

import pathlib
import tempfile

import numpy as np
import pandas as pd
import pytest

from src.models.explainability import ThreatExplainer, describe_feature
from src.models.isolation_forest_model import IsolationForestThreatDetector
from src.models.xgboost_model import XGBoostThreatClassifier
from src.visualization.shap_plots import (
    plot_local_shap_waterfall,
    plot_precision_at_k_curve,
    plot_security_cost_curve,
    plot_shap_global_importance,
)


@pytest.fixture
def fitted_models_and_data() -> tuple[XGBoostThreatClassifier, IsolationForestThreatDetector, pd.DataFrame, pd.Series]:
    """Create a small deterministic dataset and fitted XGBoost + Isolation Forest models."""
    rng = np.random.RandomState(42)
    n = 120
    is_anomaly = np.zeros(n, dtype=int)
    is_anomaly[-20:] = 1

    X = pd.DataFrame({
        "log_bytes_transferred": np.where(is_anomaly == 1, rng.normal(14.0, 0.5, n), rng.normal(8.0, 0.8, n)),
        "is_after_hours": np.where(is_anomaly == 1, 1, rng.binomial(1, 0.1, n)),
        "dest_usb_drive": np.where(is_anomaly == 1, 1, 0),
        "graph_user_degree": np.where(is_anomaly == 1, rng.poisson(20, n), rng.poisson(4, n)),
    })
    y = pd.Series(is_anomaly)

    xgb_clf = XGBoostThreatClassifier(n_estimators=25, max_depth=3, random_state=42)
    xgb_clf.fit(X, y)

    iso_det = IsolationForestThreatDetector(n_estimators=30, random_state=42)
    iso_det.fit(X, y=y)

    return xgb_clf, iso_det, X, y


def test_xgboost_treeshap_additivity_and_drivers(
    fitted_models_and_data: tuple[XGBoostThreatClassifier, IsolationForestThreatDetector, pd.DataFrame, pd.Series],
) -> None:
    """Verify exact TreeSHAP additivity and driver structure for XGBoost."""
    xgb_clf, _, X, y = fitted_models_and_data
    explainer = ThreatExplainer(xgb_clf)

    add_check = explainer.verify_additivity(X.iloc[:30], atol=1e-4)
    assert add_check["passed"] is True
    assert add_check["max_abs_diff"] < 1e-4

    global_exp = explainer.explain_global(X, y=y, top_n=4)
    assert len(global_exp["top_features"]) == 4
    importances = [f["mean_abs_shap"] for f in global_exp["top_features"]]
    assert all(importances[i] >= importances[i + 1] for i in range(len(importances) - 1))

    # Threat sample (last row) should yield structured local narrative
    local_exp = explainer.explain_instance(X.iloc[[-1]], top_k=3)
    assert len(local_exp["top_drivers"]) == 3
    assert len(local_exp["narrative_reasons"]) == 3
    assert "is_anomaly" not in local_exp["feature_names"]


def test_isolation_forest_treeshap_additivity_and_risk_orientation(
    fitted_models_and_data: tuple[XGBoostThreatClassifier, IsolationForestThreatDetector, pd.DataFrame, pd.Series],
) -> None:
    """Verify Isolation Forest TreeSHAP matches 2^(-path/c(n)) and has positive SHAP for outliers."""
    _, iso_det, X, y = fitted_models_and_data
    explainer = ThreatExplainer(iso_det)

    add_check = explainer.verify_additivity(X.iloc[:30], atol=1e-5)
    assert add_check["passed"] is True
    assert add_check["max_abs_diff"] < 1e-5

    # Compare mean SHAP sum on extreme anomalies vs normal events:
    # Anomalies should have higher reconstructed exponent (more positive SHAP sum -> higher risk)
    shap_vals = explainer.compute_shap_values(X)
    normal_mean_sum = float(np.mean(shap_vals[y.values == 0].sum(axis=1)))
    anom_mean_sum = float(np.mean(shap_vals[y.values == 1].sum(axis=1)))
    assert anom_mean_sum > normal_mean_sum


def test_explain_top_ranked_alerts_metadata_and_ordering(
    fitted_models_and_data: tuple[XGBoostThreatClassifier, IsolationForestThreatDetector, pd.DataFrame, pd.Series],
) -> None:
    """Verify ranked alert cards are sorted descending by score and preserve metadata."""
    xgb_clf, _, X, y = fitted_models_and_data
    explainer = ThreatExplainer(xgb_clf)

    meta_df = pd.DataFrame({
        "event_id": [f"EVT-{i:04d}" for i in range(len(X))],
        "user_id": [f"USR-{i % 5}" for i in range(len(X))],
        "timestamp": ["2026-01-01 00:00:00"] * len(X),
    })

    alerts = explainer.explain_top_ranked_alerts(X, y_true=y, meta_df=meta_df, top_k_alerts=5, top_n_drivers=3)
    assert len(alerts) == 5
    scores = [a["score"] for a in alerts]
    assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))
    assert alerts[0]["event_id"].startswith("EVT-")


def test_describe_feature_and_plot_exports(
    fitted_models_and_data: tuple[XGBoostThreatClassifier, IsolationForestThreatDetector, pd.DataFrame, pd.Series],
) -> None:
    """Verify feature descriptions and headless Matplotlib PNG plot exports."""
    assert "USB" in describe_feature("dest_usb_drive")
    assert describe_feature("custom_unknown_feat") == "Custom unknown feat"

    xgb_clf, _, X, y = fitted_models_and_data
    explainer = ThreatExplainer(xgb_clf)
    global_exp = explainer.explain_global(X, y=y, top_n=4)
    local_exp = explainer.explain_instance(X.iloc[[-1]], top_k=4)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = pathlib.Path(tmp_dir)
        g_path = tmp / "global.png"
        l_path = tmp / "local.png"
        pk_path = tmp / "pk.png"
        cost_path = tmp / "cost.png"

        plot_shap_global_importance(global_exp, g_path)
        plot_local_shap_waterfall(local_exp, output_path=l_path)
        plot_precision_at_k_curve(
            {
                "XGBoost": [
                    {"budget_pct": 1.0, "precision_at_k": 0.9, "recall_at_k": 0.3},
                    {"budget_pct": 5.0, "precision_at_k": 0.6, "recall_at_k": 0.8},
                ]
            },
            baseline_prevalence=0.05,
            output_path=pk_path,
        )
        plot_security_cost_curve(
            cost_curve=[
                {"threshold": 0.2, "total_security_cost": 5000.0, "fp_triage_cost": 2000.0, "fn_breach_cost": 3000.0},
                {"threshold": 0.8, "total_security_cost": 8000.0, "fp_triage_cost": 200.0, "fn_breach_cost": 7800.0},
            ],
            f1_threshold=0.8,
            cost_opt_threshold=0.2,
            baseline_no_detection_cost=20000.0,
            output_path=cost_path,
        )

        for p in (g_path, l_path, pk_path, cost_path):
            assert p.exists() and p.stat().st_size > 0
