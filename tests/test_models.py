"""Unit tests for Isolation Forest, XGBoost, and chronological splitting."""

from __future__ import annotations

import pathlib
import tempfile
import numpy as np
import pandas as pd
import pytest

from src.data.split_data import chronological_split
from src.models.isolation_forest_model import IsolationForestThreatDetector
from src.models.xgboost_model import XGBoostThreatClassifier


@pytest.fixture
def synthetic_split_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a minimal 100-event chronological dataset with simulated threats."""
    rng = np.random.RandomState(42)
    n = 100

    timestamps = pd.date_range("2026-01-01 00:00:00", periods=n, freq="h")
    # 90 normal, 10 anomalies
    is_anomaly = np.zeros(n, dtype=int)
    is_anomaly[rng.choice(n, size=10, replace=False)] = 1

    features_df = pd.DataFrame({
        "feature_volume": rng.lognormal(mean=5, sigma=1, size=n),
        "feature_hour": [t.hour for t in timestamps],
        "feature_degree": rng.poisson(lam=3, size=n),
    })

    targets_df = pd.DataFrame({
        "event_id": [f"EVT-{i:04d}" for i in range(n)],
        "user_id": [f"USR-{i % 5}" for i in range(n)],
        "timestamp": timestamps.strftime("%Y-%m-%d %H:%M:%S"),
        "is_anomaly": is_anomaly,
        "anomaly_scenario": ["threat" if a == 1 else "benign" for a in is_anomaly],
    })

    return features_df, targets_df


def test_chronological_split_ordering(synthetic_split_data: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    """Verify that temporal ordering is strictly preserved across partitions."""
    features_df, targets_df = synthetic_split_data
    (
        X_tr,
        y_tr,
        meta_tr,
        X_va,
        y_va,
        meta_va,
        X_te,
        y_te,
        meta_te,
        report,
    ) = chronological_split(features_df, targets_df, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15)

    assert report["temporal_order_verified"] is True
    assert len(X_tr) == 70
    assert len(X_va) == 15
    assert len(X_te) == 15

    # Check timestamp boundaries
    tr_max = pd.to_datetime(meta_tr["timestamp"]).max()
    va_min = pd.to_datetime(meta_va["timestamp"]).min()
    va_max = pd.to_datetime(meta_va["timestamp"]).max()
    te_min = pd.to_datetime(meta_te["timestamp"]).min()

    assert tr_max <= va_min
    assert va_max <= te_min


def test_target_leakage_in_features_detected() -> None:
    """Verify that passing prohibited columns in features raises ValueError."""
    corrupt_features = pd.DataFrame({
        "feature_a": [1.0, 2.0],
        "is_anomaly": [0, 1],  # LEAKAGE
    })
    targets = pd.DataFrame({
        "event_id": ["E1", "E2"],
        "timestamp": ["2026-01-01 00:00:00", "2026-01-01 01:00:00"],
        "is_anomaly": [0, 1],
    })

    with pytest.raises(ValueError) as exc:
        chronological_split(corrupt_features, targets)
    assert "CRITICAL TARGET LEAKAGE" in str(exc.value)


def test_isolation_forest_score_direction_and_normal_fit(
    synthetic_split_data: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """Verify Isolation Forest fits on normal events only and scores higher for outliers."""
    features_df, targets_df = synthetic_split_data
    (
        X_tr,
        y_tr,
        _,
        X_va,
        y_va,
        _,
        X_te,
        y_te,
        _,
        _,
    ) = chronological_split(features_df, targets_df)

    iso = IsolationForestThreatDetector(n_estimators=50, random_state=42)
    iso.fit(X_tr, y=y_tr)

    assert iso.fitted_on_normal_only is True
    assert iso.is_fitted is True

    # Extreme synthetic outlier should receive a higher threat score than a typical point
    typical_point = pd.DataFrame([{
        "feature_volume": float(X_tr["feature_volume"].median()),
        "feature_hour": 12,
        "feature_degree": int(X_tr["feature_degree"].median()),
    }])
    extreme_outlier = pd.DataFrame([{
        "feature_volume": 1000000.0,
        "feature_hour": 3,
        "feature_degree": 999,
    }])

    score_typical = iso.score_samples(typical_point)[0]
    score_outlier = iso.score_samples(extreme_outlier)[0]

    # Higher score = more anomalous
    assert score_outlier > score_typical, (
        f"Outlier score ({score_outlier}) should be strictly higher than normal score ({score_typical})"
    )


def test_isolation_forest_threshold_tuning_and_persistence(
    synthetic_split_data: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """Verify threshold tuning on validation set and model persistence."""
    features_df, targets_df = synthetic_split_data
    (
        X_tr,
        y_tr,
        _,
        X_va,
        y_va,
        _,
        X_te,
        y_te,
        _,
        _,
    ) = chronological_split(features_df, targets_df)

    iso = IsolationForestThreatDetector(n_estimators=50, random_state=42)
    iso.fit(X_tr, y=y_tr)

    tune_info = iso.tune_threshold_on_validation(X_va, y_va, metric="f1")
    assert iso.operational_threshold is not None
    assert tune_info["selected_threshold"] == iso.operational_threshold

    preds_before = iso.predict(X_te)
    scores_before = iso.score_samples(X_te)

    with tempfile.TemporaryDirectory() as tmp_dir:
        model_file = pathlib.Path(tmp_dir) / "test_iso.joblib"
        iso.save(model_file)

        loaded_iso = IsolationForestThreatDetector.load(model_file)
        assert loaded_iso.operational_threshold == iso.operational_threshold
        preds_after = loaded_iso.predict(X_te)
        scores_after = loaded_iso.score_samples(X_te)

        np.testing.assert_array_equal(preds_before, preds_after)
        np.testing.assert_allclose(scores_before, scores_after, rtol=1e-5)


def test_xgboost_fit_tune_and_persistence(
    synthetic_split_data: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """Verify XGBoost classifier fitting, threshold tuning, and native JSON persistence."""
    features_df, targets_df = synthetic_split_data
    (
        X_tr,
        y_tr,
        _,
        X_va,
        y_va,
        _,
        X_te,
        y_te,
        _,
        _,
    ) = chronological_split(features_df, targets_df)

    xgb_clf = XGBoostThreatClassifier(
        n_estimators=40,
        max_depth=3,
        random_state=42,
    )
    xgb_clf.fit(X_tr, y_tr, X_val=X_va, y_val=y_va, early_stopping_rounds=10)

    assert xgb_clf.is_fitted is True
    assert xgb_clf.scale_pos_weight > 1.0  # Since normal events outnumber threats

    probs = xgb_clf.predict_proba(X_te)
    assert len(probs) == len(X_te)
    assert (probs >= 0.0).all() and (probs <= 1.0).all()

    tune_info = xgb_clf.tune_threshold_on_validation(X_va, y_va, metric="f1")
    assert 0.1 <= xgb_clf.operational_threshold <= 0.9

    preds_before = xgb_clf.predict(X_te)

    with tempfile.TemporaryDirectory() as tmp_dir:
        model_file = pathlib.Path(tmp_dir) / "test_xgb.json"
        xgb_clf.save(model_file)

        loaded_xgb = XGBoostThreatClassifier.load(model_file)
        assert loaded_xgb.is_fitted is True
        probs_after = loaded_xgb.predict_proba(X_te)
        preds_after = loaded_xgb.predict(X_te)

        np.testing.assert_allclose(probs, probs_after, rtol=1e-5)
        np.testing.assert_array_equal(preds_before, preds_after)
