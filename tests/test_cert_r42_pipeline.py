"""Comprehensive unit & integration tests for the CMU-CERT r4.2 pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

import joblib
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app.cert_dashboard_data import (
    fetch_underlying_cert_events,
    filter_and_rank_cert_user_days,
    load_cert_dashboard_context,
)
from src.data.cert_r42_ingest import (
    ScenarioConflictError,
    SchemaValidationError,
    build_policy_b_targets,
    namespace_event_id,
    parse_cert_answers,
    validate_cert_directory_schemas,
)
from src.evaluation.cert_r42_evaluate import (
    compute_multiclass_metrics,
    split_chronological_cert,
    split_user_disjoint,
)
from src.features.cert_r42_features import (
    EXPERIMENT_B_EXCLUDED_FEATURES,
    PROHIBITED_FEATURE_COLUMNS,
    build_past_only_ldap_features,
    compute_past_only_behavioral_features,
    select_experiment_b_features,
)
from src.features.cert_r42_graph import compute_cert_past_only_graph_features
from src.models.cert_explainability import CERTMultiClassExplainer, normalize_multiclass_shap_values
from src.models.cert_multiclass_model import CERTDualLayerEnsemble, CERTMultiClassXGBoost
from src.models.isolation_forest_model import IsolationForestThreatDetector


def test_event_id_source_namespacing_and_schema_validation() -> None:
    """Verify source namespacing prevents cross-table ID collisions and schema check catches errors."""
    assert namespace_event_id("logon", "{ABC}") == "logon:{ABC}"
    assert namespace_event_id("file", "{ABC}") == "file:{ABC}"
    assert namespace_event_id("logon", "{ABC}") != namespace_event_id("file", "{ABC}")

    # Real directory passes validation
    prov = validate_cert_directory_schemas(Path("data/raw/r4.2/r4.2"))
    assert "http.csv" in prov["files"]
    assert prov["ldap"]["file_count"] == 18

    # Missing file fails loudly
    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(FileNotFoundError):
            validate_cert_directory_schemas(Path(tmp))


def test_schema_validation_rejects_missing_columns() -> None:
    """Verify SchemaValidationError is raised when required CSV columns are absent."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, cols in [
            ("logon.csv", ["id", "date", "user", "pc", "activity"]),
            ("device.csv", ["id", "date", "user", "pc", "activity"]),
            ("file.csv", ["id", "date", "user", "pc", "filename", "content"]),
            ("email.csv", ["id", "date", "user", "pc", "to", "cc", "bcc", "from", "size", "content"]),  # missing attachments
            ("http.csv", ["id", "date", "user", "pc", "url", "content"]),
        ]:
            pd.DataFrame(columns=cols).to_csv(root / name, index=False)
        (root / "LDAP").mkdir()
        with pytest.raises(SchemaValidationError):
            validate_cert_directory_schemas(root)


def test_answer_parsing_policy_b_and_benign_supervisor_exclusion() -> None:
    """Verify official r4.2 answers parse cleanly and Policy B excludes benign Day-1 supervisor replies."""
    parsed = parse_cert_answers("data/raw/answers", release="4.2")
    events_df = parsed["events_df"]
    assert len(parsed["insiders_df"]) == 70
    assert len(events_df) == 7323

    # Build Policy B on active universe from processed targets (or synthetic subset including FAW0032)
    sample_universe = pd.DataFrame({
        "user_id": ["AAM0658", "BBS0039", "BBS0039", "FAW0032", "FAW0032", "AAE0190"],
        "date": ["2010-10-23", "2010-08-12", "2010-08-13", "2010-08-12", "2010-08-13", "2010-01-04"],
    })
    # Include all answer pairs so completeness assertion passes
    all_pairs = pd.concat([
        sample_universe,
        events_df[["insider_user", "date"]].drop_duplicates().rename(columns={"insider_user": "user_id"}),
    ], ignore_index=True).drop_duplicates()

    targets, summary = build_policy_b_targets(all_pairs, "data/raw/answers", release="4.2")
    # FAW0032 on 2010-08-12 (Day-1 benign supervisor reply) MUST have is_anomaly == 0
    faw_day1 = targets[(targets["user_id"] == "FAW0032") & (targets["date"] == "2010-08-12")].iloc[0]
    assert int(faw_day1["is_anomaly"]) == 0
    assert int(faw_day1["is_masquerade_victim_day"]) == 0

    # FAW0032 on 2010-08-13 (Day-2 masqueraded logon) stays 0 under Policy B, 1 under Policy B+ audit flag
    faw_day2 = targets[(targets["user_id"] == "FAW0032") & (targets["date"] == "2010-08-13")].iloc[0]
    assert int(faw_day2["is_anomaly"]) == 0
    assert int(faw_day2["is_masquerade_victim_day"]) == 1
    assert int(faw_day2["policy_b_plus_anomaly"]) == 1

    # Official Policy B distribution matches verified answer-key counts
    assert summary["class_distribution_by_id"]["1"] == 85
    assert summary["class_distribution_by_id"]["2"] == 861
    assert summary["class_distribution_by_id"]["3"] == 20


def test_scenario_conflict_raises_explicit_error() -> None:
    """Verify multi-scenario conflict on same (user_id, date) raises ScenarioConflictError."""
    with tempfile.TemporaryDirectory() as tmp:
        ans = Path(tmp)
        (ans / "r4.2-1").mkdir()
        (ans / "r4.2-2").mkdir()
        pd.DataFrame([
            {"dataset": "4.2", "scenario": "1", "details": "r4.2-1-U1.csv", "user": "U1", "start": "07/01/2010 01:00:00", "end": "07/01/2010 02:00:00"},
            {"dataset": "4.2", "scenario": "2", "details": "r4.2-2-U1.csv", "user": "U1", "start": "07/01/2010 03:00:00", "end": "07/01/2010 04:00:00"},
        ]).to_csv(ans / "insiders.csv", index=False)
        (ans / "r4.2-1" / "r4.2-1-U1.csv").write_text("logon,{E1},07/01/2010 01:00:00,U1,PC-1,Logon\n", encoding="utf-8")
        (ans / "r4.2-2" / "r4.2-2-U1.csv").write_text("device,{E2},07/01/2010 03:00:00,U1,PC-1,Connect\n", encoding="utf-8")

        with pytest.raises(ScenarioConflictError):
            parse_cert_answers(ans, release="4.2")


def test_temporal_and_graph_features_never_use_future_days() -> None:
    """Modifying day t+1 activity must never alter day t behavioral or NetworkX graph features."""
    base_agg = pd.DataFrame({
        "user_id": ["U1", "U1", "U1"],
        "date": ["2010-01-04", "2010-01-05", "2010-01-06"],
        "logon_count": [1, 2, 1],
        "logoff_count": [1, 2, 1],
        "after_hours_logon_count": [0, 0, 0],
        "weekend_logon_count": [0, 0, 0],
        "is_weekend": [0, 0, 0],
        "first_logon_hour": [9.0, 9.0, 9.0],
        "last_logoff_hour": [17.0, 17.0, 17.0],
        "unique_pcs_logged_on": [1, 1, 1],
        "logon_logoff_diff": [0, 0, 0],
        "after_hours_logon_ratio": [0.0, 0.0, 0.0],
        "workday_span_hours": [8.0, 8.0, 8.0],
        "device_connect_count": [0, 1, 0],
        "device_disconnect_count": [0, 1, 0],
        "device_total_events": [0, 2, 0],
        "after_hours_device_count": [0, 0, 0],
        "first_device_hour": [0.0, 10.0, 0.0],
        "last_device_hour": [0.0, 10.0, 0.0],
        "unique_device_pcs": [0, 1, 0],
        "file_copy_count": [0, 0, 0],
        "file_doc_count": [0, 0, 0],
        "file_pdf_count": [0, 0, 0],
        "file_txt_count": [0, 0, 0],
        "file_jpg_count": [0, 0, 0],
        "file_zip_count": [0, 0, 0],
        "file_exe_count": [0, 0, 0],
        "after_hours_file_count": [0, 0, 0],
        "file_unique_extensions": [0, 0, 0],
        "emails_sent_count": [2, 3, 2],
        "external_email_count": [0, 0, 0],
        "total_email_bytes": [10000.0, 15000.0, 10000.0],
        "total_attachments": [0, 0, 0],
        "emails_with_attachments": [0, 0, 0],
        "large_attachment_email_count": [0, 0, 0],
        "after_hours_email_count": [0, 0, 0],
        "unique_recipients_count": [2, 2, 2],
        "unique_external_email_domains": [0, 0, 0],
        "external_recipient_ratio": [0.0, 0.0, 0.0],
        "mean_email_bytes": [5000.0, 5000.0, 5000.0],
        "http_request_count": [5, 6, 5],
        "after_hours_http_count": [0, 0, 0],
        "http_job_site_count": [0, 0, 0],
        "http_leak_site_count": [0, 0, 0],
        "http_keylogger_site_count": [0, 0, 0],
        "http_upload_site_count": [0, 0, 0],
        "unique_http_domains": [2, 2, 2],
        "after_hours_http_ratio": [0.0, 0.0, 0.0],
    })
    future_mut = base_agg.copy()
    future_mut.loc[2, "device_connect_count"] = 500
    future_mut.loc[2, "after_hours_logon_count"] = 99

    beh_a = compute_past_only_behavioral_features(base_agg)
    beh_b = compute_past_only_behavioral_features(future_mut)
    pd.testing.assert_frame_equal(beh_a.iloc[:2], beh_b.iloc[:2])

    ge_a = pd.DataFrame({
        "user_id": ["U1", "U1", "U1"],
        "date": ["2010-01-04", "2010-01-05", "2010-01-06"],
        "logon_pcs": ["PC-1", "PC-1", "PC-2"],
        "device_pcs": ["", "", "PC-2"],
        "email_ext_domains": ["", "", "evil.com"],
        "http_domains": ["a.com", "b.com", "wikileaks.org"],
    })
    ge_b = ge_a.copy()
    ge_b.loc[2, "logon_pcs"] = "PC-99|PC-100"
    ge_b.loc[2, "http_domains"] = "x.com|y.com|z.com"

    gf_a = compute_cert_past_only_graph_features(ge_a)
    gf_b = compute_cert_past_only_graph_features(ge_b)
    pd.testing.assert_frame_equal(gf_a.iloc[:2], gf_b.iloc[:2])


def test_ldap_strictly_prior_month_prevents_future_leakage() -> None:
    """Verify LDAP join for month M uses snapshot M-1 and ignores future departures in M or M+1."""
    with tempfile.TemporaryDirectory() as tmp:
        ldap_dir = Path(tmp)
        pd.DataFrame([{
            "employee_name": "Alice", "user_id": "U1", "email": "a@dtaa.com",
            "role": "ITAdmin", "business_unit": "1", "functional_unit": "1 - Adminstration",
            "department": "6 - Security", "team": "T1", "supervisor": "Sup",
        }]).to_csv(ldap_dir / "2010-01.csv", index=False)
        # In 2010-02, U1 has departed (missing from snapshot)
        pd.DataFrame(columns=[
            "employee_name", "user_id", "email", "role", "business_unit",
            "functional_unit", "department", "team", "supervisor",
        ]).to_csv(ldap_dir / "2010-02.csv", index=False)

        ud = pd.DataFrame({"user_id": ["U1", "U1"], "date": ["2010-02-10", "2010-03-10"]})
        feats = build_past_only_ldap_features(ud, ldap_dir=ldap_dir)
        # On 2010-02-10, reads 2010-01 snapshot (still active ITAdmin) -> no future termination leak!
        assert int(feats.loc[0, "ldap_known_prior_month"]) == 1
        assert int(feats.loc[0, "ldap_is_it_admin"]) == 1
        # On 2010-03-10, reads 2010-02 snapshot (departed in prior month)
        assert int(feats.loc[1, "ldap_known_prior_month"]) == 0


def test_processed_cert_feature_target_separation_and_counts() -> None:
    """Verify persisted CERT parquet artifacts maintain strict feature/target isolation."""
    feats = pd.read_parquet("data/processed/cert_r42/features.parquet")
    targets = pd.read_parquet("data/processed/cert_r42/targets.parquet")
    assert len(feats) == len(targets) == 330452
    assert len(PROHIBITED_FEATURE_COLUMNS.intersection(feats.columns)) == 0
    assert int(feats.isna().sum().sum()) == 0
    assert targets["scenario_id"].value_counts().to_dict() == {0: 329486, 1: 85, 2: 861, 3: 20}


def test_multiclass_xgboost_probabilities_shap_and_protocols() -> None:
    """Verify 4-class training, probability normalization, ensemble, protocols, and multi-class SHAP."""
    rng = np.random.RandomState(42)
    n = 160
    y = np.array([0] * 100 + [1] * 20 + [2] * 20 + [3] * 20)
    X = pd.DataFrame({
        "f_leak": np.where(y == 1, rng.normal(5, 0.5, n), rng.normal(0, 0.2, n)),
        "f_usb": np.where(y == 2, rng.normal(5, 0.5, n), rng.normal(0, 0.2, n)),
        "f_keylog": np.where(y == 3, rng.normal(5, 0.5, n), rng.normal(0, 0.2, n)),
        "f_noise": rng.normal(0, 1.0, n),
    })
    targets = pd.DataFrame({
        "user_id": [f"U{i % 20:02d}" for i in range(n)],
        "date": pd.date_range("2010-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
        "scenario_id": y,
        "is_anomaly": (y > 0).astype(int),
    })

    # Test both splitters
    s1 = split_user_disjoint(X, targets, random_state=42)
    assert s1["split_info"]["disjoint_verified"] is True
    assert set(s1["meta_train"]["user_id"]).isdisjoint(set(s1["meta_test"]["user_id"]))

    s2 = split_chronological_cert(X, targets, train_end_date="2010-04-10", val_end_date="2010-05-10")
    assert s2["split_info"]["temporal_order_verified"] is True
    assert str(s2["meta_train"]["date"].max()) < str(s2["meta_val"]["date"].min())

    clf = CERTMultiClassXGBoost(n_estimators=20, max_depth=3, random_state=42)
    clf.fit(s1["X_train"], s1["y_train"], X_val=s1["X_val"], y_val=s1["y_val"], early_stopping_rounds=5)
    assert len(clf.class_weights_summary) == 4
    assert clf.class_weights_summary["1"] > clf.class_weights_summary["0"]

    structured = clf.predict_structured(s1["X_test"])
    probs = structured[["prob_normal", "prob_scenario_1", "prob_scenario_2", "prob_scenario_3"]].values
    assert probs.shape == (len(s1["X_test"]), 4)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(structured["overall_threat_probability"].values, 1.0 - probs[:, 0], atol=1e-6)

    metrics = compute_multiclass_metrics(s1["y_test"].values, probs)
    assert np.asarray(metrics["confusion_matrix_4x4"]).shape == (4, 4)

    ens = CERTDualLayerEnsemble(xgb_weight=0.8).fit_normalizer(np.array([0.3, 0.5, 0.7]))
    prio = ens.score(structured["overall_threat_probability"].values, np.linspace(0.2, 0.8, len(s1["X_test"])))
    assert (prio >= 0.0).all() and (prio <= 1.0).all()

    # Multi-class SHAP normalization & additivity
    arr_list = [np.zeros((5, 4)) for _ in range(4)]
    assert normalize_multiclass_shap_values(arr_list, num_classes=4).shape == (5, 4, 4)

    exp = CERTMultiClassExplainer(clf)
    add_res = exp.verify_additivity(s1["X_test"].iloc[:15], atol=1e-4)
    assert add_res["passed"] is True
    local = exp.explain_user_day(s1["X_test"].iloc[[0]], top_k=3)
    assert len(local["top_drivers"]) == 3


def test_cert_dashboard_backend_and_streamlit_app_compat() -> None:
    """Verify CERT Experiment B dashboard context, filtering, and CERT-only Streamlit AppTest."""
    cctx = load_cert_dashboard_context("exp1_user_disjoint")
    assert len(cctx.preds_df) > 0
    assert "predicted_scenario_name" in cctx.preds_df.columns
    assert list(cctx.X_test.columns) == list(cctx.xgb_clf.feature_names)
    assert len(cctx.X_test.columns) == 89

    ranked = filter_and_rank_cert_user_days(cctx.preds_df, predicted_classes=[1, 2, 3])
    assert ranked["alert_priority_score"].is_monotonic_decreasing

    sample_row = ranked.iloc[0]
    raw = fetch_underlying_cert_events(str(sample_row["user_id"]), str(sample_row["date"]), include_http=False)
    assert "logon" in raw

    app_path = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=60)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 3
    assert any("End-of-Day Insider-Threat Detection" in t.value for t in at.title)


def test_isolation_forest_normal_fit_and_persistence() -> None:
    """Verify shared IsolationForestThreatDetector fits normal-only data, scores outliers higher, and persists."""
    rng = np.random.RandomState(42)
    X_tr = pd.DataFrame(rng.normal(0.0, 0.5, size=(120, 3)), columns=["f1", "f2", "f3"])
    y_tr = np.zeros(120, dtype=int)
    y_tr[:10] = 1
    X_tr.iloc[:10] = 8.0

    iso = IsolationForestThreatDetector(n_estimators=40, random_state=42)
    iso.fit(X_tr, y=y_tr)
    assert iso.fitted_on_normal_only is True

    norm_score = iso.score_samples(pd.DataFrame([[0.0, 0.0, 0.0]], columns=["f1", "f2", "f3"]))[0]
    out_score = iso.score_samples(pd.DataFrame([[12.0, 12.0, 12.0]], columns=["f1", "f2", "f3"]))[0]
    assert out_score > norm_score

    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "iso.joblib"
        iso.save(p)
        loaded = IsolationForestThreatDetector.load(p)
        assert loaded.score_samples(pd.DataFrame([[12.0, 12.0, 12.0]], columns=["f1", "f2", "f3"]))[0] == pytest.approx(out_score)


def test_cert_visual_metrics_generated() -> None:
    """Verify complete visual metric suite exists for Experiment B in reports/cert_r42/figures."""
    fig_dir = Path("reports/cert_r42/figures")
    expected = [
        "exp1_user_disjoint_confusion_matrix.png",
        "exp1_user_disjoint_per_class_metrics.png",
        "exp1_user_disjoint_roc_pr_curves.png",
        "exp1_user_disjoint_precision_at_k.png",
        "exp2_chronological_confusion_matrix.png",
        "exp2_chronological_per_class_metrics.png",
        "exp2_chronological_roc_pr_curves.png",
        "exp2_chronological_precision_at_k.png",
        "cert_policy_b_class_distribution.png",
        "cert_ablation_comparison.png",
        "cert_threshold_sensitivity.png",
    ]
    for fname in expected:
        fp = fig_dir / fname
        assert fp.exists() and fp.stat().st_size > 10000, f"Missing/empty visual metric: {fp}"


def test_experiment_b_default_model_inference_and_metrics() -> None:
    """Verify persisted primary Experiment B models load with 89 ordered features and valid 4-class inference."""
    raw_feats = pd.read_parquet("data/processed/cert_r42/features.parquet")
    targets = pd.read_parquet("data/processed/cert_r42/targets.parquet")
    b_feats = select_experiment_b_features(raw_feats)
    assert b_feats.shape[1] == 89
    assert not set(EXPERIMENT_B_EXCLUDED_FEATURES).intersection(b_feats.columns)

    with open("reports/cert_r42/evaluation_report.json", "r", encoding="utf-8") as f:
        eval_rep = json.load(f)
    assert eval_rep["model_variant"] == "Experiment B (89 features)"
    assert eval_rep["experiment_1_user_disjoint"]["xgboost_multiclass_metrics"]["macro_f1"] == pytest.approx(0.957266, abs=1e-4)
    assert eval_rep["experiment_2_chronological"]["xgboost_multiclass_metrics"]["macro_f1"] == pytest.approx(0.852125, abs=1e-4)

    for proto_key, split_bundle in [
        ("exp1_user_disjoint", split_user_disjoint(b_feats, targets, random_state=42)),
        ("exp2_chronological", split_chronological_cert(b_feats, targets)),
    ]:
        mod_dir = Path("models/cert_r42") / proto_key
        clf = CERTMultiClassXGBoost.load(mod_dir / "xgboost_multiclass")
        iso = joblib.load(mod_dir / "isolation_forest.joblib")
        assert len(clf.feature_names) == 89
        assert clf.weight_power == pytest.approx(0.5)
        assert list(clf.feature_names) == list(b_feats.columns)
        assert not set(EXPERIMENT_B_EXCLUDED_FEATURES).intersection(clf.feature_names)

        X_sample = split_bundle["X_test"].iloc[:32]
        structured = clf.predict_structured(X_sample)
        probs = structured[["prob_normal", "prob_scenario_1", "prob_scenario_2", "prob_scenario_3"]].values
        assert probs.shape == (32, 4)
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)
        assert set(structured["predicted_class_id"].unique()).issubset({0, 1, 2, 3})
        np.testing.assert_allclose(structured["overall_threat_probability"].values, 1.0 - probs[:, 0], atol=1e-6)
        assert iso is not None
