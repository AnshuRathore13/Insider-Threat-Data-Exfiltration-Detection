"""Phase 4 Pipeline: SHAP Model Explainability & Cost-Sensitive Security Evaluation.

Loads the Phase 3 trained models and chronological data split to execute:
1. TreeSHAP Global & Local Explainability for XGBoost and Isolation Forest
   (including additivity checks and human-readable SOC alert narratives).
2. Security Cost Modeling (asymmetric False Negative breach cost vs. False
   Positive analyst triage cost) and validation-only cost-optimal thresholding.
3. Multi-Budget Precision@K / Recall@K / Lift@K Evaluation across XGBoost,
   Isolation Forest, and Dual-Layer Ensemble scoring.
4. Export of structured JSON reports and publication-ready figures for Phase 5 UI.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np

from src.data.split_data import load_and_split_data
from src.evaluation.cost_evaluation import (
    DualLayerEnsembleScorer,
    SecurityCostConfig,
    compute_security_cost,
    evaluate_cost_curve_over_thresholds,
    evaluate_precision_recall_at_k_curve,
    tune_cost_optimal_threshold,
)
from src.evaluation.metrics import compute_security_metrics
from src.models.explainability import ThreatExplainer
from src.models.isolation_forest_model import IsolationForestThreatDetector
from src.models.xgboost_model import XGBoostThreatClassifier
from src.visualization.shap_plots import (
    plot_local_shap_waterfall,
    plot_precision_at_k_curve,
    plot_security_cost_curve,
    plot_shap_beeswarm,
    plot_shap_global_importance,
)


def run_phase4_pipeline(
    features_path: str = "data/processed/features.csv",
    targets_path: str = "data/processed/targets.csv",
    xgb_model_path: str = "models/xgboost_threat_model.json",
    iso_model_path: str = "models/isolation_forest.joblib",
    reports_dir: str = "reports",
    fp_cost: float = 50.0,
    fn_cost: float = 15000.0,
    tp_cost: float = 150.0,
    xgb_ensemble_weight: float = 0.80,
) -> dict[str, Any]:
    """Execute end-to-end Phase 4 SHAP explainability and security cost evaluation."""
    r_dir = Path(reports_dir)
    fig_dir = r_dir / "figures"
    r_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    cost_cfg = SecurityCostConfig(
        fp_triage_cost=fp_cost,
        fn_breach_cost=fn_cost,
        tp_response_cost=tp_cost,
    )

    # 1. Load Chronological Splits & Saved Models
    print("[*] Loading chronological data split and Phase 3 models...")
    (
        X_train,
        y_train,
        meta_train,
        X_val,
        y_val,
        meta_val,
        X_test,
        y_test,
        meta_test,
        split_report,
    ) = load_and_split_data(features_path, targets_path)

    xgb_clf = XGBoostThreatClassifier.load(xgb_model_path)
    iso_det = IsolationForestThreatDetector.load(iso_model_path)

    y_val_arr = y_val.values
    y_test_arr = y_test.values

    # 2. Compute Continuous Scores on Validation & Held-Out Test Sets
    xgb_val_probs = xgb_clf.predict_proba(X_val)
    xgb_test_probs = xgb_clf.predict_proba(X_test)
    xgb_test_f1_preds = xgb_clf.predict(X_test)

    iso_val_scores = iso_det.score_samples(X_val)
    iso_test_scores = iso_det.score_samples(X_test)
    iso_test_f1_preds = iso_det.predict(X_test)

    # Dual-Layer Ensemble (normalizer fitted strictly on validation scores)
    ensemble = DualLayerEnsembleScorer(xgb_weight=xgb_ensemble_weight)
    ensemble.fit_normalizer(iso_val_scores)
    ens_val_scores = ensemble.score(xgb_val_probs, iso_val_scores)
    ens_test_scores = ensemble.score(xgb_test_probs, iso_test_scores)

    # 3. Cost-Optimal Threshold Tuning (Strictly on Validation Set)
    print("[*] Tuning cost-optimal operational thresholds on validation partition...")
    xgb_cost_tune = tune_cost_optimal_threshold(y_val_arr, xgb_val_probs, cost_cfg)
    iso_cost_tune = tune_cost_optimal_threshold(y_val_arr, iso_val_scores, cost_cfg)
    ens_cost_tune = tune_cost_optimal_threshold(y_val_arr, ens_val_scores, cost_cfg)

    xgb_cost_thresh = xgb_cost_tune["selected_threshold"]
    iso_cost_thresh = iso_cost_tune["selected_threshold"]
    ens_cost_thresh = ens_cost_tune["selected_threshold"]

    xgb_test_cost_preds = (xgb_test_probs >= xgb_cost_thresh).astype(int)
    iso_test_cost_preds = (iso_test_scores >= iso_cost_thresh).astype(int)
    ens_test_cost_preds = (ens_test_scores >= ens_cost_thresh).astype(int)

    # Evaluate Held-Out Security Cost for F1-tuned vs Cost-tuned policies
    cost_evaluations = {
        "xgboost_f1_tuned": compute_security_cost(y_test_arr, xgb_test_f1_preds, cost_cfg),
        "xgboost_cost_tuned": compute_security_cost(y_test_arr, xgb_test_cost_preds, cost_cfg),
        "isolation_forest_f1_tuned": compute_security_cost(y_test_arr, iso_test_f1_preds, cost_cfg),
        "isolation_forest_cost_tuned": compute_security_cost(y_test_arr, iso_test_cost_preds, cost_cfg),
        "ensemble_cost_tuned": compute_security_cost(y_test_arr, ens_test_cost_preds, cost_cfg),
    }

    # Detailed security metrics for cost-tuned XGBoost & Ensemble
    xgb_cost_metrics = compute_security_metrics(
        y_true=y_test_arr,
        y_pred=xgb_test_cost_preds,
        y_scores=xgb_test_probs,
        model_name="XGBoost_CostTuned",
        operational_threshold=xgb_cost_thresh,
    )
    ens_cost_metrics = compute_security_metrics(
        y_true=y_test_arr,
        y_pred=ens_test_cost_preds,
        y_scores=ens_test_scores,
        model_name="DualLayerEnsemble_CostTuned",
        operational_threshold=ens_cost_thresh,
    )

    # 4. Multi-Budget Precision@K / Recall@K / Lift@K Curves
    print("[*] Evaluating multi-budget Precision@K & Recall@K curves on held-out test set...")
    budgets = [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15]
    precision_k_curves = {
        "XGBoost": evaluate_precision_recall_at_k_curve(y_test_arr, xgb_test_probs, budgets, cost_cfg),
        "Dual-Layer Ensemble": evaluate_precision_recall_at_k_curve(y_test_arr, ens_test_scores, budgets, cost_cfg),
        "Isolation Forest": evaluate_precision_recall_at_k_curve(y_test_arr, iso_test_scores, budgets, cost_cfg),
    }

    baseline_prevalence = float(np.mean(y_test_arr))
    plot_precision_at_k_curve(
        precision_k_curves,
        baseline_prevalence=baseline_prevalence,
        output_path=fig_dir / "precision_at_k_curve.png",
    )

    xgb_cost_curve = evaluate_cost_curve_over_thresholds(y_test_arr, xgb_test_probs, cost_cfg, n_points=80)
    baseline_no_det = cost_evaluations["xgboost_f1_tuned"]["cost_breakdown"]["baseline_no_detection_cost"]
    plot_security_cost_curve(
        cost_curve=xgb_cost_curve,
        f1_threshold=xgb_clf.operational_threshold,
        cost_opt_threshold=xgb_cost_thresh,
        baseline_no_detection_cost=baseline_no_det,
        output_path=fig_dir / "security_cost_curve.png",
        model_name="XGBoost Threat Classifier",
    )

    # 5. TreeSHAP Global & Local Explainability
    print("[*] Computing exact TreeSHAP explanations for XGBoost and Isolation Forest...")
    xgb_explainer = ThreatExplainer(xgb_clf)
    iso_explainer = ThreatExplainer(iso_det)

    xgb_additivity = xgb_explainer.verify_additivity(X_test.iloc[:200])
    iso_additivity = iso_explainer.verify_additivity(X_test.iloc[:200])
    print(f"    XGBoost TreeSHAP additivity max diff: {xgb_additivity['max_abs_diff']:.2e} (passed={xgb_additivity['passed']})")
    print(f"    IsoForest TreeSHAP additivity max diff: {iso_additivity['max_abs_diff']:.2e} (passed={iso_additivity['passed']})")

    xgb_shap_test = xgb_explainer.compute_shap_values(X_test)
    xgb_global = xgb_explainer.explain_global(X_test, y=y_test_arr, top_n=15)
    iso_global = iso_explainer.explain_global(X_test, y=y_test_arr, top_n=15)

    # Export SHAP Figures
    print("[*] Exporting SHAP visualizations to reports/figures/...")
    plot_shap_global_importance(
        xgb_global,
        output_path=fig_dir / "shap_global_importance.png",
        title="XGBoost Global Threat Feature Importance (Mean |TreeSHAP|)",
        top_n=15,
    )
    plot_shap_global_importance(
        iso_global,
        output_path=fig_dir / "shap_isolation_forest_importance.png",
        title="Isolation Forest Global Anomaly Drivers (Mean |Path-Length SHAP|)",
        top_n=15,
    )
    plot_shap_beeswarm(
        xgb_shap_test,
        X_test,
        output_path=fig_dir / "shap_summary_beeswarm.png",
        title="XGBoost SHAP Summary Beeswarm (Held-Out Test Events)",
        max_display=15,
    )

    # Explain top-20 ranked alerts + local waterfall for #1 threat
    xgb_top_alerts = xgb_explainer.explain_top_ranked_alerts(
        X_test,
        y_true=y_test_arr,
        meta_df=meta_test,
        top_k_alerts=20,
        top_n_drivers=5,
    )
    iso_top_alerts = iso_explainer.explain_top_ranked_alerts(
        X_test,
        y_true=y_test_arr,
        meta_df=meta_test,
        top_k_alerts=10,
        top_n_drivers=5,
    )

    if xgb_top_alerts:
        top_row_idx = xgb_top_alerts[0]["row_index"]
        top_inst = xgb_explainer.explain_instance(X_test.iloc[[top_row_idx]], top_k=10)
        evt_id = xgb_top_alerts[0].get("event_id", f"row_{top_row_idx}")
        scen = xgb_top_alerts[0].get("anomaly_scenario", "unknown")
        plot_local_shap_waterfall(
            top_inst,
            output_path=fig_dir / "shap_local_top_threat.png",
            title=f"Top Alert SHAP Attribution: {evt_id} ({scen}, P={top_inst['score']:.4f})",
            top_k=10,
        )

    # Error analysis: explain False Positives & False Negatives at F1 threshold
    fp_indices = np.where((xgb_test_f1_preds == 1) & (y_test_arr == 0))[0]
    fn_indices = np.where((xgb_test_f1_preds == 0) & (y_test_arr == 1))[0]

    def _explain_index_list(indices: np.ndarray, limit: int = 10) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for idx in indices[:limit]:
            exp = xgb_explainer.explain_instance(X_test.iloc[[int(idx)]], top_k=5)
            meta_row = meta_test.iloc[int(idx)]
            items.append({
                "row_index": int(idx),
                "event_id": str(meta_row.get("event_id", "")),
                "user_id": str(meta_row.get("user_id", "")),
                "timestamp": str(meta_row.get("timestamp", "")),
                "anomaly_scenario": str(meta_row.get("anomaly_scenario", "")),
                "score": exp["score"],
                "narrative_reasons": exp["narrative_reasons"],
            })
        return items

    error_analysis = {
        "f1_threshold_false_positives": _explain_index_list(fp_indices, limit=10),
        "f1_threshold_false_negatives": _explain_index_list(fn_indices, limit=10),
    }

    # 6. Export Reports
    phase4_report = {
        "cost_configuration": {
            "fp_triage_cost": cost_cfg.fp_triage_cost,
            "fn_breach_cost": cost_cfg.fn_breach_cost,
            "tp_response_cost": cost_cfg.tp_response_cost,
            "currency": cost_cfg.currency,
        },
        "threshold_comparison": {
            "xgboost_f1_threshold": xgb_clf.operational_threshold,
            "xgboost_cost_optimal_threshold": xgb_cost_thresh,
            "isolation_forest_f1_threshold": iso_det.operational_threshold,
            "isolation_forest_cost_optimal_threshold": iso_cost_thresh,
            "ensemble_xgb_weight": xgb_ensemble_weight,
            "ensemble_cost_optimal_threshold": ens_cost_thresh,
        },
        "security_cost_evaluation": cost_evaluations,
        "cost_tuned_classification_metrics": {
            "xgboost_cost_tuned": xgb_cost_metrics,
            "ensemble_cost_tuned": ens_cost_metrics,
        },
        "precision_at_k_curves": precision_k_curves,
        "shap_verification": {
            "xgboost_additivity": xgb_additivity,
            "isolation_forest_additivity": iso_additivity,
        },
        "global_shap_importance": {
            "xgboost_top15": xgb_global["top_features"],
            "isolation_forest_top15": iso_global["top_features"],
        },
    }

    alerts_report = {
        "xgboost_top20_alerts": xgb_top_alerts,
        "isolation_forest_top10_alerts": iso_top_alerts,
        "error_analysis": error_analysis,
    }

    report_path = r_dir / "phase4_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(phase4_report, f, indent=2)

    alerts_path = r_dir / "top_alerts_explanations.json"
    with open(alerts_path, "w", encoding="utf-8") as f:
        json.dump(alerts_report, f, indent=2)

    print(f"[+] Exported Phase 4 report to: {report_path}")
    print(f"[+] Exported ranked alert SHAP explanations to: {alerts_path}")

    return phase4_report


def print_phase4_summary(report: dict[str, Any]) -> None:
    """Print an executive Phase 4 summary table to stdout."""
    costs = report["security_cost_evaluation"]
    print("\n" + "=" * 86)
    print(" PHASE 4: SECURITY COST & EXPLAINABILITY SUMMARY (HELD-OUT TEST) ".center(86))
    print("=" * 86)
    print(f"{'Policy / Model':<30} | {'TP':>4} | {'FP':>4} | {'FN':>4} | {'Total Cost':>12} | {'Net Savings':>13}")
    print("-" * 86)
    for name, res in costs.items():
        c = res["counts"]
        b = res["cost_breakdown"]
        print(
            f"{name:<30} | {c['true_positives']:>4} | {c['false_positives']:>4} | "
            f"{c['false_negatives']:>4} | ${b['total_security_cost']:>10,.0f} | ${b['net_savings']:>11,.0f}"
        )
    print("-" * 86)

    print("\nTop 10 Global Threat Features (XGBoost Mean |TreeSHAP|):")
    for idx, feat in enumerate(report["global_shap_importance"]["xgboost_top15"][:10], start=1):
        print(
            f"  {idx:2d}. {feat['feature']:<30} | mean|SHAP|={feat['mean_abs_shap']:.4f} "
            f"({feat['importance_share_pct']:.1f}%)"
        )
    print("=" * 86 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 SHAP & Security Cost Evaluation.")
    parser.add_argument("--features", type=str, default="data/processed/features.csv")
    parser.add_argument("--targets", type=str, default="data/processed/targets.csv")
    parser.add_argument("--xgb-model", type=str, default="models/xgboost_threat_model.json")
    parser.add_argument("--iso-model", type=str, default="models/isolation_forest.joblib")
    parser.add_argument("--reports-dir", type=str, default="reports")
    parser.add_argument("--fp-cost", type=float, default=50.0)
    parser.add_argument("--fn-cost", type=float, default=15000.0)
    parser.add_argument("--tp-cost", type=float, default=150.0)
    parser.add_argument("--xgb-weight", type=float, default=0.80)
    args = parser.parse_args()

    report = run_phase4_pipeline(
        features_path=args.features,
        targets_path=args.targets,
        xgb_model_path=args.xgb_model,
        iso_model_path=args.iso_model,
        reports_dir=args.reports_dir,
        fp_cost=args.fp_cost,
        fn_cost=args.fn_cost,
        tp_cost=args.tp_cost,
        xgb_ensemble_weight=args.xgb_weight,
    )
    print_phase4_summary(report)


if __name__ == "__main__":
    main()
