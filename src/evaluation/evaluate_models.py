"""Model Training and Comprehensive Security Evaluation Pipeline.

Executes end-to-end:
1. Chronological Data Splitting (70% Train, 15% Val, 15% Test).
2. Unsupervised Isolation Forest (Trained on Normal Baseline, Threshold Tuned on Val).
3. Supervised XGBoost (Imbalance Weighted, Early Stopping on Val PR-AUC).
4. Rigorous Held-Out Test Evaluation:
   - Accuracy, Balanced Accuracy, Precision, Recall, F1-Score
   - ROC-AUC and PR-AUC
   - Precision@K for Top 1% and Top 5% Analyst Triage Budgets
   - Lift over Random Baseline
5. Export of Visual Evaluation Artifacts (ROC Curves, PR Curves, Confusion Matrices).
6. Model Serialization to models/ directory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import precision_recall_curve, roc_curve

from src.data.split_data import load_and_split_data
from src.evaluation.metrics import compute_security_metrics
from src.models.isolation_forest_model import IsolationForestThreatDetector
from src.models.xgboost_model import XGBoostThreatClassifier


def plot_evaluation_curves(
    y_test: np.ndarray,
    iso_scores: np.ndarray,
    xgb_probs: np.ndarray,
    output_dir: str | Path,
) -> None:
    """Generate and save ROC and PR curves comparing Isolation Forest and XGBoost."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid", palette="muted")

    # --- 1. ROC Curves ---
    plt.figure(figsize=(8, 6), dpi=150)
    # Isolation Forest ROC
    fpr_iso, tpr_iso, _ = roc_curve(y_test, iso_scores)
    # XGBoost ROC
    fpr_xgb, tpr_xgb, _ = roc_curve(y_test, xgb_probs)

    plt.plot(fpr_iso, tpr_iso, label="Isolation Forest (Unsupervised)", color="#1f77b4", lw=2)
    plt.plot(fpr_xgb, tpr_xgb, label="XGBoost (Supervised)", color="#2ca02c", lw=2)
    plt.plot([0, 1], [0, 1], "k--", label="Random Guess (AUC = 0.50)", alpha=0.6)

    plt.title("Receiver Operating Characteristic (ROC) Comparison", fontsize=12, fontweight="bold", pad=12)
    plt.xlabel("False Positive Rate (FPR)", fontsize=10)
    plt.ylabel("True Positive Rate (TPR / Recall)", fontsize=10)
    plt.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(out_dir / "roc_curves.png", bbox_inches="tight")
    plt.close()

    # --- 2. Precision-Recall Curves ---
    plt.figure(figsize=(8, 6), dpi=150)
    prec_iso, rec_iso, _ = precision_recall_curve(y_test, iso_scores)
    prec_xgb, rec_xgb, _ = precision_recall_curve(y_test, xgb_probs)
    baseline_prevalence = float(np.sum(y_test == 1) / len(y_test))

    plt.plot(rec_iso, prec_iso, label="Isolation Forest (Unsupervised)", color="#1f77b4", lw=2)
    plt.plot(rec_xgb, prec_xgb, label="XGBoost (Supervised)", color="#2ca02c", lw=2)
    plt.axhline(
        y=baseline_prevalence,
        color="red",
        linestyle="--",
        label=f"Random Prevalence Baseline ({baseline_prevalence:.1%})",
        alpha=0.7,
    )

    plt.title("Precision-Recall (PR) Curve for Imbalanced Threat Detection", fontsize=12, fontweight="bold", pad=12)
    plt.xlabel("Recall", fontsize=10)
    plt.ylabel("Precision", fontsize=10)
    plt.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    plt.savefig(out_dir / "pr_curves.png", bbox_inches="tight")
    plt.close()


def plot_confusion_matrices(
    iso_cm: dict[str, int],
    xgb_cm: dict[str, int],
    output_path: str | Path,
) -> None:
    """Plot side-by-side confusion matrices for both detection models."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=150)

    for idx, (title, cm) in enumerate([("Isolation Forest", iso_cm), ("XGBoost", xgb_cm)]):
        mat = np.array([
            [cm["true_negatives"], cm["false_positives"]],
            [cm["false_negatives"], cm["true_positives"]],
        ])
        ax = axes[idx]
        sns.heatmap(
            mat,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Predicted Normal", "Predicted Threat"],
            yticklabels=["Actual Normal", "Actual Threat"],
        )
        ax.set_title(f"{title} Confusion Matrix", fontsize=11, fontweight="bold")

    plt.suptitle("Held-Out Test Set Confusion Matrices", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def run_training_and_evaluation(
    features_path: str = "data/processed/features.csv",
    targets_path: str = "data/processed/targets.csv",
    models_dir: str = "models",
    reports_dir: str = "reports",
) -> dict[str, Any]:
    """Execute end-to-end model training, threshold tuning, and held-out evaluation."""
    m_dir = Path(models_dir)
    m_dir.mkdir(parents=True, exist_ok=True)
    r_dir = Path(reports_dir)
    r_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = r_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Data & Perform Chronological Split
    print("[*] Partitioning telemetry chronologically (70% Train, 15% Val, 15% Test)...")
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

    y_test_arr = y_test.values

    # 2. Train Isolation Forest (Normal Baseline Only)
    print("\n[*] Training Isolation Forest on normal baseline events only...")
    iso_detector = IsolationForestThreatDetector(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
    )
    iso_detector.fit(X_train, y=y_train)

    print("[*] Tuning Isolation Forest operational threshold on validation data...")
    iso_tune = iso_detector.tune_threshold_on_validation(X_val, y_val, metric="f1")
    print(f"    Selected threshold: {iso_tune['selected_threshold']:.5f} (Val F1: {iso_tune['best_validation_metric_value']:.4f})")

    # Evaluate Isolation Forest on Test Set
    iso_scores = iso_detector.score_samples(X_test)
    iso_preds = iso_detector.predict(X_test)
    iso_metrics = compute_security_metrics(
        y_true=y_test_arr,
        y_pred=iso_preds,
        y_scores=iso_scores,
        model_name="IsolationForest_Unsupervised",
        operational_threshold=iso_detector.operational_threshold,
    )

    # Save Isolation Forest
    iso_model_path = m_dir / "isolation_forest.joblib"
    iso_detector.save(iso_model_path)
    print(f"[+] Saved Isolation Forest model to: {iso_model_path}")

    # 3. Train Supervised XGBoost
    print("\n[*] Training XGBoost Classifier with scale_pos_weight & early stopping on Val PR-AUC...")
    xgb_classifier = XGBoostThreatClassifier(
        n_estimators=150,
        max_depth=4,
        learning_rate=0.08,
        scale_pos_weight="auto",
        random_state=42,
        n_jobs=-1,
    )
    xgb_classifier.fit(X_train, y_train, X_val=X_val, y_val=y_val, early_stopping_rounds=15)
    print(f"    Computed scale_pos_weight: {xgb_classifier.scale_pos_weight:.2f}")
    if xgb_classifier.best_iteration is not None:
        print(f"    Early stopping best iteration: {xgb_classifier.best_iteration}")

    print("[*] Tuning XGBoost probability threshold on validation data...")
    xgb_tune = xgb_classifier.tune_threshold_on_validation(X_val, y_val, metric="f1")
    print(f"    Selected threshold: {xgb_tune['selected_threshold']:.3f} (Val F1: {xgb_tune['best_validation_metric_value']:.4f})")

    # Evaluate XGBoost on Test Set
    xgb_probs = xgb_classifier.predict_proba(X_test)
    xgb_preds = xgb_classifier.predict(X_test)
    xgb_metrics = compute_security_metrics(
        y_true=y_test_arr,
        y_pred=xgb_preds,
        y_scores=xgb_probs,
        model_name="XGBoost_Supervised",
        operational_threshold=xgb_classifier.operational_threshold,
    )

    # Save XGBoost Model
    xgb_model_path = m_dir / "xgboost_threat_model.json"
    xgb_classifier.save(xgb_model_path)
    print(f"[+] Saved XGBoost model to: {xgb_model_path}")

    # 4. Generate Visualizations
    print("\n[*] Exporting ROC and PR curves to reports/figures/...")
    plot_evaluation_curves(y_test_arr, iso_scores, xgb_probs, fig_dir)
    print("[*] Exporting confusion matrices to reports/figures/confusion_matrices.png...")
    plot_confusion_matrices(
        iso_metrics["confusion_matrix"],
        xgb_metrics["confusion_matrix"],
        fig_dir / "confusion_matrices.png",
    )

    # 5. Compile and Export Summary JSON
    summary = {
        "split_summary": split_report,
        "isolation_forest": {
            "validation_tuning": iso_tune,
            "test_evaluation": iso_metrics,
        },
        "xgboost": {
            "validation_tuning": xgb_tune,
            "test_evaluation": xgb_metrics,
        },
    }

    summary_json_path = r_dir / "evaluation_summary.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[+] Exported evaluation metrics to: {summary_json_path}")

    return summary


def print_comparison_table(summary: dict[str, Any]) -> None:
    """Format and print an executive comparative metrics table to terminal."""
    iso_m = summary["isolation_forest"]["test_evaluation"]
    xgb_m = summary["xgboost"]["test_evaluation"]

    iso_cls = iso_m["classification_metrics"]
    xgb_cls = xgb_m["classification_metrics"]

    iso_rank = iso_m["ranking_metrics"]
    xgb_rank = xgb_m["ranking_metrics"]

    iso_ops = iso_m["soc_operational_metrics"]
    xgb_ops = xgb_m["soc_operational_metrics"]

    iso_cm = iso_m["confusion_matrix"]
    xgb_cm = xgb_m["confusion_matrix"]

    print("\n" + "=" * 80)
    print(" HELD-OUT TEST EVALUATION COMPARISON (3,000 Events, 110 Threats) ".center(80))
    print("=" * 80)
    print(f"{'Metric':<32} | {'Isolation Forest':<20} | {'XGBoost':<20}")
    print("-" * 80)
    print(f"{'Learning Paradigm':<32} | {'Unsupervised (Normal)':<20} | {'Supervised (Weighted)':<20}")
    print(f"{'Accuracy':<32} | {iso_cls['accuracy']:<20.4f} | {xgb_cls['accuracy']:<20.4f}")
    print(f"{'Balanced Accuracy':<32} | {iso_cls['balanced_accuracy']:<20.4f} | {xgb_cls['balanced_accuracy']:<20.4f}")
    print(f"{'Precision (Threats)':<32} | {iso_cls['precision']:<20.4f} | {xgb_cls['precision']:<20.4f}")
    print(f"{'Recall (Threats)':<32} | {iso_cls['recall']:<20.4f} | {xgb_cls['recall']:<20.4f}")
    print(f"{'F1-Score (Threats)':<32} | {iso_cls['f1_score']:<20.4f} | {xgb_cls['f1_score']:<20.4f}")
    print(f"{'Specificity (Normal)':<32} | {iso_cls['specificity']:<20.4f} | {xgb_cls['specificity']:<20.4f}")
    print(f"{'False Positive Rate (FPR)':<32} | {iso_cls['false_positive_rate']:<20.4f} | {xgb_cls['false_positive_rate']:<20.4f}")
    print("-" * 80)
    print(f"{'ROC-AUC':<32} | {iso_rank['roc_auc']:<20.4f} | {xgb_rank['roc_auc']:<20.4f}")
    print(f"{'PR-AUC (Average Precision)':<32} | {iso_rank['pr_auc']:<20.4f} | {xgb_rank['pr_auc']:<20.4f}")
    print(f"{'Random PR Baseline':<32} | {iso_ops['random_baseline_precision']:<20.4f} | {xgb_ops['random_baseline_precision']:<20.4f}")
    print("-" * 80)
    p1_iso = iso_ops["precision_at_1pct"]
    p1_xgb = xgb_ops["precision_at_1pct"]
    print(f"{'Precision@1% (Top 30 Alerts)':<32} | {p1_iso['precision']:<20.4f} | {p1_xgb['precision']:<20.4f}")
    print(f"{'Lift@1% over Random':<32} | {p1_iso['lift_over_random']:<20.1f}x | {p1_xgb['lift_over_random']:<20.1f}x")
    p5_iso = iso_ops["precision_at_5pct"]
    p5_xgb = xgb_ops["precision_at_5pct"]
    print(f"{'Precision@5% (Top 150 Alerts)':<32} | {p5_iso['precision']:<20.4f} | {p5_xgb['precision']:<20.4f}")
    print(f"{'Lift@5% over Random':<32} | {p5_iso['lift_over_random']:<20.1f}x | {p5_xgb['lift_over_random']:<20.1f}x")
    print("-" * 80)
    print(f"{'True Positives (TP)':<32} | {iso_cm['true_positives']:<20} | {xgb_cm['true_positives']:<20}")
    print(f"{'False Positives (FP)':<32} | {iso_cm['false_positives']:<20} | {xgb_cm['false_positives']:<20}")
    print(f"{'True Negatives (TN)':<32} | {iso_cm['true_negatives']:<20} | {xgb_cm['true_negatives']:<20}")
    print(f"{'False Negatives (FN)':<32} | {iso_cm['false_negatives']:<20} | {xgb_cm['false_negatives']:<20}")
    print("=" * 80 + "\n")


def main() -> None:
    """CLI runner for model training and evaluation."""
    parser = argparse.ArgumentParser(description="Train and evaluate threat detection models.")
    parser.add_argument("--features", type=str, default="data/processed/features.csv")
    parser.add_argument("--targets", type=str, default="data/processed/targets.csv")
    parser.add_argument("--models-dir", type=str, default="models")
    parser.add_argument("--reports-dir", type=str, default="reports")
    args = parser.parse_args()

    summary = run_training_and_evaluation(
        features_path=args.features,
        targets_path=args.targets,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
    )
    print_comparison_table(summary)


if __name__ == "__main__":
    main()
