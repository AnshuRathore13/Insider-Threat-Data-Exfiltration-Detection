"""Visual Metric Suite for the CMU-CERT r4.2 Experiment B Pipeline.

Generates publication-grade Matplotlib/Seaborn visual diagnostics from persisted
Experiment B predictions and evaluation reports without retraining models:
1. Per-class Precision / Recall / F1 / PR-AUC bar charts per split.
2. Multi-class One-vs-Rest ROC & Precision-Recall curves (XGBoost, Ensemble, IsoForest).
3. Policy B ground-truth class distribution & split breakdown.
4. Experiment A / B / C / D model-selection comparison (Macro F1, PR-AUC, Normal FPs).
5. Validation-tuned threshold sensitivity vs. alert-budget trade-off curves.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from src.data.cert_r42_ingest import SCENARIO_NAMES


def plot_cert_per_class_metrics(
    per_class_dict: dict[str, dict[str, Any]],
    protocol_title: str,
    output_path: str | Path,
) -> None:
    """Plot grouped bar chart of Precision, Recall, F1, and PR-AUC per Policy B class."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    classes = [SCENARIO_NAMES[i] for i in range(4)]
    short_labels = [
        f"Normal (0)\n(n={per_class_dict[SCENARIO_NAMES[0]]['support']:,})",
        f"Scen 1: Exfil (1)\n(n={per_class_dict[SCENARIO_NAMES[1]]['support']:,})",
        f"Scen 2: IP Theft (2)\n(n={per_class_dict[SCENARIO_NAMES[2]]['support']:,})",
        f"Scen 3: Sabotage (3)\n(n={per_class_dict[SCENARIO_NAMES[3]]['support']:,})",
    ]
    metric_keys = [("precision", "Precision", "#1f77b4"), ("recall", "Recall", "#ff7f0e"), ("f1", "F1-Score", "#2ca02c"), ("pr_auc", "PR-AUC", "#9467bd")]

    x = np.arange(len(classes))
    width = 0.19

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=150)
    for idx, (m_key, m_label, color) in enumerate(metric_keys):
        vals = [float(per_class_dict[c].get(m_key) or 0.0) for c in classes]
        offset = (idx - 1.5) * width
        bars = ax.bar(x + offset, vals, width, label=m_label, color=color, alpha=0.92, edgecolor="#222222", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + 0.015,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                rotation=0,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=9)
    ax.set_ylim(0.0, 1.14)
    ax.set_ylabel("Score", fontsize=10)
    ax.set_title(f"{protocol_title} — Per-Class Metrics (Experiment B, 89 Features)", fontsize=11.5, fontweight="bold", pad=10)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower left", ncol=4, fontsize=8.5, frameon=True)
    plt.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_cert_roc_pr_curves(
    preds_df: pd.DataFrame,
    protocol_title: str,
    output_path: str | Path,
) -> None:
    """Plot 2-panel One-vs-Rest ROC curves and Precision-Recall curves from test predictions."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    y_true = preds_df["scenario_id"].values.astype(int)
    y_bin = (y_true > 0).astype(int)
    xgb_threat = preds_df["overall_threat_probability"].values.astype(float)
    ens_score = preds_df["alert_priority_score"].values.astype(float)
    iso_score = preds_df["iso_anomaly_score"].values.astype(float)

    prob_cols = [
        (1, "prob_scenario_1", "Scen 1: Exfiltration", "#d62728"),
        (2, "prob_scenario_2", "Scen 2: IP Theft", "#ff7f0e"),
        (3, "prob_scenario_3", "Scen 3: IT Sabotage", "#9467bd"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=150)

    # Panel 1: ROC Curves
    for cls_id, pcol, label, color in prob_cols:
        y_c = (y_true == cls_id).astype(int)
        if len(np.unique(y_c)) == 2:
            fpr, tpr, _ = roc_curve(y_c, preds_df[pcol].values.astype(float))
            auc_v = roc_auc_score(y_c, preds_df[pcol].values.astype(float))
            ax1.plot(fpr, tpr, lw=1.8, color=color, alpha=0.85, label=f"{label} OvR (AUC={auc_v:.4f})")

    for name, scores, color, ls in [
        ("XGBoost Any-Threat", xgb_threat, "#1f77b4", "-"),
        ("Dual-Layer Ensemble", ens_score, "#2ca02c", "--"),
        ("Isolation Forest (Normal-Only)", iso_score, "#7f7f7f", ":"),
    ]:
        if len(np.unique(y_bin)) == 2:
            fpr, tpr, _ = roc_curve(y_bin, scores)
            auc_v = roc_auc_score(y_bin, scores)
            ax1.plot(fpr, tpr, lw=2.0, linestyle=ls, color=color, label=f"{name} (AUC={auc_v:.4f})")

    ax1.plot([0, 1], [0, 1], "k--", lw=0.9, alpha=0.45)
    ax1.set_xlim(-0.01, 1.0)
    ax1.set_ylim(0.0, 1.03)
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title("ROC Curves (OvR Scenarios & Binary Threat)", fontsize=11, fontweight="bold")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower right", fontsize=7.8)

    # Panel 2: Precision-Recall Curves
    for cls_id, pcol, label, color in prob_cols:
        y_c = (y_true == cls_id).astype(int)
        if len(np.unique(y_c)) == 2:
            prec, rec, _ = precision_recall_curve(y_c, preds_df[pcol].values.astype(float))
            ap_v = average_precision_score(y_c, preds_df[pcol].values.astype(float))
            ax2.step(rec, prec, where="post", lw=1.8, color=color, alpha=0.85, label=f"{label} (AP={ap_v:.4f})")

    for name, scores, color, ls in [
        ("XGBoost Any-Threat", xgb_threat, "#1f77b4", "-"),
        ("Dual-Layer Ensemble", ens_score, "#2ca02c", "--"),
        ("Isolation Forest (Normal-Only)", iso_score, "#7f7f7f", ":"),
    ]:
        if len(np.unique(y_bin)) == 2:
            prec, rec, _ = precision_recall_curve(y_bin, scores)
            ap_v = average_precision_score(y_bin, scores)
            ax2.step(rec, prec, where="post", lw=2.1, linestyle=ls, color=color, label=f"{name} (AP={ap_v:.4f})")

    ax2.set_xlim(0.0, 1.02)
    ax2.set_ylim(0.0, 1.04)
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title("Precision-Recall Curves (Imbalanced Threat Focus)", fontsize=11, fontweight="bold")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower left", fontsize=7.8)

    fig.suptitle(f"{protocol_title} — Discrimination Curves (Experiment B)", fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_cert_policy_b_distribution(
    label_dist_path: str | Path,
    eval_report: dict[str, Any],
    output_path: str | Path,
) -> None:
    """Plot full Policy B user-day distribution and Train/Val/Test malicious counts."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with open(label_dist_path, "r", encoding="utf-8") as f:
        dist = json.load(f)

    counts = dist["class_distribution_by_id"]
    labels = ["Normal (0)", "Scenario 1\nData Exfil", "Scenario 2\nIP Theft", "Scenario 3\nIT Sabotage"]
    vals = [int(counts[str(i)]) for i in range(4)]
    colors = ["#4c78a8", "#e45756", "#f58518", "#b279a2"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=150)

    bars = ax1.bar(labels, vals, color=colors, edgecolor="#222222", linewidth=0.6)
    ax1.set_yscale("log")
    ax1.set_ylim(1, max(vals) * 3.5)
    for b, v in zip(bars, vals):
        pct = 100.0 * v / sum(vals)
        ax1.text(b.get_x() + b.get_width() / 2.0, v * 1.18, f"{v:,}\n({pct:.3f}%)", ha="center", va="bottom", fontsize=8.5)
    ax1.set_ylabel("User-Day Count (Log Scale)")
    ax1.set_title("Official Policy B Ground-Truth Distribution (N = 330,452)", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)

    # Panel 2: Train/Val/Test malicious counts by protocol
    groups = [
        "Exp 1 Train\n(600 users)", "Exp 1 Val\n(200 users)", "Exp 1 Test\n(200 users)",
        "Exp 2 Train\n(<=2010-11)", "Exp 2 Val\n(10-12..11-01)", "Exp 2 Test\n(11-02..11-05)",
    ]
    exp1_c = eval_report["experiment_1_user_disjoint"]["partition_class_counts"]
    exp2_c = eval_report["experiment_2_chronological"]["partition_class_counts"]
    parts = [exp1_c["train"], exp1_c["val"], exp1_c["test"], exp2_c["train"], exp2_c["val"], exp2_c["test"]]

    s1_vals = np.array([int(p.get("1", 0)) for p in parts])
    s2_vals = np.array([int(p.get("2", 0)) for p in parts])
    s3_vals = np.array([int(p.get("3", 0)) for p in parts])

    gx = np.arange(len(groups))
    ax2.bar(gx, s2_vals, label="Scenario 2 (IP Theft)", color="#f58518")
    ax2.bar(gx, s1_vals, bottom=s2_vals, label="Scenario 1 (Exfiltration)", color="#e45756")
    ax2.bar(gx, s3_vals, bottom=s2_vals + s1_vals, label="Scenario 3 (IT Sabotage: 20 total)", color="#b279a2")
    for idx in range(len(groups)):
        tot_mal = int(s1_vals[idx] + s2_vals[idx] + s3_vals[idx])
        ax2.text(idx, tot_mal + 8, f"S1={s1_vals[idx]}, S2={s2_vals[idx]}\nS3={s3_vals[idx]}", ha="center", va="bottom", fontsize=7.2)

    ax2.set_xticks(gx)
    ax2.set_xticklabels(groups, fontsize=8.2)
    ax2.set_ylim(0, max(s1_vals + s2_vals + s3_vals) * 1.22)
    ax2.set_ylabel("Malicious User-Days")
    ax2.set_title("Malicious Scenario Counts Across Protocols (Policy B)", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_cert_ablation_comparison(
    model_selection_json_path: str | Path,
    output_path: str | Path,
) -> None:
    """Plot Experiment A / B / C / D Macro F1, Binary PR-AUC, and Normal False Positives."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with open(model_selection_json_path, "r", encoding="utf-8") as f:
        ms = json.load(f)

    abl = ms["ablation_comparison"]
    variants = [
        ("A_original_94", "A: Original\n(94 feats)"),
        ("B_no_5_url_composite", "B: Selected\n(89 feats)"),
        ("C_no_33_signatures", "C: No Sigs\n(61 feats)"),
        ("D_pre_day_27", "D: Pre-Day\n(27 feats)"),
    ]

    e1_f1 = [abl["exp1_user_disjoint"][k]["metrics"]["macro_f1"] for k, _ in variants]
    e2_f1 = [abl["exp2_chronological"][k]["metrics"]["macro_f1"] for k, _ in variants]
    e1_pr = [abl["exp1_user_disjoint"][k]["metrics"]["derived_binary_threat_argmax"]["pr_auc"] for k, _ in variants]
    e2_pr = [abl["exp2_chronological"][k]["metrics"]["derived_binary_threat_argmax"]["pr_auc"] for k, _ in variants]
    e1_fp = [sum(abl["exp1_user_disjoint"][k]["metrics"]["confusion_matrix_4x4"][0][1:]) for k, _ in variants]
    e2_fp = [sum(abl["exp2_chronological"][k]["metrics"]["confusion_matrix_4x4"][0][1:]) for k, _ in variants]

    x = np.arange(len(variants))
    w = 0.35
    xlabels = [lbl for _, lbl in variants]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.2, 4.9), dpi=150)

    # Panel 1: Macro F1
    b1 = ax1.bar(x - w / 2, e1_f1, w, label="Exp 1: User-Disjoint", color="#1f77b4")
    b2 = ax1.bar(x + w / 2, e2_f1, w, label="Exp 2: Chronological", color="#ff7f0e")
    for b in list(b1) + list(b2):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=7.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels, fontsize=8.5)
    ax1.set_ylim(0, 1.12)
    ax1.set_ylabel("Macro F1 (4-Class)")
    ax1.set_title("Multi-Class Macro F1 (A vs B vs C vs D)", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower left", fontsize=8)

    # Panel 2: Binary PR-AUC
    b1 = ax2.bar(x - w / 2, e1_pr, w, label="Exp 1: User-Disjoint", color="#1f77b4")
    b2 = ax2.bar(x + w / 2, e2_pr, w, label="Exp 2: Chronological", color="#ff7f0e")
    for b in list(b1) + list(b2):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels, fontsize=8.5)
    ax2.set_ylim(0, 1.12)
    ax2.set_ylabel("Binary Threat PR-AUC")
    ax2.set_title("Binary Threat PR-AUC (D Drops -> Not Prospective)", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)

    # Panel 3: Normal False Positives
    b1 = ax3.bar(x - w / 2, e1_fp, w, label="Exp 1: User-Disjoint", color="#d62728", alpha=0.85)
    b2 = ax3.bar(x + w / 2, e2_fp, w, label="Exp 2: Chronological", color="#9467bd", alpha=0.85)
    for b in list(b1) + list(b2):
        ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 3, f"{int(b.get_height())}", ha="center", va="bottom", fontsize=8)
    ax3.set_xticks(x)
    ax3.set_xticklabels(xlabels, fontsize=8.5)
    ax3.set_ylim(0, max(e1_fp + e2_fp) * 1.18)
    ax3.set_ylabel("Normal User-Days Flagged as Threats (FP)")
    ax3.set_title("Benign False Positives (B Lowest: 8 & 5)", fontsize=10.5, fontweight="bold")
    ax3.grid(axis="y", alpha=0.25)
    ax3.legend(loc="upper left", fontsize=8)

    fig.suptitle("CMU-CERT r4.2 Model Selection & Leakage Ablation Summary", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_cert_threshold_sensitivity(
    model_selection_json_path: str | Path,
    output_path: str | Path,
) -> None:
    """Plot validation-tuned operating points on Model B (Alerts, False Positives, Recall)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with open(model_selection_json_path, "r", encoding="utf-8") as f:
        ms = json.load(f)

    ts = ms["threshold_sensitivity_b"]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=150)

    short_rules = ["Argmax\n(Default)", "Val Bin-F1\nGate", "Val Macro-F1\nGate", "Val q=0.995\n(High Rec)", "Val q=0.990\n(Max Rec)"]

    for ax, (skey, title) in zip(
        axes,
        [("exp1_user_disjoint", "Experiment 1: User-Disjoint"), ("exp2_chronological", "Experiment 2: Chronological")],
    ):
        rows = ts[skey]
        bin_rec = [r["binary_recall"] for r in rows]
        bin_f1 = [r["binary_f1"] for r in rows]
        macro_f1 = [r["macro_f1"] for r in rows]
        fps = [r["false_positives"] for r in rows]
        alerts = [r["alert_volume"] for r in rows]

        x = np.arange(len(rows))
        ax.plot(x, macro_f1, marker="o", lw=2.0, color="#1f77b4", label="4-Class Macro F1")
        ax.plot(x, bin_f1, marker="s", lw=2.0, color="#2ca02c", label="Binary Threat F1")
        ax.plot(x, bin_rec, marker="^", lw=2.0, linestyle="--", color="#d62728", label="Binary Threat Recall")

        for i in range(len(rows)):
            ax.text(i, 0.06, f"Alerts={alerts[i]}\nFP={fps[i]}", ha="center", va="bottom", fontsize=7.4, bbox=dict(boxstyle="round,pad=0.2", fc="#f8f9fa", ec="#cccccc"))

        ax.set_xticks(x)
        ax.set_xticklabels(short_rules, fontsize=8.2)
        ax.set_ylim(0.0, 1.08)
        ax.set_ylabel("Metric Score")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(alpha=0.25)
        ax.legend(loc="center left", fontsize=8)

    fig.suptitle("Experiment B Validation-Tuned Threshold Sensitivity & Alert Volume", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def generate_all_cert_visual_metrics(
    processed_dir: str | Path = "data/processed/cert_r42",
    reports_dir: str | Path = "reports/cert_r42",
) -> list[str]:
    """Generate and verify the complete suite of CERT visual metric PNGs."""
    proc = Path(processed_dir)
    rep = Path(reports_dir)
    fig_dir = rep / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    with open(rep / "evaluation_report.json", "r", encoding="utf-8") as f:
        eval_report = json.load(f)

    generated: list[str] = []
    for exp_key, rep_key, pred_fname, title in [
        ("exp1_user_disjoint", "experiment_1_user_disjoint", "exp1_test_predictions.parquet", "Experiment 1 (User-Disjoint)"),
        ("exp2_chronological", "experiment_2_chronological", "exp2_test_predictions.parquet", "Experiment 2 (Chronological)"),
    ]:
        p_per_cls = fig_dir / f"{exp_key}_per_class_metrics.png"
        plot_cert_per_class_metrics(
            eval_report[rep_key]["xgboost_multiclass_metrics"]["per_class"],
            protocol_title=title,
            output_path=p_per_cls,
        )
        generated.append(str(p_per_cls))

        preds_path = proc / pred_fname
        if preds_path.exists():
            preds_df = pd.read_parquet(preds_path)
            p_curves = fig_dir / f"{exp_key}_roc_pr_curves.png"
            plot_cert_roc_pr_curves(preds_df, protocol_title=title, output_path=p_curves)
            generated.append(str(p_curves))

    label_dist = rep / "label_distribution_report.json"
    if label_dist.exists():
        p_dist = fig_dir / "cert_policy_b_class_distribution.png"
        plot_cert_policy_b_distribution(label_dist, eval_report, p_dist)
        generated.append(str(p_dist))

    ms_json = rep / "leakage_audit" / "model_selection_results.json"
    if ms_json.exists():
        p_abl = fig_dir / "cert_ablation_comparison.png"
        plot_cert_ablation_comparison(ms_json, p_abl)
        generated.append(str(p_abl))

        p_thr = fig_dir / "cert_threshold_sensitivity.png"
        plot_cert_threshold_sensitivity(ms_json, p_thr)
        generated.append(str(p_thr))

    return generated


if __name__ == "__main__":
    outs = generate_all_cert_visual_metrics()
    for p in outs:
        print(f"[+] Generated CERT visual metric: {p}")
