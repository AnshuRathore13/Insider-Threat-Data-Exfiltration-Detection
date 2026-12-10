"""Visualization Utilities for SHAP Explainability and Security Cost Evaluation.

Generates clean, non-interactive Matplotlib/SHAP visualizations for:
1. Global Feature Importance (mean |SHAP| bar plot).
2. Global SHAP Beeswarm Summary (feature value magnitude vs. risk contribution).
3. Local Per-Alert SHAP Driver Breakdown (horizontal waterfall-style attribution).
4. Multi-Budget Precision@K and Recall@K Analyst Triage Curves.
5. Threshold vs. Expected Security Cost Curve (F1-optimal vs. Cost-optimal).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap


def plot_shap_global_importance(
    global_summary: dict[str, Any],
    output_path: str | Path,
    title: str = "Global Feature Importance (Mean |SHAP|)",
    top_n: int = 15,
) -> None:
    """Plot horizontal bar chart of top-N features by mean absolute SHAP value."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    features = global_summary.get("all_features", [])[:top_n]
    if not features:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "No SHAP features available", ha="center", va="center")
        plt.savefig(out)
        plt.close(fig)
        return

    # Reverse so top feature appears at the top of horizontal bar chart
    features_rev = list(reversed(features))
    names = [f["feature"] for f in features_rev]
    vals = [f["mean_abs_shap"] for f in features_rev]
    shares = [f.get("importance_share_pct", 0.0) for f in features_rev]

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, max(5, 0.42 * len(names))), dpi=150)

    bars = ax.barh(names, vals, color="#1f77b4", edgecolor="#124e78", alpha=0.9)
    max_val = max(vals) if vals else 1.0
    for bar, share in zip(bars, shares):
        w = bar.get_width()
        ax.text(
            w + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.3f} ({share:.1f}%)",
            va="center",
            fontsize=8.5,
            color="#222222",
        )

    ax.set_xlim(0, max_val * 1.24 if max_val > 0 else 1.0)
    ax.set_xlabel("Mean |SHAP Value| (Impact on Model Risk Output)", fontsize=10)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_shap_beeswarm(
    shap_values: np.ndarray,
    features_df: pd.DataFrame,
    output_path: str | Path,
    title: str = "SHAP Summary Beeswarm (Threat Risk Attribution)",
    max_display: int = 15,
) -> None:
    """Render and save a SHAP beeswarm summary plot."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 7), dpi=150)
    shap.summary_plot(
        shap_values,
        features_df,
        max_display=max_display,
        show=False,
    )
    plt.title(title, fontsize=12, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(out, bbox_inches="tight")
    plt.close("all")


def plot_local_shap_waterfall(
    instance_explanation: dict[str, Any],
    output_path: Optional[str | Path] = None,
    title: Optional[str] = None,
    top_k: int = 10,
) -> Optional[plt.Figure]:
    """Render a local per-alert SHAP driver attribution bar chart.

    Returns the Matplotlib Figure if output_path is None (for Streamlit integration),
    or saves to disk and closes the figure if output_path is given.
    """
    feat_names = instance_explanation.get("feature_names", [])
    shap_vals = instance_explanation.get("all_shap_values", [])
    feat_vals = instance_explanation.get("feature_values", [])

    if not feat_names or not shap_vals:
        drivers = instance_explanation.get("top_drivers", [])[:top_k]
        records = [
            (f"{d['feature']} = {d['feature_value']:.3g}", d["shap_value"])
            for d in drivers
        ]
    else:
        paired = [
            (f"{fn} = {fv:.3g}", float(sv), abs(float(sv)))
            for fn, fv, sv in zip(feat_names, feat_vals, shap_vals)
        ]
        paired.sort(key=lambda x: x[2], reverse=True)
        records = [(label, sv) for label, sv, _ in paired[:top_k]]

    records_rev = list(reversed(records))
    labels = [r[0] for r in records_rev]
    values = [r[1] for r in records_rev]
    colors = ["#d62728" if v > 0 else "#1f77b4" for v in values]

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(9.5, max(4.5, 0.45 * len(labels))), dpi=150)
    bars = ax.barh(labels, values, color=colors, alpha=0.88)
    ax.axvline(0.0, color="#333333", linewidth=1.0, linestyle="--")

    max_abs = max((abs(v) for v in values), default=1.0)
    if max_abs == 0:
        max_abs = 1.0
    for bar, val in zip(bars, values):
        offset = max_abs * 0.025 if val >= 0 else -max_abs * 0.025
        ha = "left" if val >= 0 else "right"
        ax.text(
            val + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.3f}",
            va="center",
            ha=ha,
            fontsize=8.5,
            color="#222222",
        )

    ax.set_xlim(-max_abs * 1.28, max_abs * 1.28)
    ax.set_xlabel("SHAP Contribution (+ Increases Threat Risk | - Reduces Risk)", fontsize=9.5)
    score_val = instance_explanation.get("score", 0.0)
    score_lbl = instance_explanation.get("score_label", "score")
    default_title = f"Local Alert Attribution ({score_lbl} = {score_val:.4f})"
    ax.set_title(title or default_title, fontsize=11.5, fontweight="bold", pad=10)
    plt.tight_layout()

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        return None
    return fig


def plot_precision_at_k_curve(
    curves_by_model: dict[str, list[dict[str, Any]]],
    baseline_prevalence: float,
    output_path: str | Path,
) -> None:
    """Plot multi-budget Precision@K and Recall@K curves across SOC review budgets."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)

    palette = {
        "XGBoost": "#2ca02c",
        "Dual-Layer Ensemble": "#9467bd",
        "Isolation Forest": "#1f77b4",
    }

    # Panel 1: Precision@K
    ax1 = axes[0]
    for model_label, curve in curves_by_model.items():
        budgets = [pt["budget_pct"] for pt in curve]
        precs = [pt["precision_at_k"] * 100.0 for pt in curve]
        ax1.plot(
            budgets,
            precs,
            marker="o",
            linewidth=2.2,
            label=model_label,
            color=palette.get(model_label),
        )
    ax1.axhline(
        y=baseline_prevalence * 100.0,
        color="#d62728",
        linestyle="--",
        linewidth=1.5,
        label=f"Random Triage ({baseline_prevalence:.2%})",
    )
    ax1.set_title("Precision@K Across SOC Alert Budgets", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Analyst Triage Budget (% of Events Reviewed)", fontsize=10)
    ax1.set_ylabel("Precision@K (% Confirmed Threats)", fontsize=10)
    ax1.set_ylim(0, 105)
    ax1.legend(loc="upper right", frameon=True, fontsize=8.5)

    # Panel 2: Recall@K (Threats Intercepted)
    ax2 = axes[1]
    for model_label, curve in curves_by_model.items():
        budgets = [pt["budget_pct"] for pt in curve]
        recalls = [pt["recall_at_k"] * 100.0 for pt in curve]
        ax2.plot(
            budgets,
            recalls,
            marker="s",
            linewidth=2.2,
            label=model_label,
            color=palette.get(model_label),
        )
    # Random recall equals budget_pct
    if curves_by_model:
        first_curve = next(iter(curves_by_model.values()))
        b_pcts = [pt["budget_pct"] for pt in first_curve]
        ax2.plot(b_pcts, b_pcts, "r--", linewidth=1.5, label="Random Triage")

    ax2.set_title("Threat Capture Rate (Recall@K) by Budget", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Analyst Triage Budget (% of Events Reviewed)", fontsize=10)
    ax2.set_ylabel("Recall@K (% of Total Threats Caught)", fontsize=10)
    ax2.set_ylim(0, 105)
    ax2.legend(loc="lower right", frameon=True, fontsize=8.5)

    plt.suptitle(
        "SOC Operational Triage Trade-Off: Alert Quality vs. Attack Coverage",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_security_cost_curve(
    cost_curve: list[dict[str, Any]],
    f1_threshold: float,
    cost_opt_threshold: float,
    baseline_no_detection_cost: float,
    output_path: str | Path,
    model_name: str = "XGBoost",
) -> None:
    """Plot threshold vs. total expected security cost highlighting F1 vs. Cost-optimal points."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    thresholds = [pt["threshold"] for pt in cost_curve]
    total_costs = [pt["total_security_cost"] for pt in cost_curve]
    fp_costs = [pt["fp_triage_cost"] for pt in cost_curve]
    fn_costs = [pt["fn_breach_cost"] for pt in cost_curve]

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)

    ax.plot(thresholds, total_costs, color="#111111", linewidth=2.4, label="Total Security Cost")
    ax.plot(thresholds, fn_costs, color="#d62728", linewidth=1.6, linestyle="-.", label="FN Breach Exposure Cost")
    ax.plot(thresholds, fp_costs, color="#1f77b4", linewidth=1.6, linestyle=":", label="FP Analyst Triage Cost")

    ax.axhline(
        y=baseline_no_detection_cost,
        color="#7f7f7f",
        linestyle="--",
        linewidth=1.3,
        label=f"No-Detection Baseline (${baseline_no_detection_cost:,.0f})",
    )
    ax.axvline(
        x=f1_threshold,
        color="#ff7f0e",
        linestyle="--",
        linewidth=1.8,
        label=f"F1-Optimal Threshold ({f1_threshold:.3f})",
    )
    ax.axvline(
        x=cost_opt_threshold,
        color="#2ca02c",
        linestyle="-",
        linewidth=2.0,
        label=f"Cost-Optimal Threshold ({cost_opt_threshold:.3f})",
    )

    ax.set_title(
        f"{model_name}: Expected Security Cost vs. Decision Threshold",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Classification Probability Threshold", fontsize=10)
    ax.set_ylabel("Expected Security Cost (USD)", fontsize=10)
    ax.legend(loc="upper left", frameon=True, fontsize=8.5)
    plt.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
