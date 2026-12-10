"""Backend Data, Scoring, Subgraph, and Triage Helpers for Phase 5 Streamlit Dashboard.

Keeps data loading, dual-model scoring, cost simulation, alert filtering,
TreeSHAP drilldown, and NetworkX user ego-graph construction decoupled from
Streamlit UI widgets so all logic can be unit-tested deterministically.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from src.data.split_data import load_and_split_data
from src.evaluation.cost_evaluation import (
    DualLayerEnsembleScorer,
    SecurityCostConfig,
    compute_security_cost,
    tune_cost_optimal_threshold,
)
from src.evaluation.metrics import compute_precision_at_k, compute_security_metrics
from src.models.explainability import ThreatExplainer
from src.models.isolation_forest_model import IsolationForestThreatDetector
from src.models.xgboost_model import XGBoostThreatClassifier


@dataclass
class DashboardContext:
    """Loaded models, explainers, validation bounds, and scored test telemetry."""

    X_test: pd.DataFrame
    y_test: np.ndarray
    scored_df: pd.DataFrame
    xgb_clf: XGBoostThreatClassifier
    iso_det: IsolationForestThreatDetector
    ensemble_scorer: DualLayerEnsembleScorer
    xgb_explainer: ThreatExplainer
    iso_explainer: ThreatExplainer
    default_thresholds: dict[str, dict[str, float]]


def load_dashboard_context(
    features_path: str = "data/processed/features.csv",
    targets_path: str = "data/processed/targets.csv",
    clean_logs_path: str = "data/processed/clean_access_logs.csv",
    xgb_model_path: str = "models/xgboost_threat_model.json",
    iso_model_path: str = "models/isolation_forest.joblib",
    xgb_ensemble_weight: float = 0.80,
) -> DashboardContext:
    """Load chronological test partition, trained models, explainers, and telemetry."""
    (
        _,
        _,
        _,
        X_val,
        y_val,
        _,
        X_test,
        y_test,
        meta_test,
        _,
    ) = load_and_split_data(features_path, targets_path)

    xgb_clf = XGBoostThreatClassifier.load(xgb_model_path)
    iso_det = IsolationForestThreatDetector.load(iso_model_path)

    # Validation calibration (never fit bounds on test data)
    xgb_val_probs = xgb_clf.predict_proba(X_val)
    iso_val_scores = iso_det.score_samples(X_val)

    ensemble = DualLayerEnsembleScorer(xgb_weight=xgb_ensemble_weight)
    ensemble.fit_normalizer(iso_val_scores)
    ens_val_scores = ensemble.score(xgb_val_probs, iso_val_scores)

    # Held-out test scores
    xgb_test_probs = xgb_clf.predict_proba(X_test)
    iso_test_scores = iso_det.score_samples(X_test)
    iso_test_norm = ensemble.normalize_iso_scores(iso_test_scores)
    ens_test_scores = ensemble.score(xgb_test_probs, iso_test_scores)

    # Default validation-tuned cost-optimal thresholds
    default_cost_cfg = SecurityCostConfig()
    y_val_arr = y_val.values
    xgb_cost_thresh = float(
        tune_cost_optimal_threshold(y_val_arr, xgb_val_probs, default_cost_cfg)["selected_threshold"]
    )
    iso_cost_thresh = float(
        tune_cost_optimal_threshold(y_val_arr, iso_val_scores, default_cost_cfg)["selected_threshold"]
    )
    ens_cost_thresh = float(
        tune_cost_optimal_threshold(y_val_arr, ens_val_scores, default_cost_cfg)["selected_threshold"]
    )

    # Join full raw event attributes from clean_access_logs.csv by event_id
    scored_df = meta_test.copy().reset_index(drop=True)
    clean_path = Path(clean_logs_path)
    if clean_path.exists():
        clean_df = pd.read_csv(clean_path)
        join_cols = [
            col
            for col in ("event_id", "department", "file_id", "action", "bytes_transferred", "destination_type", "is_sensitive")
            if col in clean_df.columns
        ]
        if "event_id" in join_cols and "event_id" in scored_df.columns:
            scored_df = scored_df.merge(
                clean_df[join_cols].drop_duplicates(subset=["event_id"]),
                on="event_id",
                how="left",
            )

    scored_df["row_index"] = np.arange(len(scored_df), dtype=int)
    scored_df["xgb_probability"] = xgb_test_probs.astype(float)
    scored_df["iso_anomaly_score"] = iso_test_scores.astype(float)
    scored_df["iso_normalized_score"] = iso_test_norm.astype(float)
    scored_df["ensemble_score"] = ens_test_scores.astype(float)
    if "bytes_transferred" in scored_df.columns:
        scored_df["mb_transferred"] = scored_df["bytes_transferred"].astype(float) / (1024.0 * 1024.0)

    default_thresholds = {
        "XGBoost (Supervised)": {
            "f1_optimal": float(xgb_clf.operational_threshold),
            "cost_optimal": xgb_cost_thresh,
            "min": 0.01,
            "max": 0.99,
        },
        "Dual-Layer Ensemble": {
            "f1_optimal": float(xgb_clf.operational_threshold * xgb_ensemble_weight + 0.5 * (1.0 - xgb_ensemble_weight)),
            "cost_optimal": ens_cost_thresh,
            "min": 0.01,
            "max": 0.99,
        },
        "Isolation Forest (Unsupervised)": {
            "f1_optimal": float(iso_det.operational_threshold or 0.53472),
            "cost_optimal": iso_cost_thresh,
            "min": float(np.floor(np.min(iso_test_scores) * 100) / 100),
            "max": float(np.ceil(np.max(iso_test_scores) * 100) / 100),
        },
    }

    return DashboardContext(
        X_test=X_test,
        y_test=y_test.values.astype(int),
        scored_df=scored_df,
        xgb_clf=xgb_clf,
        iso_det=iso_det,
        ensemble_scorer=ensemble,
        xgb_explainer=ThreatExplainer(xgb_clf),
        iso_explainer=ThreatExplainer(iso_det),
        default_thresholds=default_thresholds,
    )


def get_score_column(engine_name: str) -> str:
    """Map UI engine selector name to DataFrame score column."""
    mapping = {
        "XGBoost (Supervised)": "xgb_probability",
        "Dual-Layer Ensemble": "ensemble_score",
        "Isolation Forest (Unsupervised)": "iso_anomaly_score",
    }
    if engine_name not in mapping:
        raise ValueError(f"Unknown engine_name: {engine_name}")
    return mapping[engine_name]


def filter_and_rank_alerts(
    scored_df: pd.DataFrame,
    score_col: str,
    threshold: float,
    departments: Optional[list[str]] = None,
    destinations: Optional[list[str]] = None,
    min_score: Optional[float] = None,
    alerts_only: bool = False,
    search_query: str = "",
) -> pd.DataFrame:
    """Filter telemetry rows and sort descending by active threat score."""
    df = scored_df.copy()
    df["active_score"] = df[score_col].astype(float)
    df["alert_triggered"] = (df["active_score"] >= float(threshold)).astype(int)

    if departments and "department" in df.columns:
        df = df[df["department"].isin(departments)]
    if destinations and "destination_type" in df.columns:
        df = df[df["destination_type"].isin(destinations)]
    if min_score is not None:
        df = df[df["active_score"] >= float(min_score)]
    if alerts_only:
        df = df[df["alert_triggered"] == 1]

    q = search_query.strip().lower()
    if q:
        mask = pd.Series(False, index=df.index)
        for col in ("event_id", "user_id", "file_id", "department", "destination_type"):
            if col in df.columns:
                mask = mask | df[col].astype(str).str.lower().str.contains(q, regex=False)
        df = df[mask]

    return df.sort_values(by="active_score", ascending=False, kind="mergesort").reset_index(drop=True)


def compute_live_kpis(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    budget_ratio: float,
    cost_config: SecurityCostConfig,
) -> dict[str, Any]:
    """Compute live operational, security cost, and Precision@K KPIs for a threshold."""
    preds = (np.asarray(scores, dtype=float) >= float(threshold)).astype(int)
    sec_metrics = compute_security_metrics(
        y_true=y_true,
        y_pred=preds,
        y_scores=scores,
        operational_threshold=threshold,
        analyst_budget_ratio=budget_ratio,
    )
    cost_res = compute_security_cost(y_true=y_true, y_pred=preds, cost_config=cost_config)
    p_at_k, k_count, baseline_prev = compute_precision_at_k(
        y_true=y_true,
        y_scores=scores,
        ratio=budget_ratio,
    )
    ranked_idx = np.argsort(-np.asarray(scores, dtype=float), kind="mergesort")[:k_count]
    total_threats = int(np.sum(y_true == 1))
    tp_at_k = int(np.sum(np.asarray(y_true, dtype=int)[ranked_idx] == 1))
    recall_at_k = float(tp_at_k / total_threats) if total_threats > 0 else 0.0

    return {
        "alerts_triggered": int(np.sum(preds == 1)),
        "total_events": int(len(y_true)),
        "security_metrics": sec_metrics,
        "cost_metrics": cost_res,
        "precision_at_budget": {
            "budget_ratio": float(budget_ratio),
            "k": int(k_count),
            "tp_at_k": tp_at_k,
            "precision": float(p_at_k),
            "recall_at_k": recall_at_k,
            "lift": float(p_at_k / baseline_prev) if baseline_prev > 0 else 0.0,
        },
    }


def build_user_ego_graph(
    scored_df: pd.DataFrame,
    user_id: str,
    max_files: int = 35,
) -> nx.Graph:
    """Build a NetworkX User -> Files -> Destinations ego-network for SOC investigation."""
    G = nx.Graph()
    user_df = scored_df[scored_df["user_id"] == user_id].copy()
    if len(user_df) == 0:
        return G

    if "file_id" in user_df.columns and user_df["file_id"].nunique() > max_files:
        top_files = user_df["file_id"].value_counts().head(max_files).index
        user_df = user_df[user_df["file_id"].isin(top_files)]

    u_node = f"User:{user_id}"
    dept = str(user_df["department"].iloc[0]) if "department" in user_df.columns else "Unknown"
    G.add_node(u_node, node_type="user", label=user_id, dept=dept)

    for _, row in user_df.iterrows():
        f_id = str(row.get("file_id", "FILE-UNK"))
        d_type = str(row.get("destination_type", "unknown"))
        is_sens = int(row.get("is_sensitive", 0)) if not pd.isna(row.get("is_sensitive", 0)) else 0
        bytes_val = int(row.get("bytes_transferred", 0)) if not pd.isna(row.get("bytes_transferred", 0)) else 0
        risk_val = float(row.get("xgb_probability", 0.0))

        f_node = f"File:{f_id}"
        d_node = f"Dest:{d_type}"

        if not G.has_node(f_node):
            G.add_node(f_node, node_type="file", label=f_id, is_sensitive=is_sens, max_risk=risk_val)
        else:
            G.nodes[f_node]["max_risk"] = max(G.nodes[f_node].get("max_risk", 0.0), risk_val)

        if not G.has_node(d_node):
            G.add_node(d_node, node_type="destination", label=d_type)

        if G.has_edge(u_node, f_node):
            G[u_node][f_node]["weight"] += 1
            G[u_node][f_node]["bytes"] += bytes_val
            G[u_node][f_node]["max_risk"] = max(G[u_node][f_node]["max_risk"], risk_val)
        else:
            G.add_edge(u_node, f_node, weight=1, bytes=bytes_val, max_risk=risk_val)

        if G.has_edge(u_node, d_node):
            G[u_node][d_node]["weight"] += 1
        else:
            G.add_edge(u_node, d_node, weight=1)

    return G


def render_user_ego_graph_figure(G: nx.Graph, user_id: str) -> plt.Figure:
    """Render a NetworkX user ego-graph as a clean Matplotlib Figure for Streamlit."""
    if G.number_of_nodes() == 0:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.text(0.5, 0.5, f"No access events for {user_id}", ha="center", va="center")
        ax.axis("off")
        return fig

    fig, ax = plt.subplots(figsize=(10, 6.2), dpi=140)
    pos = nx.spring_layout(G, seed=42, k=0.65, iterations=50)

    node_colors: list[str] = []
    node_sizes: list[int] = []
    for _, data in G.nodes(data=True):
        ntype = data.get("node_type", "")
        if ntype == "user":
            node_colors.append("#1f77b4")
            node_sizes.append(620)
        elif ntype == "destination":
            node_colors.append("#2ca02c")
            node_sizes.append(480)
        elif ntype == "file":
            if data.get("is_sensitive", 0) == 1:
                node_colors.append("#d62728")
                node_sizes.append(240)
            else:
                node_colors.append("#ff7f0e")
                node_sizes.append(160)
        else:
            node_colors.append("#7f7f7f")
            node_sizes.append(120)

    edge_colors = [
        "#d62728" if data.get("max_risk", 0.0) >= 0.5 else "#666666"
        for _, _, data in G.edges(data=True)
    ]
    edge_widths = [
        1.8 if data.get("max_risk", 0.0) >= 0.5 else 0.9
        for _, _, data in G.edges(data=True)
    ]

    nx.draw_networkx_edges(G, pos, ax=ax, edge_color=edge_colors, width=edge_widths, alpha=0.55)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors, node_size=node_sizes, alpha=0.92)

    labels = {
        node: data.get("label", node)
        for node, data in G.nodes(data=True)
        if data.get("node_type") in ("user", "destination") or data.get("max_risk", 0.0) >= 0.5 or data.get("is_sensitive", 0) == 1
    }
    nx.draw_networkx_labels(G, pos, labels=labels, ax=ax, font_size=7.5)

    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="w", label="Target User", markerfacecolor="#1f77b4", markersize=10),
        plt.Line2D([0], [0], marker="o", color="w", label="Sensitive File", markerfacecolor="#d62728", markersize=9),
        plt.Line2D([0], [0], marker="o", color="w", label="Standard File", markerfacecolor="#ff7f0e", markersize=8),
        plt.Line2D([0], [0], marker="o", color="w", label="Destination Channel", markerfacecolor="#2ca02c", markersize=10),
    ]
    ax.legend(handles=legend_handles, loc="upper right", frameon=True, fontsize=8.5)
    ax.set_title(f"Entity Access Ego-Network: {user_id}", fontsize=12, fontweight="bold", pad=10)
    ax.axis("off")
    fig.tight_layout()
    return fig
