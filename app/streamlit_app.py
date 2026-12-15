"""Interactive Streamlit SOC Analyst Investigation Dashboard (Phase 5).

Run from repository root:
    streamlit run app/streamlit_app.py

Features:
1. Ranked SOC Alert Triage Queue with live filtering, scoring engine selection,
   F1 vs. Cost-Optimal threshold simulation, and analyst disposition logging.
2. Live per-alert TreeSHAP attribution (XGBoost & Isolation Forest) with
   plain-English risk narratives and waterfall attribution plots.
3. User Behavioral Timeline & NetworkX Ego-Graph Explorer for lateral movement audit.
4. Security Cost Economics, Multi-Budget Precision@K, and Global SHAP Diagnostics.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

# Ensure repository root is importable when launched via `streamlit run app/streamlit_app.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from app.cert_dashboard_data import (
    CERTDashboardContext,
    fetch_underlying_cert_events,
    filter_and_rank_cert_user_days,
    load_cert_dashboard_context,
)
from app.dashboard_data import (
    DashboardContext,
    build_user_ego_graph,
    compute_live_kpis,
    filter_and_rank_alerts,
    get_score_column,
    load_dashboard_context,
    render_user_ego_graph_figure,
)
from src.data.cert_r42_ingest import SCENARIO_NAMES
from src.evaluation.cost_evaluation import SecurityCostConfig
from src.evaluation.metrics import compute_precision_at_k
from src.visualization.shap_plots import plot_local_shap_waterfall


st.set_page_config(
    page_title="Insider Threat SOC Triage Console",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading trained threat models, TreeSHAP explainers, and telemetry...")
def get_cached_context() -> DashboardContext:
    """Load and cache models, explainers, and held-out chronological test telemetry."""
    return load_dashboard_context()


@st.cache_resource(show_spinner="Loading CMU-CERT r4.2 user-day predictions and multi-class TreeSHAP...")
def get_cached_cert_context(protocol_key: str) -> CERTDashboardContext:
    """Load and cache CERT r4.2 protocol predictions, X_test features, and multi-class explainer."""
    return load_cert_dashboard_context(protocol_key=protocol_key)


def _init_session_state() -> None:
    if "triage_decisions" not in st.session_state:
        # Maps event_id -> {"status": str, "analyst_note": str}
        st.session_state["triage_decisions"] = {}


def _render_sidebar(ctx: DashboardContext) -> dict[str, Any]:
    """Render SOC sidebar controls and return active configuration."""
    st.sidebar.title("🛡️ SOC Control Panel")

    engine = st.sidebar.selectbox(
        "Detection Scoring Engine",
        options=[
            "XGBoost (Supervised)",
            "Dual-Layer Ensemble",
            "Isolation Forest (Unsupervised)",
        ],
        index=0,
        help="Switch between supervised pattern recognition, unsupervised novelty scoring, or their blended ensemble.",
    )

    thresh_info = ctx.default_thresholds[engine]
    policy_mode = st.sidebar.radio(
        "Decision Threshold Policy",
        options=["Cost-Optimal (Val-Tuned)", "F1-Optimal (Val-Tuned)", "Custom Threshold"],
        index=0,
    )

    if policy_mode == "Cost-Optimal (Val-Tuned)":
        active_threshold = thresh_info["cost_optimal"]
        st.sidebar.caption(f"Locked Cost-Optimal Cutoff: `{active_threshold:.4f}`")
    elif policy_mode == "F1-Optimal (Val-Tuned)":
        active_threshold = thresh_info["f1_optimal"]
        st.sidebar.caption(f"Locked F1-Optimal Cutoff: `{active_threshold:.4f}`")
    else:
        active_threshold = st.sidebar.slider(
            "Custom Alert Cutoff",
            min_value=float(thresh_info["min"]),
            max_value=float(thresh_info["max"]),
            value=float(np.clip(thresh_info["cost_optimal"], thresh_info["min"], thresh_info["max"])),
            step=0.01,
        )

    budget_pct = st.sidebar.slider(
        "Tier-1 Triage Budget (Top % Events)",
        min_value=0.5,
        max_value=15.0,
        value=3.0,
        step=0.5,
        help="Simulates finite SOC daily review capacity for Precision@K and Recall@K.",
    )

    st.sidebar.divider()
    st.sidebar.subheader("Telemetry Filters")

    all_depts = sorted(ctx.scored_df["department"].dropna().unique().tolist()) if "department" in ctx.scored_df.columns else []
    selected_depts = st.sidebar.multiselect("Departments", options=all_depts, default=all_depts)

    all_dests = sorted(ctx.scored_df["destination_type"].dropna().unique().tolist()) if "destination_type" in ctx.scored_df.columns else []
    selected_dests = st.sidebar.multiselect("Destination Channels", options=all_dests, default=all_dests)

    alerts_only = st.sidebar.checkbox("Show Triggered Alerts Only", value=True)
    search_query = st.sidebar.text_input("Search Event / User / File ID", placeholder="e.g. USR-0047 or EVT-00017700")

    st.sidebar.divider()
    st.sidebar.subheader("Security Cost Simulator (USD)")
    fp_cost = st.sidebar.number_input("FP Analyst Triage Cost ($)", min_value=0.0, value=50.0, step=10.0)
    tp_cost = st.sidebar.number_input("TP Incident Response Cost ($)", min_value=0.0, value=150.0, step=25.0)
    fn_cost = st.sidebar.number_input("FN Missed Breach Cost ($)", min_value=0.0, value=15000.0, step=1000.0)

    show_eval_overlay = st.sidebar.checkbox(
        "Audit Overlay: Show Synthetic Ground Truth",
        value=False,
        help="Evaluation-only mode displaying synthetic benchmark labels (`is_anomaly`) for retrospective audit.",
    )

    return {
        "engine": engine,
        "score_col": get_score_column(engine),
        "threshold": float(active_threshold),
        "budget_ratio": float(budget_pct / 100.0),
        "departments": selected_depts,
        "destinations": selected_dests,
        "alerts_only": alerts_only,
        "search_query": search_query,
        "cost_config": SecurityCostConfig(
            fp_triage_cost=float(fp_cost),
            tp_response_cost=float(tp_cost),
            fn_breach_cost=float(fn_cost),
        ),
        "show_eval_overlay": show_eval_overlay,
    }


def _render_triage_queue_tab(
    ctx: DashboardContext,
    cfg: dict[str, Any],
    filtered_df: pd.DataFrame,
    kpis: dict[str, Any],
) -> None:
    st.subheader("Ranked SOC Alert Triage Queue (Held-Out Chronological Telemetry)")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Alerts Triggered",
        f"{kpis['alerts_triggered']:,}",
        f"{(kpis['alerts_triggered'] / max(1, kpis['total_events'])):.1%} of {kpis['total_events']:,} events",
    )

    cost_bd = kpis["cost_metrics"]["cost_breakdown"]
    c2.metric(
        "Expected Security Cost",
        f"${cost_bd['total_security_cost']:,.0f}",
        f"-{cost_bd['cost_reduction_pct']:.1f}% vs. no detection",
    )
    c3.metric(
        "Net Breach Risk Savings",
        f"${cost_bd['net_savings']:,.0f}",
        f"Baseline exposure: ${cost_bd['baseline_no_detection_cost']:,.0f}",
    )

    p_k = kpis["precision_at_budget"]
    if cfg["show_eval_overlay"]:
        c4.metric(
            f"Precision@{p_k['budget_ratio']:.1%} (Top {p_k['k']})",
            f"{p_k['precision']:.1%}",
            f"{p_k['lift']:.1f}x lift | Recall@K: {p_k['recall_at_k']:.1%}",
        )
    else:
        c4.metric(
            "Tier-1 Budget Queue",
            f"Top {p_k['k']} Alerts",
            f"{p_k['budget_ratio']:.1%} daily review capacity",
        )

    # Attach live session triage status
    triage_map: dict[str, dict[str, str]] = st.session_state["triage_decisions"]
    display_df = filtered_df.copy()
    display_df["triage_status"] = display_df["event_id"].map(
        lambda eid: triage_map.get(str(eid), {}).get("status", "New")
    )

    cols = [
        "event_id",
        "timestamp",
        "user_id",
        "department",
        "file_id",
        "action",
        "destination_type",
        "mb_transferred",
        "is_sensitive",
        "active_score",
        "xgb_probability",
        "iso_anomaly_score",
        "triage_status",
    ]
    if cfg["show_eval_overlay"]:
        cols.extend(["is_anomaly", "anomaly_scenario"])

    available_cols = [c for c in cols if c in display_df.columns]
    st.caption(f"Showing **{len(display_df):,}** matching events sorted by `{cfg['engine']}` risk score.")

    st.dataframe(
        display_df[available_cols].head(500),
        width="stretch",
        hide_index=True,
        column_config={
            "active_score": st.column_config.ProgressColumn(
                "Active Risk Score",
                min_value=0.0,
                max_value=1.0,
                format="%.4f",
            ),
            "xgb_probability": st.column_config.NumberColumn("XGB Prob", format="%.4f"),
            "iso_anomaly_score": st.column_config.NumberColumn("IsoForest Score", format="%.4f"),
            "mb_transferred": st.column_config.NumberColumn("Size (MB)", format="%.2f"),
        },
    )

    # Analyst Disposition Action Bar
    if len(display_df) > 0:
        with st.expander("Record Analyst Triage Disposition", expanded=False):
            col_a, col_b, col_c = st.columns([2, 2, 3])
            target_eid = col_a.selectbox(
                "Select Event ID",
                options=display_df["event_id"].head(200).tolist(),
                key="disposition_eid",
            )
            current_entry = triage_map.get(str(target_eid), {"status": "New", "analyst_note": ""})
            statuses = ["New", "Investigating", "Escalated Incident", "Benign / False Positive"]
            new_status = col_b.selectbox(
                "Disposition",
                options=statuses,
                index=statuses.index(current_entry["status"]) if current_entry["status"] in statuses else 0,
            )
            note = col_c.text_input("Analyst Investigation Note", value=current_entry["analyst_note"])

            b_col1, b_col2 = st.columns([1, 4])
            if b_col1.button("Save Disposition", type="primary"):
                st.session_state["triage_decisions"][str(target_eid)] = {
                    "status": new_status,
                    "analyst_note": note,
                }
                st.success(f"Saved disposition '{new_status}' for {target_eid}.")
                st.rerun()

            csv_bytes = display_df[available_cols].head(500).to_csv(index=False).encode("utf-8")
            b_col2.download_button(
                "Export Filtered Queue (CSV)",
                data=csv_bytes,
                file_name="soc_triage_queue.csv",
                mime="text/csv",
            )


def _render_shap_drilldown_tab(
    ctx: DashboardContext,
    cfg: dict[str, Any],
    filtered_df: pd.DataFrame,
) -> None:
    st.subheader("Single-Alert Drilldown & Live TreeSHAP Attribution")

    pool_df = filtered_df if len(filtered_df) > 0 else ctx.scored_df.sort_values(by=cfg["score_col"], ascending=False)
    event_options = pool_df["event_id"].head(250).tolist()
    selected_eid = st.selectbox("Select Event to Explain", options=event_options, index=0)

    event_row = pool_df[pool_df["event_id"] == selected_eid].iloc[0]
    row_idx = int(event_row["row_index"])
    X_row = ctx.X_test.iloc[[row_idx]]

    # Header telemetry summary
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("XGBoost Threat Prob", f"{event_row['xgb_probability']:.4f}")
    m2.metric("Isolation Forest Score", f"{event_row['iso_anomaly_score']:.4f}")
    m3.metric("Ensemble Score", f"{event_row['ensemble_score']:.4f}")
    mb_val = event_row.get("mb_transferred", 0.0)
    m4.metric("Transfer Volume", f"{mb_val:.2f} MB")

    detail_cols = st.columns(5)
    detail_cols[0].write(f"**User:** `{event_row.get('user_id', 'N/A')}`")
    detail_cols[1].write(f"**Dept:** `{event_row.get('department', 'N/A')}`")
    detail_cols[2].write(f"**File:** `{event_row.get('file_id', 'N/A')}`")
    detail_cols[3].write(f"**Action:** `{event_row.get('action', 'N/A')}`")
    detail_cols[4].write(f"**Dest:** `{event_row.get('destination_type', 'N/A')}`")

    if cfg["show_eval_overlay"]:
        st.info(
            f"Audit Overlay — Ground Truth: `is_anomaly={int(event_row['is_anomaly'])}` | "
            f"Scenario: `{event_row.get('anomaly_scenario', 'N/A')}` | Timestamp: `{event_row.get('timestamp', '')}`"
        )

    st.divider()
    explainer_choice = st.radio(
        "Model Explainer Target",
        options=["XGBoost (Log-Odds TreeSHAP)", "Isolation Forest (Path-Length Deficit TreeSHAP)"],
        horizontal=True,
    )
    active_explainer = (
        ctx.xgb_explainer if explainer_choice.startswith("XGBoost") else ctx.iso_explainer
    )

    local_exp = active_explainer.explain_instance(X_row, top_k=10)

    left_col, right_col = st.columns([1.35, 1.0])
    with left_col:
        fig = plot_local_shap_waterfall(
            local_exp,
            output_path=None,
            title=f"TreeSHAP Attribution: {selected_eid} ({event_row.get('user_id', '')})",
            top_k=10,
        )
        if fig is not None:
            st.pyplot(fig, width="stretch")
            plt.close(fig)

    with right_col:
        st.markdown("**SOC Analyst Risk Narrative (Top Drivers)**")
        for idx, reason in enumerate(local_exp["narrative_reasons"][:6], start=1):
            st.markdown(f"{idx}. {reason}")

        st.markdown("**Historical Behavioral & Graph Context**")
        context_features = [
            "user_prior_event_count",
            "user_prior_distinct_files",
            "user_bytes_deviation",
            "user_unusual_hour_ratio",
            "graph_user_degree",
            "graph_user_sensitive_ratio",
            "graph_user_access_diversity",
        ]
        ctx_rows = [
            {"Feature": f, "Value": float(X_row[f].iloc[0])}
            for f in context_features
            if f in X_row.columns
        ]
        st.dataframe(pd.DataFrame(ctx_rows), width="stretch", hide_index=True)


def _render_user_graph_tab(ctx: DashboardContext, filtered_df: pd.DataFrame) -> None:
    st.subheader("User Behavioral Timeline & Bipartite Access Ego-Network")

    # Default to highest-risk user in active view
    ranked_users = (
        filtered_df["user_id"].tolist()
        if len(filtered_df) > 0
        else ctx.scored_df.sort_values(by="xgb_probability", ascending=False)["user_id"].tolist()
    )
    all_users = sorted(ctx.scored_df["user_id"].dropna().unique().tolist())
    default_user = ranked_users[0] if ranked_users else all_users[0]
    selected_user = st.selectbox(
        "Inspect Entity (`user_id`)",
        options=all_users,
        index=all_users.index(default_user) if default_user in all_users else 0,
    )

    user_df = ctx.scored_df[ctx.scored_df["user_id"] == selected_user].sort_values("timestamp").copy()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Test Window Events", f"{len(user_df):,}")
    k2.metric("Distinct Files Accessed", f"{user_df['file_id'].nunique() if 'file_id' in user_df.columns else 0}")
    k3.metric("Peak XGBoost Risk", f"{user_df['xgb_probability'].max():.4f}")
    k4.metric(
        "Total Volume (MB)",
        f"{user_df['mb_transferred'].sum():.1f} MB" if "mb_transferred" in user_df.columns else "N/A",
    )

    col_left, col_right = st.columns([1.15, 1.0])
    with col_left:
        st.markdown("**Chronological Risk Trajectory**")
        ts_df = user_df.copy()
        ts_df["timestamp_dt"] = pd.to_datetime(ts_df["timestamp"])
        fig, ax = plt.subplots(figsize=(8, 4.2), dpi=130)
        ax.plot(ts_df["timestamp_dt"], ts_df["xgb_probability"], marker="o", markersize=4, color="#2ca02c", label="XGBoost Prob")
        ax.plot(ts_df["timestamp_dt"], ts_df["iso_normalized_score"], marker="x", markersize=4, alpha=0.75, color="#1f77b4", label="IsoForest (Norm)")
        ax.set_ylabel("Risk Score")
        ax.set_xlabel("Timestamp")
        ax.set_ylim(-0.03, 1.05)
        ax.legend(loc="upper left", fontsize=8.5)
        fig.autofmt_xdate()
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with col_right:
        st.markdown("**User -> File -> Destination Ego-Graph**")
        G = build_user_ego_graph(ctx.scored_df, selected_user)
        ego_fig = render_user_ego_graph_figure(G, selected_user)
        st.pyplot(ego_fig, width="stretch")
        plt.close(ego_fig)

    st.markdown(f"**Audit Log History for `{selected_user}`**")
    audit_cols = [
        c
        for c in (
            "event_id",
            "timestamp",
            "file_id",
            "action",
            "destination_type",
            "mb_transferred",
            "is_sensitive",
            "xgb_probability",
            "iso_anomaly_score",
        )
        if c in user_df.columns
    ]
    st.dataframe(user_df[audit_cols].sort_values("timestamp", ascending=False), width="stretch", hide_index=True)


def _render_analytics_tab(ctx: DashboardContext, cfg: dict[str, Any], kpis: dict[str, Any]) -> None:
    st.subheader("Model Evaluation, Security Economics & Global SHAP Diagnostics")

    # Live Confusion & Cost Summary under active sidebar parameters
    sec_m = kpis["security_metrics"]
    cm = sec_m["confusion_matrix"]
    cost_bd = kpis["cost_metrics"]["cost_breakdown"]

    st.markdown(
        f"**Active Operating Point:** `{cfg['engine']}` at threshold `{cfg['threshold']:.4f}` "
        f"(FP=\\${cfg['cost_config'].fp_triage_cost:.0f}, TP=\\${cfg['cost_config'].tp_response_cost:.0f}, "
        f"FN=\\${cfg['cost_config'].fn_breach_cost:,.0f})"
    )

    s1, s2, s3, s4, s5 = st.columns(5)
    s1.metric("True Positives (TP)", f"{cm['true_positives']}")
    s2.metric("False Positives (FP)", f"{cm['false_positives']}")
    s3.metric("False Negatives (FN)", f"{cm['false_negatives']}")
    s4.metric("Total Security Cost", f"${cost_bd['total_security_cost']:,.0f}")
    s5.metric("PR-AUC / ROC-AUC", f"{sec_m['ranking_metrics']['pr_auc']:.3f} / {sec_m['ranking_metrics']['roc_auc']:.3f}")

    st.divider()
    fig_dir = REPO_ROOT / "reports" / "figures"

    gallery_sections = [
        (
            "Global TreeSHAP Explainability",
            [
                ("shap_global_importance.png", "XGBoost Global Mean |TreeSHAP|"),
                ("shap_summary_beeswarm.png", "XGBoost SHAP Summary Beeswarm"),
            ],
        ),
        (
            "SOC Triage Capacity & Security Cost Optimization",
            [
                ("precision_at_k_curve.png", "Multi-Budget Precision@K & Recall@K"),
                ("security_cost_curve.png", "Expected Security Cost vs. Threshold"),
            ],
        ),
        (
            "Detection Curves & Unsupervised Topology",
            [
                ("pr_curves.png", "Precision-Recall Curves"),
                ("roc_curves.png", "ROC Curves"),
                ("confusion_matrices.png", "Held-Out Test Confusion Matrices"),
                ("shap_isolation_forest_importance.png", "Isolation Forest Global SHAP Drivers"),
            ],
        ),
    ]

    for section_title, items in gallery_sections:
        st.markdown(f"### {section_title}")
        cols = st.columns(2)
        for idx, (fname, caption) in enumerate(items):
            img_path = fig_dir / fname
            target_col = cols[idx % 2]
            if img_path.exists():
                target_col.image(str(img_path), caption=caption, width="stretch")
            else:
                target_col.warning(f"Missing figure: `{img_path}`")


def _render_cert_dashboard() -> None:
    """Render the CMU-CERT r4.2 4-Class Real-Data SOC Investigation Console."""
    protocol_label = st.sidebar.radio(
        "Evaluation Protocol",
        options=[
            "Experiment 1: User-Disjoint Split",
            "Experiment 2: Chronological Split",
        ],
        index=0,
    )
    protocol_key = (
        "exp1_user_disjoint"
        if protocol_label.startswith("Experiment 1")
        else "exp2_chronological"
    )

    cert_preds_path = REPO_ROOT / "data" / "processed" / "cert_r42" / (
        "exp1_test_predictions.parquet" if protocol_key == "exp1_user_disjoint" else "exp2_test_predictions.parquet"
    )
    if not cert_preds_path.exists():
        st.error(
            f"CERT r4.2 evaluation artifacts not found at `{cert_preds_path}`. "
            "Run `python -m src.data.cert_r42_ingest`, `python -m src.features.cert_r42_features`, "
            "and `python -m src.evaluation.cert_r42_evaluate` first."
        )
        return

    cctx = get_cached_cert_context(protocol_key)
    st.sidebar.divider()
    st.sidebar.subheader("CERT r4.2 Triage Controls")

    score_col = st.sidebar.selectbox(
        "Alert Ranking Score",
        options=["alert_priority_score", "overall_threat_probability", "iso_anomaly_score"],
        index=0,
    )
    class_options = [0, 1, 2, 3]
    selected_classes = st.sidebar.multiselect(
        "Predicted Class Filter",
        options=class_options,
        default=[1, 2, 3],
        format_func=lambda c: f"{c}: {SCENARIO_NAMES[c]}",
    )
    fu_options = sorted(cctx.preds_df["functional_unit"].dropna().unique().tolist())
    selected_fus = st.sidebar.multiselect("Functional Unit (Prior-Month LDAP)", options=fu_options, default=fu_options)
    min_score = st.sidebar.slider("Minimum Score Cutoff", min_value=0.0, max_value=1.0, value=0.0, step=0.05)
    search_q = st.sidebar.text_input("Search User / Date / Dept / Role", placeholder="e.g. MYD0978 or 2010-12-15")
    budget_pct = st.sidebar.slider("Precision@K Review Budget (%)", min_value=0.25, max_value=5.0, value=1.0, step=0.25)
    show_gt_overlay = st.sidebar.checkbox(
        "Audit Overlay: Official Policy B Ground Truth",
        value=False,
        help="Displays official Policy B labels (`scenario_id`, `is_anomaly`) distinctly from predictions.",
    )

    st.title("CMU-CERT r4.2 — End-of-Day Insider-Threat Detection Console")
    st.caption(
        f"{cctx.protocol_label} • Primary Model: Experiment B (89 Selected Behavioral, Prior-Month LDAP & "
        "Past-Only NetworkX Graph Features) • Same-Day Triage (Not Prospective Prediction)"
    )

    filtered = filter_and_rank_cert_user_days(
        cctx.preds_df,
        sort_col=score_col,
        predicted_classes=selected_classes if selected_classes else class_options,
        functional_units=selected_fus,
        min_score=min_score,
        search_query=search_q,
    )

    tab1, tab2, tab3 = st.tabs([
        "📋 User-Day Alert Triage",
        "🔍 Class-Specific SHAP & Raw Event Drilldown",
        "📊 4-Class Metrics, Confusion Matrix & Global SHAP",
    ])

    with tab1:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Test User-Days", f"{len(cctx.preds_df):,}")
        pred_threats = int((cctx.preds_df["predicted_class_id"] > 0).sum())
        k2.metric("Predicted Threat Days", f"{pred_threats:,}", f"{pred_threats / max(1, len(cctx.preds_df)):.2%} of test")
        k3.metric("Filtered Queue Size", f"{len(filtered):,}")

        if show_gt_overlay:
            y_bin = cctx.preds_df["is_anomaly"].values.astype(int)
            p_k, k_cnt, prev = compute_precision_at_k(y_bin, cctx.preds_df[score_col].values, ratio=budget_pct / 100.0)
            k4.metric(
                f"Policy B Precision@{budget_pct:.2f}% (Top {k_cnt})",
                f"{p_k:.1%}",
                f"{(p_k / prev) if prev > 0 else 0.0:.1f}x lift",
            )
        else:
            k4.metric("Top Priority Cutoff", f"{budget_pct:.2f}%", "Enable audit overlay for Policy B Precision@K")

        disp_cols = [
            "user_id",
            "date",
            "department",
            "functional_unit",
            "role",
            "predicted_class_id",
            "predicted_scenario_name",
            "prob_normal",
            "prob_scenario_1",
            "prob_scenario_2",
            "prob_scenario_3",
            "overall_threat_probability",
            "iso_anomaly_score",
            "alert_priority_score",
        ]
        if show_gt_overlay:
            disp_cols.extend(["scenario_id", "is_anomaly", "is_masquerade_victim_day"])

        avail_cols = [c for c in disp_cols if c in filtered.columns]
        st.dataframe(
            filtered[avail_cols].head(500),
            width="stretch",
            hide_index=True,
            column_config={
                "overall_threat_probability": st.column_config.ProgressColumn("P(Any Threat)", min_value=0.0, max_value=1.0, format="%.4f"),
                "alert_priority_score": st.column_config.ProgressColumn("Priority Score", min_value=0.0, max_value=1.0, format="%.4f"),
                "prob_normal": st.column_config.NumberColumn("P(Normal)", format="%.4f"),
                "prob_scenario_1": st.column_config.NumberColumn("P(Scen 1)", format="%.4f"),
                "prob_scenario_2": st.column_config.NumberColumn("P(Scen 2)", format="%.4f"),
                "prob_scenario_3": st.column_config.NumberColumn("P(Scen 3)", format="%.4f"),
                "iso_anomaly_score": st.column_config.NumberColumn("IsoForest", format="%.4f"),
            },
        )

    with tab2:
        pool = filtered if len(filtered) > 0 else cctx.preds_df.sort_values(score_col, ascending=False)
        options = [f"{r.user_id} | {r.date} | {r.predicted_scenario_name}" for r in pool.head(250).itertuples()]
        selected_label = st.selectbox("Select User-Day to Explain", options=options, index=0)
        sel_pos = options.index(selected_label)
        row = pool.iloc[sel_pos]
        r_idx = int(row["row_index"])

        p1, p2, p3, p4, p5 = st.columns(5)
        p1.metric("Predicted Scenario", f"Class {int(row['predicted_class_id'])}", str(row["predicted_scenario_name"]))
        p2.metric("P(Any Threat)", f"{float(row['overall_threat_probability']):.4f}")
        p3.metric("IsoForest Score", f"{float(row['iso_anomaly_score']):.4f}")
        p4.metric("Alert Priority", f"{float(row['alert_priority_score']):.4f}")
        p5.metric("P(S1 / S2 / S3)", f"{float(row['prob_scenario_1']):.2f} / {float(row['prob_scenario_2']):.2f} / {float(row['prob_scenario_3']):.2f}")

        st.write(
            f"**Prior-Month LDAP Context:** User `{row['user_id']}` | Date `{row['date']}` | "
            f"Dept: `{row.get('department', 'Unknown')}` | Functional Unit: `{row.get('functional_unit', 'Unknown')}` | "
            f"Role: `{row.get('role', 'Unknown')}`"
        )
        if show_gt_overlay:
            st.info(
                f"Official Policy B Ground Truth: `scenario_id={int(row['scenario_id'])}` (`is_anomaly={int(row['is_anomaly'])}`) | "
                f"Answer Events on Day: `{int(row.get('answer_event_count', 0))}` | "
                f"Masquerade Victim Flag: `{int(row.get('is_masquerade_victim_day', 0))}`"
            )

        explain_choice = st.radio(
            "Explain Log-Odds Toward Class",
            options=[
                "Predicted Scenario",
                "Scenario 1 - Data Exfiltration",
                "Scenario 2 - Intellectual Property Theft",
                "Scenario 3 - IT Sabotage",
                "Normal",
            ],
            horizontal=True,
        )
        target_cls = None if explain_choice == "Predicted Scenario" else {
            "Normal": 0,
            "Scenario 1 - Data Exfiltration": 1,
            "Scenario 2 - Intellectual Property Theft": 2,
            "Scenario 3 - IT Sabotage": 3,
        }[explain_choice]

        local_exp = cctx.explainer.explain_user_day(cctx.X_test.iloc[[r_idx]], target_class_id=target_cls, top_k=10)
        col_l, col_r = st.columns([1.3, 1.0])
        with col_l:
            fig = plot_local_shap_waterfall(
                {
                    "feature_names": local_exp["feature_names"],
                    "all_shap_values": local_exp["all_shap_values"],
                    "feature_values": local_exp["feature_values"],
                    "score": local_exp["probabilities"][local_exp["explained_scenario_name"]],
                    "score_label": f"P({local_exp['explained_scenario_name']})",
                },
                output_path=None,
                title=f"Class-Specific TreeSHAP: {row['user_id']} ({row['date']}) -> {local_exp['explained_scenario_name']}",
                top_k=10,
            )
            if fig is not None:
                st.pyplot(fig, width="stretch")
                plt.close(fig)
        with col_r:
            st.markdown(f"**Why Assigned / Scored for `{local_exp['explained_scenario_name']}`**")
            for idx, reason in enumerate(local_exp["narrative_reasons"][:8], start=1):
                st.markdown(f"{idx}. {reason}")

        st.divider()
        st.subheader("Underlying Raw Telemetry Event Drilldown")
        inc_http = st.checkbox("Include http.csv scan (streams ~14.5 GB on demand; takes ~10-20s)", value=False)
        if st.button("Load Raw Events for Selected User-Day"):
            with st.spinner(f"Streaming raw events for {row['user_id']} on {row['date']}..."):
                raw_events = fetch_underlying_cert_events(
                    user_id=str(row["user_id"]),
                    date_iso=str(row["date"]),
                    raw_dir=REPO_ROOT / "data" / "raw" / "r4.2" / "r4.2",
                    include_http=inc_http,
                )
            for mod_name, mod_df in raw_events.items():
                st.markdown(f"**{mod_name}.csv** ({len(mod_df)} rows shown)")
                if len(mod_df) > 0:
                    st.dataframe(mod_df, width="stretch", hide_index=True)

    with tab3:
        exp_key = "experiment_1_user_disjoint" if protocol_key == "exp1_user_disjoint" else "experiment_2_chronological"
        exp_res = cctx.eval_report[exp_key]
        xgb_m = exp_res["xgboost_multiclass_metrics"]
        iso_m = exp_res["isolation_forest_binary_metrics"]
        ens_m = exp_res["ensemble_binary_metrics"]

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Accuracy", f"{xgb_m['accuracy']:.2%}")
        m2.metric("Macro F1 (4-Class)", f"{xgb_m['macro_f1']:.4f}")
        m3.metric("Macro Recall", f"{xgb_m['macro_recall']:.4f}")
        m4.metric("Weighted F1", f"{xgb_m['weighted_f1']:.4f}")
        m5.metric("Multi-Class LogLoss", f"{xgb_m['multiclass_log_loss']:.5f}")
        m6.metric("Binary Threat PR-AUC", f"{xgb_m['derived_binary_threat_argmax']['pr_auc']:.4f}")

        st.info(
            "End-of-Day Detection Scope: Aggregates same-day (00:00:00–23:59:59) telemetry with past-only "
            "history. Default classification uses Standard Argmax; optional validation-tuned high-recall "
            f"quantile (q=0.995) operating point is archived below for broader SOC alert budgets."
        )
        if "optional_soc_high_recall_q995" in xgb_m:
            q995 = xgb_m["optional_soc_high_recall_q995"]
            st.caption(
                f"Optional High-Recall q=0.995 Budget: threshold={q995['threshold']:.4f} | "
                f"alerts={q995['alert_volume']} ({q995['alert_rate_pct']:.2f}%) | "
                f"precision={q995['precision']:.4f} | recall={q995['recall']:.4f} | F1={q995['f1']:.4f}"
            )

        st.warning(cctx.eval_report["scenario_3_statistical_limitation"])

        st.markdown("### 4-Class Confusion Matrix (Official Policy B Ground Truth)")
        cm_df = pd.DataFrame(
            xgb_m["confusion_matrix_4x4"],
            index=[f"Actual {c}: {SCENARIO_NAMES[c]}" for c in range(4)],
            columns=[f"Pred {c}" for c in range(4)],
        )
        st.dataframe(cm_df, width="stretch")

        st.markdown("### Per-Class Performance (Official Policy B)")
        per_cls_rows = list(xgb_m["per_class"].values())
        st.dataframe(pd.DataFrame(per_cls_rows), width="stretch", hide_index=True)

        st.markdown("### Model Comparison (Binary Threat Detection)")
        comp_df = pd.DataFrame([
            {
                "Model": "XGBoost (Derived Tuned Threshold)",
                "Precision": xgb_m["derived_binary_threat_tuned_threshold"]["precision"],
                "Recall": xgb_m["derived_binary_threat_tuned_threshold"]["recall"],
                "F1": xgb_m["derived_binary_threat_tuned_threshold"]["f1"],
                "ROC-AUC": xgb_m["derived_binary_threat_argmax"]["roc_auc"],
                "PR-AUC": xgb_m["derived_binary_threat_argmax"]["pr_auc"],
            },
            {
                "Model": f"Dual-Layer Ensemble (w={ens_m['xgb_weight']})",
                "Precision": ens_m["precision"],
                "Recall": ens_m["recall"],
                "F1": ens_m["f1"],
                "ROC-AUC": ens_m["roc_auc"],
                "PR-AUC": ens_m["pr_auc"],
            },
            {
                "Model": "Isolation Forest (Unsupervised Normal-Only)",
                "Precision": iso_m["precision"],
                "Recall": iso_m["recall"],
                "F1": iso_m["f1"],
                "ROC-AUC": iso_m["roc_auc"],
                "PR-AUC": iso_m["pr_auc"],
            },
        ])
        st.dataframe(comp_df, width="stretch", hide_index=True)

        st.markdown("### Exported Multi-Class Confusion Matrix, Precision@K & TreeSHAP Plots")
        cert_fig_dir = REPO_ROOT / "reports" / "cert_r42" / "figures"
        fig_items = [
            (f"{protocol_key}_confusion_matrix.png", "4-Class Confusion Matrix"),
            (f"{protocol_key}_precision_at_k.png", "Precision@K & Recall@K Comparison"),
            (f"{protocol_key}_shap_global.png", "Global Multi-Class TreeSHAP Importance"),
            (f"{protocol_key}_shap_scenario_1.png", "Scenario 1 (Data Exfiltration) SHAP Drivers"),
            (f"{protocol_key}_shap_scenario_2.png", "Scenario 2 (IP Theft) SHAP Drivers"),
            (f"{protocol_key}_shap_scenario_3.png", "Scenario 3 (IT Sabotage) SHAP Drivers"),
        ]
        cols = st.columns(2)
        for idx, (fname, caption) in enumerate(fig_items):
            p = cert_fig_dir / fname
            if p.exists():
                cols[idx % 2].image(str(p), caption=caption, width="stretch")


def _run_synthetic_dashboard() -> None:
    """Run the original Phase 5 synthetic telemetry SOC dashboard unchanged."""
    ctx = get_cached_context()
    cfg = _render_sidebar(ctx)

    st.title("🛡️ Insider Threat & Data Exfiltration — SOC Investigation Console")
    st.caption(
        "Chronological Held-Out Test Telemetry (3,000 Events) • Past-Only Behavioral & NetworkX Graph Features • "
        "Dual-Layer Isolation Forest + XGBoost + Exact TreeSHAP"
    )

    filtered_df = filter_and_rank_alerts(
        scored_df=ctx.scored_df,
        score_col=cfg["score_col"],
        threshold=cfg["threshold"],
        departments=cfg["departments"],
        destinations=cfg["destinations"],
        alerts_only=cfg["alerts_only"],
        search_query=cfg["search_query"],
    )

    active_scores = ctx.scored_df[cfg["score_col"]].values
    kpis = compute_live_kpis(
        y_true=ctx.y_test,
        scores=active_scores,
        threshold=cfg["threshold"],
        budget_ratio=cfg["budget_ratio"],
        cost_config=cfg["cost_config"],
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "📋 SOC Alert Triage Queue",
        "🔍 Alert Drilldown & Live SHAP",
        "🕸️ User Timeline & Access Graph",
        "📊 Cost Economics & Global Diagnostics",
    ])

    with tab1:
        _render_triage_queue_tab(ctx, cfg, filtered_df, kpis)
    with tab2:
        _render_shap_drilldown_tab(ctx, cfg, filtered_df)
    with tab3:
        _render_user_graph_tab(ctx, filtered_df)
    with tab4:
        _render_analytics_tab(ctx, cfg, kpis)


def main() -> None:
    _init_session_state()
    dataset_mode = st.sidebar.selectbox(
        "Dataset Pipeline",
        options=["Synthetic Telemetry (Benchmark)", "CMU-CERT r4.2 (Real 4-Class)"],
        index=0,
    )
    if dataset_mode.startswith("CMU-CERT"):
        _render_cert_dashboard()
    else:
        _run_synthetic_dashboard()


if __name__ == "__main__":
    main()
