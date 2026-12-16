"""Interactive Streamlit SOC Analyst Investigation Console for CMU-CERT r4.2.

Run from repository root:
    streamlit run app/streamlit_app.py

Features:
1. User-Day Alert Triage Queue for End-of-Day Insider-Threat Detection (Experiment B: 89 features).
2. Live Class-Specific 4-Class TreeSHAP Explanations & On-Demand Raw Telemetry Drilldown.
3. Full Multi-Class Evaluation Metrics, Confusion Matrices, ROC/PR Curves, Ablation & Threshold Visuals.
"""

from __future__ import annotations

from pathlib import Path
import sys

# Ensure repository root is importable when launched via `streamlit run app/streamlit_app.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from app.cert_dashboard_data import (
    CERTDashboardContext,
    fetch_underlying_cert_events,
    filter_and_rank_cert_user_days,
    load_cert_dashboard_context,
)
from src.data.cert_r42_ingest import SCENARIO_NAMES
from src.evaluation.metrics import compute_precision_at_k
from src.visualization.shap_plots import plot_local_shap_waterfall


st.set_page_config(
    page_title="CMU-CERT r4.2 SOC Triage Console",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading CMU-CERT r4.2 user-day predictions and multi-class TreeSHAP...")
def get_cached_cert_context(protocol_key: str) -> CERTDashboardContext:
    """Load and cache CERT r4.2 Experiment B predictions, X_test features, and multi-class explainer."""
    return load_cert_dashboard_context(protocol_key=protocol_key)


def _render_cert_dashboard() -> None:
    """Render the CMU-CERT r4.2 Experiment B 4-Class End-of-Day SOC Investigation Console."""
    st.sidebar.title("CERT r4.2 SOC Controls")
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
            "Run `git lfs pull` or execute `python -m src.data.cert_r42_ingest`, "
            "`python -m src.features.cert_r42_features`, and `python -m src.evaluation.cert_r42_evaluate`."
        )
        return

    cctx = get_cached_cert_context(protocol_key)
    st.sidebar.divider()
    st.sidebar.subheader("Triage Queue Filters")

    score_col = st.sidebar.selectbox(
        "Alert Ranking Score",
        options=["alert_priority_score", "overall_threat_probability", "iso_anomaly_score"],
        index=0,
        help="Keeps XGBoost threat probability, unsupervised Isolation Forest score, and blended priority distinct.",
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
        help="Displays official Policy B labels (`scenario_id`, `is_anomaly`) distinctly from model predictions.",
    )

    st.title("CMU-CERT r4.2 — End-of-Day Insider-Threat Detection Console")
    st.caption(
        f"{cctx.protocol_label} | Primary Model: Experiment B (89 Selected Behavioral, Prior-Month LDAP & "
        "Past-Only NetworkX Graph Features) | Same-Day Triage (Not Prospective Prediction)"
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
        "User-Day Alert Triage",
        "Class-Specific SHAP & Raw Event Drilldown",
        "4-Class Visual Metrics, Confusion Matrix & Global SHAP",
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
        raw_dir_path = REPO_ROOT / "data" / "raw" / "r4.2" / "r4.2"
        if not raw_dir_path.exists():
            st.caption("Raw CERT CSVs (`data/raw/r4.2/r4.2/`) are not present locally; on-demand event lookup requires the raw dataset.")
        elif st.button("Load Raw Events for Selected User-Day"):
            with st.spinner(f"Streaming raw events for {row['user_id']} on {row['date']}..."):
                raw_events = fetch_underlying_cert_events(
                    user_id=str(row["user_id"]),
                    date_iso=str(row["date"]),
                    raw_dir=raw_dir_path,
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
            "End-of-Day Detection Scope: Aggregates same-day (00:00:00-23:59:59) telemetry with past-only "
            "history. Default classification uses Standard Argmax; validation-tuned high-recall quantile (`q=0.995`) "
            "is provided as an optional SOC alert-budget configuration."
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
                "Model": "XGBoost (Standard Argmax)",
                "Precision": xgb_m["derived_binary_threat_argmax"]["precision"],
                "Recall": xgb_m["derived_binary_threat_argmax"]["recall"],
                "F1": xgb_m["derived_binary_threat_argmax"]["f1"],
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

        st.markdown("### Visual Metrics & Multi-Class TreeSHAP Gallery")
        cert_fig_dir = REPO_ROOT / "reports" / "cert_r42" / "figures"
        fig_items = [
            (f"{protocol_key}_per_class_metrics.png", "Per-Class Precision, Recall, F1 & PR-AUC"),
            (f"{protocol_key}_roc_pr_curves.png", "One-vs-Rest ROC & Precision-Recall Curves"),
            (f"{protocol_key}_confusion_matrix.png", "4-Class Confusion Matrix"),
            (f"{protocol_key}_precision_at_k.png", "Precision@K & Recall@K Triage Curve"),
            ("cert_policy_b_class_distribution.png", "Policy B Class Imbalance & Split Support"),
            ("cert_ablation_comparison.png", "Model Selection & Leakage Ablation Comparison (A/B/C/D)"),
            ("cert_threshold_sensitivity.png", "Validation-Tuned Threshold Sensitivity & Alert Volume"),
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


def main() -> None:
    _render_cert_dashboard()


if __name__ == "__main__":
    main()
