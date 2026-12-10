"""Unit and smoke tests for Phase 5 Streamlit SOC dashboard backend and UI."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app.dashboard_data import (
    build_user_ego_graph,
    compute_live_kpis,
    filter_and_rank_alerts,
    get_score_column,
    load_dashboard_context,
    render_user_ego_graph_figure,
)
from src.evaluation.cost_evaluation import SecurityCostConfig


def test_get_score_column_mapping() -> None:
    """Verify UI engine labels map cleanly to scored DataFrame columns."""
    assert get_score_column("XGBoost (Supervised)") == "xgb_probability"
    assert get_score_column("Dual-Layer Ensemble") == "ensemble_score"
    assert get_score_column("Isolation Forest (Unsupervised)") == "iso_anomaly_score"
    with pytest.raises(ValueError):
        get_score_column("UnknownModel")


def test_filter_and_rank_alerts_filtering_and_ordering() -> None:
    """Verify filtering by department, destination, alerts_only, search, and descending sort."""
    df = pd.DataFrame({
        "event_id": ["EVT-1", "EVT-2", "EVT-3", "EVT-4"],
        "user_id": ["USR-A", "USR-B", "USR-A", "USR-C"],
        "department": ["Engineering", "Finance", "Engineering", "Legal"],
        "destination_type": ["usb_drive", "cloud_drive", "internal_server", "usb_drive"],
        "file_id": ["F-1", "F-2", "F-3", "F-4"],
        "xgb_probability": [0.92, 0.45, 0.85, 0.12],
    })

    ranked = filter_and_rank_alerts(
        df,
        score_col="xgb_probability",
        threshold=0.50,
        departments=["Engineering"],
        alerts_only=True,
    )
    assert list(ranked["event_id"]) == ["EVT-1", "EVT-3"]
    assert ranked["active_score"].is_monotonic_decreasing

    searched = filter_and_rank_alerts(
        df,
        score_col="xgb_probability",
        threshold=0.50,
        alerts_only=False,
        search_query="usr-b",
    )
    assert list(searched["event_id"]) == ["EVT-2"]


def test_compute_live_kpis_consistency() -> None:
    """Verify live KPI calculation returns consistent alert counts, cost, and Precision@K."""
    y_true = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    scores = np.array([0.95, 0.85, 0.40, 0.20, 0.10, 0.05, 0.04, 0.03, 0.02, 0.01])
    cfg = SecurityCostConfig(fp_triage_cost=50.0, fn_breach_cost=10000.0, tp_response_cost=100.0)

    kpis = compute_live_kpis(y_true, scores, threshold=0.50, budget_ratio=0.20, cost_config=cfg)
    assert kpis["alerts_triggered"] == 2
    assert kpis["precision_at_budget"]["k"] == 2
    assert kpis["precision_at_budget"]["precision"] == pytest.approx(1.0)
    assert kpis["cost_metrics"]["cost_breakdown"]["total_security_cost"] == pytest.approx(200.0)


def test_user_ego_graph_construction_and_render() -> None:
    """Verify NetworkX user ego-graph captures user, files, and destinations and renders cleanly."""
    df = pd.DataFrame({
        "user_id": ["USR-001", "USR-001", "USR-002"],
        "department": ["Finance", "Finance", "Sales"],
        "file_id": ["FILE-A", "FILE-B", "FILE-C"],
        "destination_type": ["usb_drive", "internal_server", "cloud_drive"],
        "is_sensitive": [1, 0, 0],
        "bytes_transferred": [5_000_000, 1024, 2048],
        "xgb_probability": [0.95, 0.05, 0.02],
    })

    G = build_user_ego_graph(df, "USR-001")
    assert G.has_node("User:USR-001")
    assert G.has_node("File:FILE-A")
    assert G.has_node("Dest:usb_drive")
    assert not G.has_node("File:FILE-C")

    fig = render_user_ego_graph_figure(G, "USR-001")
    assert fig is not None
    plt.close(fig)

    empty_G = build_user_ego_graph(df, "USR-MISSING")
    assert empty_G.number_of_nodes() == 0
    empty_fig = render_user_ego_graph_figure(empty_G, "USR-MISSING")
    assert empty_fig is not None
    plt.close(empty_fig)


def test_dashboard_context_loads_and_app_smoke() -> None:
    """Integration test: load real Phase 3/4 context and run Streamlit AppTest cleanly."""
    ctx = load_dashboard_context()
    assert len(ctx.scored_df) == 3000
    assert "xgb_probability" in ctx.scored_df.columns
    assert "iso_anomaly_score" in ctx.scored_df.columns
    assert "ensemble_score" in ctx.scored_df.columns

    app_path = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=60)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 4
    assert len(at.metric) >= 4
