"""Backend Data, Live Multi-Class SHAP, LDAP Context, and Raw Event Drilldown for CERT r4.2 UI.

Keeps all CERT r4.2 data loading, protocol switching (Experiment 1 User-Disjoint vs.
Experiment 2 Chronological), alert ranking, multi-class TreeSHAP explanation, and
on-demand raw telemetry event lookup decoupled from Streamlit widgets.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import pyarrow.csv as pacsv
import pyarrow.compute as pc

from src.data.cert_r42_ingest import SCENARIO_NAMES
from src.evaluation.cert_r42_evaluate import split_chronological_cert, split_user_disjoint
from src.evaluation.metrics import compute_precision_at_k
from src.features.cert_r42_features import _previous_month_key, select_experiment_b_features
from src.models.cert_explainability import CERTMultiClassExplainer
from src.models.cert_multiclass_model import CERTMultiClassXGBoost


@dataclass
class CERTDashboardContext:
    """Loaded CERT r4.2 test predictions, features, explainer, and evaluation report."""

    protocol_key: str
    protocol_label: str
    preds_df: pd.DataFrame
    X_test: pd.DataFrame
    xgb_clf: CERTMultiClassXGBoost
    explainer: CERTMultiClassExplainer
    eval_report: dict[str, Any]


def _attach_prior_month_ldap_context(
    preds_df: pd.DataFrame,
    ldap_dir: str | Path = "data/raw/r4.2/r4.2/LDAP",
) -> pd.DataFrame:
    """Attach human-readable prior-month LDAP department, functional_unit, and role."""
    l_dir = Path(ldap_dir)
    if not l_dir.exists():
        out = preds_df.copy()
        out["department"] = "Unknown"
        out["functional_unit"] = "Unknown"
        out["role"] = "Unknown"
        return out

    files = sorted(l_dir.glob("*.csv"))
    snapshots: dict[str, pd.DataFrame] = {}
    for f in files:
        df_l = pd.read_csv(f, dtype=str)
        df_l["department_clean"] = df_l["department"].fillna(df_l["functional_unit"]).fillna("Executive_Unassigned")
        df_l["functional_unit_clean"] = df_l["functional_unit"].fillna("Executive_Unassigned")
        snapshots[f.stem] = df_l[["user_id", "role", "functional_unit_clean", "department_clean"]].drop_duplicates("user_id")

    avail = sorted(snapshots.keys())
    earliest = avail[0]
    months = preds_df["date"].astype(str).str.slice(0, 7)
    snap_map = {}
    for m in months.unique():
        pm = _previous_month_key(m)
        if pm in snapshots:
            snap_map[m] = pm
        else:
            earlier = [a for a in avail if a < m]
            snap_map[m] = earlier[-1] if earlier else earliest

    work = preds_df[["user_id", "date"]].copy()
    work["_orig_idx"] = preds_df.index
    work["snap_month"] = months.map(snap_map)

    parts = []
    for sm, grp in work.groupby("snap_month", sort=False):
        parts.append(grp.merge(snapshots[sm], on="user_id", how="left"))
    joined = pd.concat(parts, axis=0, ignore_index=True).set_index("_orig_idx").reindex(preds_df.index)

    out = preds_df.copy()
    out["department"] = joined["department_clean"].fillna("Unknown")
    out["functional_unit"] = joined["functional_unit_clean"].fillna("Unknown")
    out["role"] = joined["role"].fillna("Unknown")
    return out


def load_cert_dashboard_context(
    protocol_key: str = "exp1_user_disjoint",
    processed_dir: str = "data/processed/cert_r42",
    models_dir: str = "models/cert_r42",
    reports_dir: str = "reports/cert_r42",
    ldap_dir: str = "data/raw/r4.2/r4.2/LDAP",
) -> CERTDashboardContext:
    """Load CERT test predictions, matching X_test features, multi-class explainer, and metrics."""
    proc_path = Path(processed_dir)
    mod_path = Path(models_dir) / protocol_key
    rep_path = Path(reports_dir)

    if protocol_key == "exp1_user_disjoint":
        preds_file = proc_path / "exp1_test_predictions.parquet"
        protocol_label = "Experiment 1: User-Disjoint Split"
    elif protocol_key == "exp2_chronological":
        preds_file = proc_path / "exp2_test_predictions.parquet"
        protocol_label = "Experiment 2: Chronological Split"
    else:
        raise ValueError(f"Unknown protocol_key: {protocol_key}")

    preds_df = pd.read_parquet(preds_file)
    preds_df = _attach_prior_month_ldap_context(preds_df, ldap_dir=ldap_dir)

    raw_features_df = pd.read_parquet(proc_path / "features.parquet")
    targets_df = pd.read_parquet(proc_path / "targets.parquet")
    xgb_clf = CERTMultiClassXGBoost.load(mod_path / "xgboost_multiclass")

    features_selected = select_experiment_b_features(raw_features_df)
    if list(features_selected.columns) != list(xgb_clf.feature_names):
        features_selected = features_selected[xgb_clf.feature_names]

    if protocol_key == "exp1_user_disjoint":
        X_test = split_user_disjoint(features_selected, targets_df, random_state=42)["X_test"]
    else:
        X_test = split_chronological_cert(features_selected, targets_df)["X_test"]

    explainer = CERTMultiClassExplainer(xgb_clf)

    with open(rep_path / "evaluation_report.json", "r", encoding="utf-8") as f:
        eval_report = json.load(f)

    return CERTDashboardContext(
        protocol_key=protocol_key,
        protocol_label=protocol_label,
        preds_df=preds_df,
        X_test=X_test,
        xgb_clf=xgb_clf,
        explainer=explainer,
        eval_report=eval_report,
    )


def filter_and_rank_cert_user_days(
    preds_df: pd.DataFrame,
    sort_col: str = "alert_priority_score",
    predicted_classes: Optional[list[int]] = None,
    functional_units: Optional[list[str]] = None,
    min_score: float = 0.0,
    search_query: str = "",
) -> pd.DataFrame:
    """Filter CERT user-day predictions and sort descending by selected risk score."""
    df = preds_df.copy()
    if predicted_classes is not None:
        df = df[df["predicted_class_id"].isin(predicted_classes)]
    if functional_units and "functional_unit" in df.columns:
        df = df[df["functional_unit"].isin(functional_units)]
    df = df[df[sort_col].astype(float) >= float(min_score)]

    q = search_query.strip().lower()
    if q:
        mask = pd.Series(False, index=df.index)
        for col in ("user_id", "date", "department", "functional_unit", "role", "predicted_scenario_name"):
            if col in df.columns:
                mask = mask | df[col].astype(str).str.lower().str.contains(q, regex=False)
        df = df[mask]

    return df.sort_values(by=sort_col, ascending=False, kind="mergesort").reset_index(drop=True)


def fetch_underlying_cert_events(
    user_id: str,
    date_iso: str,
    raw_dir: str | Path = "data/raw/r4.2/r4.2",
    include_http: bool = False,
    max_rows_per_table: int = 100,
) -> dict[str, pd.DataFrame]:
    """Stream raw CERT CSVs on demand for a single (user_id, YYYY-MM-DD) without duplicating data."""
    r_dir = Path(raw_dir)
    yyyy, mm, dd = date_iso.split("-")
    date_prefix = f"{mm}/{dd}/{yyyy}"
    results: dict[str, pd.DataFrame] = {}

    tables = ["logon", "device", "file", "email"]
    if include_http:
        tables.append("http")

    for tbl in tables:
        fpath = r_dir / f"{tbl}.csv"
        if not fpath.exists():
            continue
        matched_batches: list[pd.DataFrame] = []
        reader = pacsv.open_csv(fpath, read_options=pacsv.ReadOptions(block_size=16 * 1024 * 1024))
        total_matched = 0
        for batch in reader:
            u_mask = pc.equal(batch.column("user"), user_id)
            d_mask = pc.starts_with(batch.column("date"), pattern=date_prefix)
            mask = pc.and_(u_mask, d_mask)
            filtered = batch.filter(mask)
            if filtered.num_rows > 0:
                df_f = filtered.to_pandas()
                if "content" in df_f.columns:
                    df_f["content"] = df_f["content"].astype(str).str.slice(0, 140)
                matched_batches.append(df_f)
                total_matched += len(df_f)
                if total_matched >= max_rows_per_table:
                    break
        if matched_batches:
            results[tbl] = pd.concat(matched_batches, ignore_index=True).head(max_rows_per_table)
        else:
            results[tbl] = pd.DataFrame()

    return results
