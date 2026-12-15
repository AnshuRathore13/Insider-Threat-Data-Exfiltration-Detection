"""User-Day Behavioral, Temporal, Past-Only LDAP, and Graph Feature Pipeline for CERT r4.2.

Transforms aggregated user-day telemetry and graph entity sets into a clean,
leakage-free feature matrix (`features.parquet`) aligned row-by-row with `targets.parquet`.

Strict Safeguards:
1. ZERO ANSWER-KEY ACCESS: Never reads `answers/` or `targets.parquet` during feature building.
2. ZERO FUTURE LDAP LEAKAGE: Joins each user-day `(user_id, YYYY-MM-DD)` to the
   strictly prior month's LDAP snapshot (`YYYY-MM - 1 month`), never future snapshots.
3. STRICTLY PAST-ONLY ROLLING HISTORY: User behavioral baselines and z-scores are
   shifted by 1 observation (`days < t`), with zero-variance safe fallbacks.
4. PSYCHOMETRIC EXCLUDED: `psychometric.csv` is excluded from the primary feature matrix.
5. PROHIBITED IDENTIFIERS ISOLATED: `user_id`, `date`, and target columns never enter `features.parquet`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.features.cert_r42_graph import GRAPH_FEATURE_COLUMNS, compute_cert_past_only_graph_features


PROHIBITED_FEATURE_COLUMNS: set[str] = {
    "user_id",
    "date",
    "is_anomaly",
    "scenario_id",
    "scenario_name",
    "answer_event_count",
    "is_masquerade_victim_day",
    "policy_b_plus_anomaly",
    "O",
    "C",
    "E",
    "A",
    "N",
}

EXPERIMENT_B_EXCLUDED_FEATURES: list[str] = [
    "http_job_site_count",
    "http_leak_site_count",
    "http_keylogger_site_count",
    "http_upload_site_count",
    "job_browse_plus_usb_flag",
]


def select_experiment_b_features(features_df: pd.DataFrame) -> pd.DataFrame:
    """Return the 89 Experiment B features in exact canonical column order."""
    excl = set(EXPERIMENT_B_EXCLUDED_FEATURES)
    kept_cols = [c for c in features_df.columns if c not in excl]
    if len(kept_cols) != 89:
        raise ValueError(
            f"Expected 89 Experiment B features after excluding {len(EXPERIMENT_B_EXCLUDED_FEATURES)} "
            f"indicators, got {len(kept_cols)}."
        )
    leaked = PROHIBITED_FEATURE_COLUMNS.intersection(kept_cols)
    if leaked:
        raise ValueError(f"Prohibited columns detected in Experiment B feature slice: {leaked}")
    return features_df[kept_cols].copy()

STANDARD_FUNCTIONAL_UNITS: list[str] = [
    "1 - Adminstration",
    "2 - ResearchAndEngineering",
    "3 - Manufacturing",
    "4 - Finance",
    "5 - SalesAndMarketing",
    "6 - PurchasingAndContracts",
    "Unknown_Executive",
]


def _previous_month_key(yyyy_mm: str) -> str:
    """Return the strictly preceding calendar month 'YYYY-MM'."""
    year, month = (int(x) for x in yyyy_mm.split("-"))
    if month == 1:
        return f"{year - 1:04d}-12"
    return f"{year:04d}-{month - 1:02d}"


def build_past_only_ldap_features(
    user_days_df: pd.DataFrame,
    ldap_dir: str | Path,
) -> pd.DataFrame:
    """Join strictly prior-month LDAP organizational attributes without future leakage.

    For a user-day in month `M`, reads snapshot `M - 1` (falling back to the earliest
    available snapshot before `M` only if `M - 1` is absent, never a snapshot > `M - 1`
    unless `M` equals the earliest snapshot itself).
    """
    l_dir = Path(ldap_dir)
    files = sorted(l_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No LDAP snapshots found in: {l_dir}")

    snapshots: dict[str, pd.DataFrame] = {}
    for f in files:
        month_key = f.stem  # e.g. '2009-12'
        df_l = pd.read_csv(f, dtype=str)
        df_l["department_clean"] = (
            df_l["department"]
            .fillna(df_l["functional_unit"])
            .fillna("Unknown_Executive")
        )
        df_l["functional_unit_clean"] = df_l["functional_unit"].fillna("Unknown_Executive")
        snapshots[month_key] = df_l[
            ["user_id", "role", "functional_unit_clean", "department_clean"]
        ].drop_duplicates(subset=["user_id"])

    available_months = sorted(snapshots.keys())
    earliest_month = available_months[0]

    months_series = user_days_df["date"].astype(str).str.slice(0, 7)
    prior_month_map: dict[str, str] = {}
    for m in months_series.unique():
        prev_m = _previous_month_key(m)
        if prev_m in snapshots:
            prior_month_map[m] = prev_m
        else:
            # Latest available snapshot strictly earlier than m, or earliest_month
            earlier = [am for am in available_months if am < m]
            prior_month_map[m] = earlier[-1] if earlier else earliest_month

    work = pd.DataFrame({
        "_orig_idx": user_days_df.index,
        "user_id": user_days_df["user_id"].astype(str),
        "snap_month": months_series.map(prior_month_map),
    })

    # Merge per snap_month while preserving original index alignment
    merged_parts: list[pd.DataFrame] = []
    for sm, grp in work.groupby("snap_month", sort=False):
        snap_df = snapshots[sm]
        m_grp = grp.merge(snap_df, on="user_id", how="left")
        merged_parts.append(m_grp)

    joined = pd.concat(merged_parts, axis=0, ignore_index=True).set_index("_orig_idx").reindex(user_days_df.index)

    is_known = joined["role"].notna().astype(int)
    role_s = joined["role"].fillna("Unknown")
    fu_s = joined["functional_unit_clean"].fillna("Unknown_Executive")

    out = pd.DataFrame(
        {
            "ldap_known_prior_month": is_known,
            "ldap_is_it_admin": (role_s == "ITAdmin").astype(int),
            "ldap_is_executive": role_s.isin(["President", "VicePresident", "Director"]).astype(int),
            "ldap_is_manager_or_sup": role_s.str.contains("Manager|Supervisor|Chief", regex=True).astype(int),
        },
        index=user_days_df.index,
    )

    for idx_fu, fu_name in enumerate(STANDARD_FUNCTIONAL_UNITS):
        safe_col = f"ldap_fu_{idx_fu}"
        out[safe_col] = (fu_s == fu_name).astype(int)

    return out


def _past_only_rolling_zscore(series: pd.Series, window: int = 30, min_periods: int = 3) -> pd.DataFrame:
    """Compute strictly past-only (< t) rolling mean, std, and deviation z-score."""
    shifted = series.shift(1)
    prior_mean = shifted.rolling(window=window, min_periods=1).mean().fillna(0.0)
    prior_std = shifted.rolling(window=window, min_periods=min_periods).std().fillna(0.0)
    zscore = np.where(prior_std > 1e-6, (series - prior_mean) / prior_std, 0.0)
    zscore = np.clip(zscore, -10.0, 25.0)
    return pd.DataFrame({
        "prior_mean": prior_mean,
        "zscore": zscore,
    }, index=series.index)


def compute_past_only_behavioral_features(agg_df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly past-only rolling history, deviations, and cross-modal indicators."""
    work = agg_df.sort_values(["user_id", "date"], kind="mergesort").copy()
    work["date_dt"] = pd.to_datetime(work["date"])

    # Calendar day-of-week (known at event time)
    work["day_of_week"] = work["date_dt"].dt.dayofweek.astype(int)

    # Total cross-modal volume & ratios on day t
    work["total_all_events"] = (
        work["logon_count"]
        + work["logoff_count"]
        + work["device_total_events"]
        + work["file_copy_count"]
        + work["emails_sent_count"]
        + work["http_request_count"]
    )
    work["active_modalities_count"] = (
        ((work["logon_count"] + work["logoff_count"]) > 0).astype(int)
        + (work["device_total_events"] > 0).astype(int)
        + (work["file_copy_count"] > 0).astype(int)
        + (work["emails_sent_count"] > 0).astype(int)
        + (work["http_request_count"] > 0).astype(int)
    )
    work["after_hours_total_events"] = (
        work["after_hours_logon_count"]
        + work["after_hours_device_count"]
        + work["after_hours_file_count"]
        + work["after_hours_email_count"]
        + work["after_hours_http_count"]
    )
    work["after_hours_total_ratio"] = np.where(
        work["total_all_events"] > 0,
        work["after_hours_total_events"] / work["total_all_events"],
        0.0,
    )
    work["log_total_email_bytes"] = np.log1p(np.maximum(0.0, work["total_email_bytes"]))

    # Cross-modal indicators (from current day telemetry only)
    work["device_connect_without_file_copy_flag"] = (
        (work["device_connect_count"] > 0) & (work["file_copy_count"] == 0)
    ).astype(int)
    work["usb_plus_after_hours_flag"] = (
        (work["device_connect_count"] > 0) & (work["after_hours_logon_count"] > 0)
    ).astype(int)
    work["job_browse_plus_usb_flag"] = (
        (work["http_job_site_count"] > 0) & (work["device_connect_count"] > 0)
    ).astype(int)

    # Strictly past-only (< date) per-user calculations
    grp = work.groupby("user_id", sort=False)

    work["user_prior_active_days"] = grp.cumcount()
    prev_dt = grp["date_dt"].shift(1)
    work["days_since_prev_activity"] = (work["date_dt"] - prev_dt).dt.days.fillna(-1).astype(float)

    # Binary prior exposure flags (< date)
    cum_usb = grp["device_connect_count"].cumsum() - work["device_connect_count"]
    work["user_prior_ever_used_usb"] = (cum_usb > 0).astype(int)

    cum_ah = grp["after_hours_logon_count"].cumsum() - work["after_hours_logon_count"]
    work["user_prior_ever_after_hours_logon"] = (cum_ah > 0).astype(int)

    # Rolling 7-day and 30-day past-only baselines
    work["user_prior_7d_device_connects"] = (
        grp["device_connect_count"]
        .transform(lambda s: s.shift(1).rolling(window=7, min_periods=1).sum().fillna(0.0))
    )

    for col_src, prefix in [
        ("device_connect_count", "device_connect"),
        ("after_hours_total_events", "after_hours"),
        ("emails_sent_count", "email"),
        ("http_request_count", "http"),
        ("logon_count", "logon"),
        ("file_copy_count", "file_copy"),
    ]:
        res_df = grp[col_src].apply(lambda s: _past_only_rolling_zscore(s, window=30, min_periods=3))
        if isinstance(res_df.index, pd.MultiIndex):
            res_df = res_df.droplevel(0)
        work[f"user_prior_30d_mean_{prefix}"] = res_df["prior_mean"].reindex(work.index)
        work[f"user_{prefix}_zscore"] = res_df["zscore"].reindex(work.index)

    # Ratio of today's USB connects to prior 30-day average (catches Scenario 2 USB escalation)
    work["user_usb_ratio_to_30d_mean"] = (
        work["device_connect_count"] / (work["user_prior_30d_mean_device_connect"] + 0.1)
    )

    # Restore exact row alignment of input agg_df
    work = work.drop(columns=["date_dt"]).loc[agg_df.index]
    return work


def build_cert_feature_matrix(
    agg_path: str | Path = "data/processed/cert_r42/user_day_raw_aggregates.parquet",
    graph_entities_path: str | Path = "data/processed/cert_r42/user_day_graph_entities.parquet",
    ldap_dir: str | Path = "data/raw/r4.2/r4.2/LDAP",
    features_out_path: str | Path = "data/processed/cert_r42/features.parquet",
    doc_out_path: str | Path = "reports/cert_r42/feature_documentation.json",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build complete leakage-free CERT r4.2 user-day feature matrix."""
    print("[*] Loading raw user-day telemetry aggregates and graph entity sets...")
    agg_df = pd.read_parquet(agg_path)
    graph_ent_df = pd.read_parquet(graph_entities_path)

    if len(agg_df) != len(graph_ent_df):
        raise ValueError("Row count mismatch between raw aggregates and graph entities.")
    if not (agg_df["user_id"].equals(graph_ent_df["user_id"]) and agg_df["date"].equals(graph_ent_df["date"])):
        raise ValueError("Row alignment mismatch between raw aggregates and graph entities.")

    print("[*] Computing strictly past-only LDAP organizational context...")
    ldap_feats = build_past_only_ldap_features(agg_df, ldap_dir=ldap_dir)

    print("[*] Computing past-only behavioral & temporal rolling features...")
    beh_df = compute_past_only_behavioral_features(agg_df)

    print("[*] Computing strictly past-only NetworkX graph features...")
    graph_feats = compute_cert_past_only_graph_features(graph_ent_df)

    combined = pd.concat([beh_df, ldap_feats, graph_feats], axis=1)

    # Drop prohibited identifiers and verify zero leakage
    feature_cols = [c for c in combined.columns if c not in PROHIBITED_FEATURE_COLUMNS]
    features_df = combined[feature_cols].copy()

    leaked = PROHIBITED_FEATURE_COLUMNS.intersection(features_df.columns)
    if leaked:
        raise ValueError(f"CRITICAL LEAKAGE: Prohibited columns present in features: {leaked}")

    # Ensure numeric float/int types and zero NaNs
    if features_df.isna().sum().sum() > 0:
        features_df = features_df.fillna(0.0)

    out_path = Path(features_out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    features_df.to_parquet(out_path, index=False)

    doc = {
        "row_count": int(len(features_df)),
        "feature_count": int(features_df.shape[1]),
        "feature_names": list(features_df.columns),
        "categories": {
            "logon_and_temporal": [c for c in features_df.columns if "logon" in c or "logoff" in c or "workday" in c or "weekend" in c or "day_of_week" in c],
            "device_and_usb": [c for c in features_df.columns if "device" in c or "usb" in c],
            "file_operations": [c for c in features_df.columns if c.startswith("file_")],
            "email_communications": [c for c in features_df.columns if "email" in c or "recipient" in c or "attachment" in c],
            "http_browsing": [c for c in features_df.columns if c.startswith("http_") or "http" in c],
            "ldap_organizational_past_only": [c for c in features_df.columns if c.startswith("ldap_")],
            "past_only_behavioral_history": [c for c in features_df.columns if c.startswith("user_") or c == "days_since_prev_activity" or c.startswith("total_") or c.startswith("active_") or c.startswith("after_hours_total") or c.endswith("_flag")],
            "past_only_networkx_graph": GRAPH_FEATURE_COLUMNS,
        },
        "safeguards": {
            "psychometric_excluded": True,
            "ldap_uses_strictly_prior_month": True,
            "rolling_baselines_use_shift_1": True,
            "graph_updated_strictly_after_day_t": True,
            "prohibited_columns_excluded": sorted(PROHIBITED_FEATURE_COLUMNS),
        },
    }

    doc_path = Path(doc_out_path)
    doc_path.parent.mkdir(parents=True, exist_ok=True)
    with open(doc_path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)

    print(f"[+] Saved {features_df.shape[1]} features for {len(features_df):,} user-days -> {out_path}")
    return features_df, doc


def main() -> None:
    parser = argparse.ArgumentParser(description="Build CERT r4.2 user-day features.")
    parser.add_argument("--agg", type=str, default="data/processed/cert_r42/user_day_raw_aggregates.parquet")
    parser.add_argument("--graph-entities", type=str, default="data/processed/cert_r42/user_day_graph_entities.parquet")
    parser.add_argument("--ldap-dir", type=str, default="data/raw/r4.2/r4.2/LDAP")
    parser.add_argument("--out", type=str, default="data/processed/cert_r42/features.parquet")
    parser.add_argument("--doc-out", type=str, default="reports/cert_r42/feature_documentation.json")
    args = parser.parse_args()

    build_cert_feature_matrix(
        agg_path=args.agg,
        graph_entities_path=args.graph_entities,
        ldap_dir=args.ldap_dir,
        features_out_path=args.out,
        doc_out_path=args.doc_out,
    )


if __name__ == "__main__":
    main()
