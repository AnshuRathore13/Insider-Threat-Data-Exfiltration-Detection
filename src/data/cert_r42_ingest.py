"""CMU-CERT r4.2 Streaming Ingestion and Ground-Truth Policy B Target Generation.

Streams all five raw telemetry CSVs (`logon.csv`, `device.csv`, `file.csv`, `email.csv`,
`http.csv`) without loading `http.csv` (~14.5 GB) into RAM, aggregates records to the
`(user_id, calendar_date)` prediction unit, and builds strictly isolated ground-truth
targets under verified Policy B:
    - 0: Normal
    - 1: Scenario 1 – Data Exfiltration
    - 2: Scenario 2 – Intellectual Property Theft
    - 3: Scenario 3 – IT Sabotage

Architectural Safeguards:
1. Answer-key files are NEVER read during telemetry aggregation or feature building.
2. Event IDs are namespaced by source table (`logon:{id}`, `device:{id}`, etc.).
3. Scenario conflicts on any `(user_id, date)` raise ScenarioConflictError explicitly.
4. Benign Day-1 supervisor replies in Scenario 3 are excluded from positive labels.
5. `psychometric.csv` is audited for provenance only and excluded from primary features.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.compute as pc


SCENARIO_NAMES: dict[int, str] = {
    0: "Normal",
    1: "Scenario 1 - Data Exfiltration",
    2: "Scenario 2 - Intellectual Property Theft",
    3: "Scenario 3 - IT Sabotage",
}

EXPECTED_TELEMETRY_SCHEMAS: dict[str, list[str]] = {
    "logon.csv": ["id", "date", "user", "pc", "activity"],
    "device.csv": ["id", "date", "user", "pc", "activity"],
    "file.csv": ["id", "date", "user", "pc", "filename", "content"],
    "email.csv": ["id", "date", "user", "pc", "to", "cc", "bcc", "from", "size", "attachments", "content"],
    "http.csv": ["id", "date", "user", "pc", "url", "content"],
}

EXPECTED_LDAP_COLUMNS: list[str] = [
    "employee_name",
    "user_id",
    "email",
    "role",
    "business_unit",
    "functional_unit",
    "department",
    "team",
    "supervisor",
]


class ScenarioConflictError(ValueError):
    """Raised when a single (user_id, date) maps to multiple malicious scenarios."""


class SchemaValidationError(ValueError):
    """Raised when a CERT r4.2 source CSV is missing expected columns."""


def validate_cert_directory_schemas(raw_dir: Path) -> dict[str, Any]:
    """Validate existence and exact column headers of all CERT r4.2 raw CSVs."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"CERT r4.2 telemetry directory not found: {raw_dir}")

    provenance: dict[str, Any] = {"raw_dir": str(raw_dir), "files": {}}
    for fname, expected_cols in EXPECTED_TELEMETRY_SCHEMAS.items():
        fpath = raw_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing required CERT telemetry file: {fpath}")
        cols = pd.read_csv(fpath, nrows=0).columns.tolist()
        missing = [c for c in expected_cols if c not in cols]
        if missing:
            raise SchemaValidationError(f"{fname} missing columns: {missing}; found {cols}")
        provenance["files"][fname] = {
            "path": str(fpath),
            "size_bytes": int(fpath.stat().st_size),
            "columns": cols,
        }

    ldap_dir = raw_dir / "LDAP"
    if not ldap_dir.exists():
        raise FileNotFoundError(f"Missing LDAP directory: {ldap_dir}")
    ldap_files = sorted(ldap_dir.glob("*.csv"))
    if not ldap_files:
        raise FileNotFoundError(f"No monthly CSV files found in {ldap_dir}")
    first_ldap_cols = pd.read_csv(ldap_files[0], nrows=0).columns.tolist()
    missing_ldap = [c for c in EXPECTED_LDAP_COLUMNS if c not in first_ldap_cols]
    if missing_ldap:
        raise SchemaValidationError(f"LDAP CSV missing columns: {missing_ldap}")
    provenance["ldap"] = {
        "file_count": len(ldap_files),
        "first_file": ldap_files[0].name,
        "last_file": ldap_files[-1].name,
        "columns": first_ldap_cols,
    }
    return provenance


def namespace_event_id(source: str, raw_id: str) -> str:
    """Namespace raw CERT event IDs by source table (IDs are not globally unique)."""
    return f"{source}:{raw_id}"


def parse_cert_answers(answers_dir: str | Path, release: str = "4.2") -> dict[str, Any]:
    """Parse official CMU-CERT insiders.csv and per-incident interleaved observable files.

    Raises:
        FileNotFoundError: If insiders.csv or any listed incident file is missing.
        ScenarioConflictError: If any (insider_user, date) maps to >1 scenario.
    """
    ans_path = Path(answers_dir)
    insiders_csv = ans_path / "insiders.csv"
    if not insiders_csv.exists():
        raise FileNotFoundError(f"Missing answers master file: {insiders_csv}")

    ins_df = pd.read_csv(insiders_csv, dtype=str)
    rel_df = ins_df[ins_df["dataset"] == release].copy()
    if len(rel_df) == 0:
        raise ValueError(f"No rows found in {insiders_csv} for dataset={release!r}")

    rel_df["scenario_id"] = rel_df["scenario"].astype(int)

    parsed_events: list[dict[str, Any]] = []
    for _, row in rel_df.iterrows():
        scen = int(row["scenario_id"])
        insider_user = str(row["user"]).strip()
        details_name = str(row["details"]).strip()
        inc_path = ans_path / f"r{release}-{scen}" / details_name
        if not inc_path.exists():
            raise FileNotFoundError(f"Missing incident answer file: {inc_path}")

        with open(inc_path, "r", encoding="utf-8", errors="replace") as fh:
            reader = csv.reader(fh)
            for parts in reader:
                if not parts:
                    continue
                modality = parts[0].strip()
                raw_eid = parts[1].strip()
                dt_str = parts[2].strip()
                ev_user = parts[3].strip()
                ev_pc = parts[4].strip()

                dt_parsed = pd.to_datetime(dt_str, format="%m/%d/%Y %H:%M:%S", errors="raise")
                cal_date = dt_parsed.strftime("%Y-%m-%d")

                parsed_events.append({
                    "scenario_id": scen,
                    "insider_user": insider_user,
                    "event_user": ev_user,
                    "modality": modality,
                    "raw_event_id": raw_eid,
                    "namespaced_event_id": namespace_event_id(modality, raw_eid),
                    "timestamp": dt_parsed.strftime("%Y-%m-%d %H:%M:%S"),
                    "date": cal_date,
                    "pc": ev_pc,
                    "matches_insider": (ev_user == insider_user),
                })

    events_df = pd.DataFrame(parsed_events)

    # Explicit scenario-conflict check on Policy B (insider_user, date)
    ud_scenarios = (
        events_df.groupby(["insider_user", "date"])["scenario_id"]
        .nunique()
        .reset_index(name="n_scenarios")
    )
    conflicts = ud_scenarios[ud_scenarios["n_scenarios"] > 1]
    if len(conflicts) > 0:
        sample = conflicts.head(5).to_dict(orient="records")
        raise ScenarioConflictError(
            f"Scenario conflict detected on {len(conflicts)} (user_id, date) pairs: {sample}"
        )

    return {
        "insiders_df": rel_df,
        "events_df": events_df,
    }


def build_policy_b_targets(
    active_user_days: pd.DataFrame,
    answers_dir: str | Path,
    release: str = "4.2",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build strictly isolated user-day targets under Policy B (plus Policy B+ audit flag).

    Policy B:
        A `(user_id, date)` is malicious with `scenario_id` in {1, 2, 3} iff `user_id`
        matches an `insider_user` in `insiders.csv` who has >= 1 official answer-key
        observable event on `date`.

    Policy B+ (Sensitivity Audit Flag, NOT primary target):
        `is_masquerade_victim_day = 1` when `(event_user, date)` had a Scenario 3
        Day-2 masqueraded `logon` event under a non-insider supervisor account
        (strictly excluding Day-1 benign supervisor reply emails).
    """
    if not {"user_id", "date"}.issubset(active_user_days.columns):
        raise ValueError("active_user_days must contain 'user_id' and 'date'.")

    parsed = parse_cert_answers(answers_dir=answers_dir, release=release)
    events_df: pd.DataFrame = parsed["events_df"]

    # Policy B: aggregate by (insider_user, date)
    policy_b_agg = (
        events_df.groupby(["insider_user", "date"])
        .agg(
            scenario_id=("scenario_id", "first"),
            answer_event_count=("namespaced_event_id", "count"),
        )
        .reset_index()
        .rename(columns={"insider_user": "user_id"})
    )

    # Policy B+ audit flag: Day-2 masqueraded logon sessions on non-insider supervisor accounts
    masq_logons = events_df[
        (events_df["scenario_id"] == 3)
        & (~events_df["matches_insider"])
        & (events_df["modality"] == "logon")
    ]
    masq_days = (
        masq_logons[["event_user", "date"]]
        .drop_duplicates()
        .rename(columns={"event_user": "user_id"})
        .assign(is_masquerade_victim_day=1)
    )

    targets = (
        active_user_days[["user_id", "date"]]
        .drop_duplicates()
        .sort_values(["date", "user_id"], kind="mergesort")
        .reset_index(drop=True)
    )

    targets = targets.merge(policy_b_agg, on=["user_id", "date"], how="left")
    targets["scenario_id"] = targets["scenario_id"].fillna(0).astype(int)
    targets["answer_event_count"] = targets["answer_event_count"].fillna(0).astype(int)
    targets["is_anomaly"] = (targets["scenario_id"] > 0).astype(int)
    targets["scenario_name"] = targets["scenario_id"].map(SCENARIO_NAMES)

    targets = targets.merge(masq_days, on=["user_id", "date"], how="left")
    targets["is_masquerade_victim_day"] = targets["is_masquerade_victim_day"].fillna(0).astype(int)
    targets["policy_b_plus_anomaly"] = (
        (targets["is_anomaly"] == 1) | (targets["is_masquerade_victim_day"] == 1)
    ).astype(int)

    # Verify zero answer-key user-days were dropped
    expected_pos_pairs = set(zip(policy_b_agg["user_id"], policy_b_agg["date"]))
    matched_pos_pairs = set(
        zip(
            targets.loc[targets["is_anomaly"] == 1, "user_id"],
            targets.loc[targets["is_anomaly"] == 1, "date"],
        )
    )
    missing_pos = expected_pos_pairs - matched_pos_pairs
    if missing_pos:
        raise RuntimeError(f"Answer-key user-days missing from telemetry universe: {sorted(missing_pos)[:5]}")

    class_counts = targets["scenario_id"].value_counts().sort_index().to_dict()
    summary = {
        "policy": "Policy B (insider_user with >= 1 official answer-key event on calendar date)",
        "total_user_days": int(len(targets)),
        "normal_user_days": int((targets["is_anomaly"] == 0).sum()),
        "malicious_user_days": int((targets["is_anomaly"] == 1).sum()),
        "malicious_prevalence_pct": round(100.0 * float(targets["is_anomaly"].mean()), 4),
        "class_distribution": {
            SCENARIO_NAMES[int(k)]: int(v) for k, v in class_counts.items()
        },
        "class_distribution_by_id": {str(int(k)): int(v) for k, v in class_counts.items()},
        "unique_malicious_users_policy_b": int(targets.loc[targets["is_anomaly"] == 1, "user_id"].nunique()),
        "policy_b_plus_masquerade_victim_days": int(targets["is_masquerade_victim_day"].sum()),
        "policy_b_plus_total_positive_days": int(targets["policy_b_plus_anomaly"].sum()),
        "total_answer_events_parsed": int(len(events_df)),
        "scenario_conflicts_detected": 0,
    }
    return targets, summary


def _parse_iso_date_and_hour(batch: pa.RecordBatch) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Extract ISO date string, integer hour (0-23), and is_weekend flag in Arrow/pandas."""
    date_col = batch.column("date")
    mm = pc.utf8_slice_codeunits(date_col, 0, 2)
    dd = pc.utf8_slice_codeunits(date_col, 3, 5)
    yyyy = pc.utf8_slice_codeunits(date_col, 6, 10)
    hh = pc.utf8_slice_codeunits(date_col, 11, 13)
    iso_date = pc.binary_join_element_wise(yyyy, mm, dd, "-")

    dates_s = pd.Series(iso_date.to_pylist(), dtype="string")
    hours_s = pd.to_numeric(pd.Series(hh.to_pylist()), errors="coerce").fillna(0).astype(int)
    # Vectorized weekend calculation on unique dates in batch
    uniq_dates = dates_s.dropna().unique()
    dt_map = {d: int(pd.Timestamp(d).dayofweek >= 5) for d in uniq_dates}
    weekend_s = dates_s.map(dt_map).fillna(0).astype(int)
    return dates_s, hours_s, weekend_s


def _is_after_hours_series(hours: pd.Series) -> pd.Series:
    """Business hours defined consistently with Phase 2 as [08:00, 18:00)."""
    return ((hours < 8) | (hours >= 18)).astype(int)


def _ingest_logon(path: Path) -> tuple[pd.DataFrame, dict[tuple[str, str], set[str]], dict[str, Any]]:
    t0 = time.time()
    reader = pacsv.open_csv(
        path,
        read_options=pacsv.ReadOptions(block_size=16 * 1024 * 1024),
        convert_options=pacsv.ConvertOptions(include_columns=["date", "user", "pc", "activity"]),
    )
    agg_chunks: list[pd.DataFrame] = []
    pc_sets: dict[tuple[str, str], set[str]] = {}
    row_count = 0

    for batch in reader:
        row_count += batch.num_rows
        dates_s, hours_s, weekend_s = _parse_iso_date_and_hour(batch)
        users_s = pd.Series(batch.column("user").to_pylist(), dtype="string")
        pcs_s = pd.Series(batch.column("pc").to_pylist(), dtype="string")
        act_s = pd.Series(batch.column("activity").to_pylist(), dtype="string")

        ah_s = _is_after_hours_series(hours_s)
        is_logon = (act_s == "Logon").astype(int)
        is_logoff = (act_s == "Logoff").astype(int)

        df_b = pd.DataFrame({
            "user_id": users_s,
            "date": dates_s,
            "pc": pcs_s,
            "hour": hours_s,
            "is_logon": is_logon,
            "is_logoff": is_logoff,
            "after_hours_logon": is_logon * ah_s,
            "weekend_logon": is_logon * weekend_s,
            "is_weekend": weekend_s,
            "logon_hour": np.where(is_logon == 1, hours_s, np.nan),
            "logoff_hour": np.where(is_logoff == 1, hours_s, np.nan),
        })

        for (u, d), grp in df_b.groupby(["user_id", "date"])["pc"]:
            pc_sets.setdefault((str(u), str(d)), set()).update(grp.dropna().astype(str).tolist())

        grouped = df_b.groupby(["user_id", "date"], as_index=False).agg(
            logon_count=("is_logon", "sum"),
            logoff_count=("is_logoff", "sum"),
            after_hours_logon_count=("after_hours_logon", "sum"),
            weekend_logon_count=("weekend_logon", "sum"),
            is_weekend=("is_weekend", "max"),
            first_logon_hour=("logon_hour", "min"),
            last_logoff_hour=("logoff_hour", "max"),
            min_logon_act_hour=("hour", "min"),
            max_logon_act_hour=("hour", "max"),
        )
        agg_chunks.append(grouped)

    combined = pd.concat(agg_chunks, ignore_index=True)
    final = combined.groupby(["user_id", "date"], as_index=False).agg(
        logon_count=("logon_count", "sum"),
        logoff_count=("logoff_count", "sum"),
        after_hours_logon_count=("after_hours_logon_count", "sum"),
        weekend_logon_count=("weekend_logon_count", "sum"),
        is_weekend=("is_weekend", "max"),
        first_logon_hour=("first_logon_hour", "min"),
        last_logoff_hour=("last_logoff_hour", "max"),
        min_logon_act_hour=("min_logon_act_hour", "min"),
        max_logon_act_hour=("max_logon_act_hour", "max"),
    )
    final["unique_pcs_logged_on"] = [
        len(pc_sets.get((str(u), str(d)), set()))
        for u, d in zip(final["user_id"], final["date"])
    ]
    final["logon_logoff_diff"] = final["logon_count"] - final["logoff_count"]
    final["after_hours_logon_ratio"] = np.where(
        final["logon_count"] > 0,
        final["after_hours_logon_count"] / final["logon_count"],
        0.0,
    )
    final["first_logon_hour"] = final["first_logon_hour"].fillna(final["min_logon_act_hour"]).fillna(0.0)
    final["last_logoff_hour"] = final["last_logoff_hour"].fillna(final["max_logon_act_hour"]).fillna(0.0)
    final["workday_span_hours"] = np.maximum(0.0, final["last_logoff_hour"] - final["first_logon_hour"])
    final = final.drop(columns=["min_logon_act_hour", "max_logon_act_hour"])

    meta = {"source_file": path.name, "rows_ingested": row_count, "user_days": int(len(final)), "elapsed_s": round(time.time() - t0, 2)}
    return final, pc_sets, meta


def _ingest_device(path: Path) -> tuple[pd.DataFrame, dict[tuple[str, str], set[str]], dict[str, Any]]:
    t0 = time.time()
    reader = pacsv.open_csv(
        path,
        read_options=pacsv.ReadOptions(block_size=16 * 1024 * 1024),
        convert_options=pacsv.ConvertOptions(include_columns=["date", "user", "pc", "activity"]),
    )
    agg_chunks: list[pd.DataFrame] = []
    dev_pc_sets: dict[tuple[str, str], set[str]] = {}
    row_count = 0

    for batch in reader:
        row_count += batch.num_rows
        dates_s, hours_s, _ = _parse_iso_date_and_hour(batch)
        users_s = pd.Series(batch.column("user").to_pylist(), dtype="string")
        pcs_s = pd.Series(batch.column("pc").to_pylist(), dtype="string")
        act_s = pd.Series(batch.column("activity").to_pylist(), dtype="string")

        ah_s = _is_after_hours_series(hours_s)
        is_conn = (act_s == "Connect").astype(int)
        is_disc = (act_s == "Disconnect").astype(int)

        df_b = pd.DataFrame({
            "user_id": users_s,
            "date": dates_s,
            "pc": pcs_s,
            "hour": hours_s,
            "device_connect_count": is_conn,
            "device_disconnect_count": is_disc,
            "device_total_events": 1,
            "after_hours_device_count": ah_s,
        })
        for (u, d), grp in df_b.groupby(["user_id", "date"])["pc"]:
            dev_pc_sets.setdefault((str(u), str(d)), set()).update(grp.dropna().astype(str).tolist())

        grouped = df_b.groupby(["user_id", "date"], as_index=False).agg(
            device_connect_count=("device_connect_count", "sum"),
            device_disconnect_count=("device_disconnect_count", "sum"),
            device_total_events=("device_total_events", "sum"),
            after_hours_device_count=("after_hours_device_count", "sum"),
            first_device_hour=("hour", "min"),
            last_device_hour=("hour", "max"),
        )
        agg_chunks.append(grouped)

    combined = pd.concat(agg_chunks, ignore_index=True)
    final = combined.groupby(["user_id", "date"], as_index=False).agg(
        device_connect_count=("device_connect_count", "sum"),
        device_disconnect_count=("device_disconnect_count", "sum"),
        device_total_events=("device_total_events", "sum"),
        after_hours_device_count=("after_hours_device_count", "sum"),
        first_device_hour=("first_device_hour", "min"),
        last_device_hour=("last_device_hour", "max"),
    )
    final["unique_device_pcs"] = [
        len(dev_pc_sets.get((str(u), str(d)), set()))
        for u, d in zip(final["user_id"], final["date"])
    ]
    meta = {"source_file": path.name, "rows_ingested": row_count, "user_days": int(len(final)), "elapsed_s": round(time.time() - t0, 2)}
    return final, dev_pc_sets, meta


def _ingest_file(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    t0 = time.time()
    reader = pacsv.open_csv(
        path,
        read_options=pacsv.ReadOptions(block_size=16 * 1024 * 1024),
        convert_options=pacsv.ConvertOptions(include_columns=["date", "user", "filename"]),
    )
    agg_chunks: list[pd.DataFrame] = []
    ext_sets: dict[tuple[str, str], set[str]] = {}
    row_count = 0

    for batch in reader:
        row_count += batch.num_rows
        dates_s, hours_s, _ = _parse_iso_date_and_hour(batch)
        users_s = pd.Series(batch.column("user").to_pylist(), dtype="string")
        fnames_s = pd.Series(batch.column("filename").to_pylist(), dtype="string")
        exts_s = fnames_s.fillna("").str.rsplit(".", n=1).str[-1].str.lower()
        ah_s = _is_after_hours_series(hours_s)

        df_b = pd.DataFrame({
            "user_id": users_s,
            "date": dates_s,
            "ext": exts_s,
            "file_copy_count": 1,
            "file_doc_count": (exts_s == "doc").astype(int),
            "file_pdf_count": (exts_s == "pdf").astype(int),
            "file_txt_count": (exts_s == "txt").astype(int),
            "file_jpg_count": (exts_s == "jpg").astype(int),
            "file_zip_count": (exts_s == "zip").astype(int),
            "file_exe_count": (exts_s == "exe").astype(int),
            "after_hours_file_count": ah_s,
        })
        for (u, d), grp in df_b.groupby(["user_id", "date"])["ext"]:
            ext_sets.setdefault((str(u), str(d)), set()).update(grp.tolist())

        grouped = df_b.groupby(["user_id", "date"], as_index=False).agg(
            file_copy_count=("file_copy_count", "sum"),
            file_doc_count=("file_doc_count", "sum"),
            file_pdf_count=("file_pdf_count", "sum"),
            file_txt_count=("file_txt_count", "sum"),
            file_jpg_count=("file_jpg_count", "sum"),
            file_zip_count=("file_zip_count", "sum"),
            file_exe_count=("file_exe_count", "sum"),
            after_hours_file_count=("after_hours_file_count", "sum"),
        )
        agg_chunks.append(grouped)

    combined = pd.concat(agg_chunks, ignore_index=True)
    final = combined.groupby(["user_id", "date"], as_index=False).sum(numeric_only=True)
    final["file_unique_extensions"] = [
        len(ext_sets.get((str(u), str(d)), set()))
        for u, d in zip(final["user_id"], final["date"])
    ]
    meta = {"source_file": path.name, "rows_ingested": row_count, "user_days": int(len(final)), "elapsed_s": round(time.time() - t0, 2)}
    return final, meta


def _extract_external_domains_from_email_field(series: pd.Series) -> list[list[str]]:
    """Parse semicolon-separated email addresses and return non-dtaa.com domains per row."""
    out: list[list[str]] = []
    for val in series.fillna("").tolist():
        if not val:
            out.append([])
            continue
        doms: list[str] = []
        for addr in val.split(";"):
            addr_c = addr.strip().lower()
            if "@" in addr_c:
                dom = addr_c.split("@", 1)[1]
                if dom and dom != "dtaa.com":
                    doms.append(dom)
        out.append(doms)
    return out


def _ingest_email(path: Path) -> tuple[pd.DataFrame, dict[tuple[str, str], set[str]], dict[str, Any]]:
    t0 = time.time()
    reader = pacsv.open_csv(
        path,
        read_options=pacsv.ReadOptions(block_size=32 * 1024 * 1024),
        convert_options=pacsv.ConvertOptions(
            include_columns=["date", "user", "to", "cc", "bcc", "size", "attachments"]
        ),
    )
    agg_chunks: list[pd.DataFrame] = []
    ext_dom_sets: dict[tuple[str, str], set[str]] = {}
    recip_sets: dict[tuple[str, str], set[str]] = {}
    row_count = 0

    for batch in reader:
        row_count += batch.num_rows
        dates_s, hours_s, _ = _parse_iso_date_and_hour(batch)
        users_s = pd.Series(batch.column("user").to_pylist(), dtype="string")
        to_s = pd.Series(batch.column("to").to_pylist(), dtype="string").fillna("")
        cc_s = pd.Series(batch.column("cc").to_pylist(), dtype="string").fillna("")
        bcc_s = pd.Series(batch.column("bcc").to_pylist(), dtype="string").fillna("")
        sizes_s = pd.to_numeric(pd.Series(batch.column("size").to_pylist()), errors="coerce").fillna(0.0)
        att_s = pd.to_numeric(pd.Series(batch.column("attachments").to_pylist()), errors="coerce").fillna(0).astype(int)
        ah_s = _is_after_hours_series(hours_s)

        all_recips = to_s + ";" + cc_s + ";" + bcc_s
        ext_flag = np.zeros(len(all_recips), dtype=int)
        recip_counts = np.zeros(len(all_recips), dtype=int)

        users_list = users_s.tolist()
        dates_list = dates_s.tolist()
        for idx, (u, d, rec_str) in enumerate(zip(users_list, dates_list, all_recips.tolist())):
            key = (str(u), str(d))
            r_set = recip_sets.setdefault(key, set())
            d_set = ext_dom_sets.setdefault(key, set())
            has_ext = 0
            n_rec = 0
            for addr in rec_str.split(";"):
                a = addr.strip().lower()
                if not a:
                    continue
                n_rec += 1
                r_set.add(a)
                if "@" in a:
                    dom = a.split("@", 1)[1]
                    if dom and dom != "dtaa.com":
                        has_ext = 1
                        d_set.add(dom)
            ext_flag[idx] = has_ext
            recip_counts[idx] = n_rec

        df_b = pd.DataFrame({
            "user_id": users_s,
            "date": dates_s,
            "emails_sent_count": 1,
            "external_email_count": ext_flag,
            "total_recipient_slots": recip_counts,
            "total_email_bytes": sizes_s,
            "total_attachments": att_s,
            "emails_with_attachments": (att_s > 0).astype(int),
            "large_attachment_email_count": (att_s >= 3).astype(int),
            "after_hours_email_count": ah_s,
        })
        grouped = df_b.groupby(["user_id", "date"], as_index=False).sum(numeric_only=True)
        agg_chunks.append(grouped)

    combined = pd.concat(agg_chunks, ignore_index=True)
    final = combined.groupby(["user_id", "date"], as_index=False).sum(numeric_only=True)
    final["unique_recipients_count"] = [
        len(recip_sets.get((str(u), str(d)), set()))
        for u, d in zip(final["user_id"], final["date"])
    ]
    final["unique_external_email_domains"] = [
        len(ext_dom_sets.get((str(u), str(d)), set()))
        for u, d in zip(final["user_id"], final["date"])
    ]
    final["external_recipient_ratio"] = np.where(
        final["emails_sent_count"] > 0,
        final["external_email_count"] / final["emails_sent_count"],
        0.0,
    )
    final["mean_email_bytes"] = np.where(
        final["emails_sent_count"] > 0,
        final["total_email_bytes"] / final["emails_sent_count"],
        0.0,
    )
    final = final.drop(columns=["total_recipient_slots"])
    meta = {"source_file": path.name, "rows_ingested": row_count, "user_days": int(len(final)), "elapsed_s": round(time.time() - t0, 2)}
    return final, ext_dom_sets, meta


def _ingest_http(path: Path) -> tuple[pd.DataFrame, dict[tuple[str, str], set[str]], dict[str, Any]]:
    """Stream the ~14.5 GB http.csv safely in PyArrow C++ batches without loading into RAM."""
    t0 = time.time()
    reader = pacsv.open_csv(
        path,
        read_options=pacsv.ReadOptions(block_size=32 * 1024 * 1024),
        convert_options=pacsv.ConvertOptions(include_columns=["date", "user", "url"]),
    )
    agg_chunks: list[pd.DataFrame] = []
    dom_chunks: list[pd.DataFrame] = []
    row_count = 0

    job_pattern = r"(?:monster\.com|careerbuilder\.com|craigslist\.org|simplyhired\.com|jobhuntersbible\.com|job-hunt\.org|indeed\.com)"
    leak_pattern = r"wikileaks"
    keylog_pattern = r"(?:keylog|spectorsoft|monitoring)"
    upload_pattern = r"(?:upload|dropbox|sendspace|rapidshare|megaupload|wikileaks)"

    for batch in reader:
        row_count += batch.num_rows
        date_col = batch.column("date")
        mm = pc.utf8_slice_codeunits(date_col, 0, 2)
        dd = pc.utf8_slice_codeunits(date_col, 3, 5)
        yyyy = pc.utf8_slice_codeunits(date_col, 6, 10)
        hh = pc.utf8_slice_codeunits(date_col, 11, 13)
        iso_date = pc.binary_join_element_wise(yyyy, mm, dd, "-")

        url_lower = pc.utf8_lower(batch.column("url"))
        after_scheme = pc.replace_substring_regex(url_lower, pattern=r"^https?://(?:www\.)?", replacement="")
        domain_col = pc.replace_substring_regex(after_scheme, pattern=r"/.*$", replacement="")

        hours_int = pc.cast(hh, pa.int32(), safe=False)
        ah_bool = pc.or_(pc.less(hours_int, 8), pc.greater_equal(hours_int, 18))

        is_job = pc.cast(pc.match_substring_regex(url_lower, pattern=job_pattern), pa.int32())
        is_leak = pc.cast(pc.match_substring_regex(url_lower, pattern=leak_pattern), pa.int32())
        is_keylog = pc.cast(pc.match_substring_regex(url_lower, pattern=keylog_pattern), pa.int32())
        is_upload = pc.cast(pc.match_substring_regex(url_lower, pattern=upload_pattern), pa.int32())
        ones = pa.array(np.ones(batch.num_rows, dtype=np.int32))

        batch_tbl = pa.table({
            "user_id": batch.column("user"),
            "date": iso_date,
            "http_request_count": ones,
            "after_hours_http_count": pc.cast(ah_bool, pa.int32()),
            "http_job_site_count": is_job,
            "http_leak_site_count": is_leak,
            "http_keylogger_site_count": is_keylog,
            "http_upload_site_count": is_upload,
        })
        grouped_pa = batch_tbl.group_by(["user_id", "date"]).aggregate([
            ("http_request_count", "sum"),
            ("after_hours_http_count", "sum"),
            ("http_job_site_count", "sum"),
            ("http_leak_site_count", "sum"),
            ("http_keylogger_site_count", "sum"),
            ("http_upload_site_count", "sum"),
        ])
        agg_chunks.append(grouped_pa.to_pandas())

        # Deduplicate (user_id, date, domain) in C++ per batch
        dom_tbl = pa.table({
            "user_id": batch.column("user"),
            "date": iso_date,
            "domain": domain_col,
        }).group_by(["user_id", "date", "domain"]).aggregate([])
        dom_chunks.append(dom_tbl.to_pandas())

    combined = pd.concat(agg_chunks, ignore_index=True)
    # Rename Arrow sum suffix `_sum` cleanly
    combined = combined.rename(columns={c: c[:-4] for c in combined.columns if c.endswith("_sum")})
    final = combined.groupby(["user_id", "date"], as_index=False).sum(numeric_only=True)

    dom_all = pd.concat(dom_chunks, ignore_index=True).drop_duplicates()
    dom_sets: dict[tuple[str, str], set[str]] = {}
    for (u, d), s in dom_all.groupby(["user_id", "date"], sort=False)["domain"]:
        dom_sets[(str(u), str(d))] = set(s.tolist())

    final["unique_http_domains"] = [
        len(dom_sets.get((str(u), str(d)), set()))
        for u, d in zip(final["user_id"], final["date"])
    ]
    final["after_hours_http_ratio"] = np.where(
        final["http_request_count"] > 0,
        final["after_hours_http_count"] / final["http_request_count"],
        0.0,
    )
    meta = {"source_file": path.name, "rows_ingested": row_count, "user_days": int(len(final)), "elapsed_s": round(time.time() - t0, 2)}
    return final, dom_sets, meta


def ingest_cert_r42(
    raw_dir: str | Path = "data/raw/r4.2/r4.2",
    answers_dir: str | Path = "data/raw/answers",
    processed_dir: str | Path = "data/processed/cert_r42",
    reports_dir: str | Path = "reports/cert_r42",
) -> dict[str, Any]:
    """Run full streaming ingestion and ground-truth Policy B target generation for CERT r4.2."""
    raw_path = Path(raw_dir)
    proc_path = Path(processed_dir)
    rep_path = Path(reports_dir)
    proc_path.mkdir(parents=True, exist_ok=True)
    rep_path.mkdir(parents=True, exist_ok=True)

    print("[*] Validating CERT r4.2 directory and schemas...")
    schema_prov = validate_cert_directory_schemas(raw_path)

    print("[*] Streaming logon.csv...")
    logon_df, logon_pc_sets, logon_meta = _ingest_logon(raw_path / "logon.csv")
    print(f"    {logon_meta['rows_ingested']:,} rows -> {logon_meta['user_days']:,} user-days ({logon_meta['elapsed_s']}s)")

    print("[*] Streaming device.csv...")
    device_df, device_pc_sets, device_meta = _ingest_device(raw_path / "device.csv")
    print(f"    {device_meta['rows_ingested']:,} rows -> {device_meta['user_days']:,} user-days ({device_meta['elapsed_s']}s)")

    print("[*] Streaming file.csv...")
    file_df, file_meta = _ingest_file(raw_path / "file.csv")
    print(f"    {file_meta['rows_ingested']:,} rows -> {file_meta['user_days']:,} user-days ({file_meta['elapsed_s']}s)")

    print("[*] Streaming email.csv...")
    email_df, email_ext_dom_sets, email_meta = _ingest_email(raw_path / "email.csv")
    print(f"    {email_meta['rows_ingested']:,} rows -> {email_meta['user_days']:,} user-days ({email_meta['elapsed_s']}s)")

    print("[*] Streaming http.csv (~14.5 GB via PyArrow)...")
    http_df, http_dom_sets, http_meta = _ingest_http(raw_path / "http.csv")
    print(f"    {http_meta['rows_ingested']:,} rows -> {http_meta['user_days']:,} user-days ({http_meta['elapsed_s']}s)")

    # Outer-join all active (user_id, date) pairs strictly from telemetry
    base = logon_df.merge(device_df, on=["user_id", "date"], how="outer")
    base = base.merge(file_df, on=["user_id", "date"], how="outer")
    base = base.merge(email_df, on=["user_id", "date"], how="outer")
    base = base.merge(http_df, on=["user_id", "date"], how="outer")
    base = base.sort_values(["date", "user_id"], kind="mergesort").reset_index(drop=True)

    # Zero-fill counts for modalities with no activity on that day
    for col in base.columns:
        if col not in ("user_id", "date"):
            base[col] = base[col].fillna(0)

    # Serialize raw user-day aggregates + past-only graph edge sets (compact JSON/parquet)
    agg_path = proc_path / "user_day_raw_aggregates.parquet"
    base.to_parquet(agg_path, index=False)

    graph_edges_df = pd.DataFrame({
        "user_id": base["user_id"],
        "date": base["date"],
        "logon_pcs": ["|".join(sorted(logon_pc_sets.get((str(u), str(d)), set()))) for u, d in zip(base["user_id"], base["date"])],
        "device_pcs": ["|".join(sorted(device_pc_sets.get((str(u), str(d)), set()))) for u, d in zip(base["user_id"], base["date"])],
        "email_ext_domains": ["|".join(sorted(email_ext_dom_sets.get((str(u), str(d)), set()))) for u, d in zip(base["user_id"], base["date"])],
        "http_domains": ["|".join(sorted(http_dom_sets.get((str(u), str(d)), set()))) for u, d in zip(base["user_id"], base["date"])],
    })
    graph_edges_path = proc_path / "user_day_graph_entities.parquet"
    graph_edges_df.to_parquet(graph_edges_path, index=False)

    # Build isolated Policy B ground-truth targets
    print("[*] Generating isolated Policy B ground-truth targets from official answers/...")
    targets_df, label_summary = build_policy_b_targets(
        active_user_days=base[["user_id", "date"]],
        answers_dir=answers_dir,
        release="4.2",
    )
    targets_path = proc_path / "targets.parquet"
    targets_df.to_parquet(targets_path, index=False)

    ingestion_report = {
        "schema_provenance": schema_prov,
        "modality_ingestion": {
            "logon": logon_meta,
            "device": device_meta,
            "file": file_meta,
            "email": email_meta,
            "http": http_meta,
        },
        "total_telemetry_rows_ingested": int(
            logon_meta["rows_ingested"]
            + device_meta["rows_ingested"]
            + file_meta["rows_ingested"]
            + email_meta["rows_ingested"]
            + http_meta["rows_ingested"]
        ),
        "total_active_user_days": int(len(base)),
        "unique_users": int(base["user_id"].nunique()),
        "date_range": {"min_date": str(base["date"].min()), "max_date": str(base["date"].max())},
        "psychometric_excluded": True,
        "artifacts": {
            "user_day_raw_aggregates": str(agg_path),
            "user_day_graph_entities": str(graph_edges_path),
            "targets": str(targets_path),
        },
    }

    with open(rep_path / "ingestion_report.json", "w", encoding="utf-8") as f:
        json.dump(ingestion_report, f, indent=2)
    with open(rep_path / "label_distribution_report.json", "w", encoding="utf-8") as f:
        json.dump(label_summary, f, indent=2)

    print(f"[+] Saved {len(base):,} user-day records -> {agg_path}")
    print(f"[+] Saved isolated Policy B targets -> {targets_path}")
    print(f"    Class distribution: {label_summary['class_distribution']}")

    return {"ingestion_report": ingestion_report, "label_summary": label_summary}


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest CMU-CERT r4.2 telemetry and generate Policy B targets.")
    parser.add_argument("--raw-dir", type=str, default="data/raw/r4.2/r4.2")
    parser.add_argument("--answers-dir", type=str, default="data/raw/answers")
    parser.add_argument("--processed-dir", type=str, default="data/processed/cert_r42")
    parser.add_argument("--reports-dir", type=str, default="reports/cert_r42")
    args = parser.parse_args()

    ingest_cert_r42(
        raw_dir=args.raw_dir,
        answers_dir=args.answers_dir,
        processed_dir=args.processed_dir,
        reports_dir=args.reports_dir,
    )


if __name__ == "__main__":
    main()
