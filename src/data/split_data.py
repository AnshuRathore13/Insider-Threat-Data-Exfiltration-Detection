"""Chronological Dataset Splitting and Leakage Prevention.

Enforces strict temporal ordering for train, validation, and test partitions:
    Train:      First 70% of chronological timeline (e.g. baseline enterprise behavior)
    Validation: Subsequent 15% of timeline (for threshold selection & early stopping)
    Test:       Final 15% held-out timeline (for final unbiased evaluation)

Guarantees:
1. Zero Temporal Leakage: max(t_train) <= min(t_val) and max(t_val) <= min(t_test).
2. Zero Target Leakage: Feature matrices X exclude all identifiers, timestamps, and labels.
3. Metadata Separation: Target vectors and audit metadata are returned distinctly.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pandas as pd


@dataclass
class PartitionInfo:
    """Summary metrics for a temporal partition."""
    row_count: int
    start_timestamp: str
    end_timestamp: str
    normal_count: int
    anomaly_count: int
    anomaly_prevalence: float
    scenario_counts: dict[str, int]


@dataclass
class SplitReport:
    """Complete summary of the chronological dataset split."""
    total_rows: int
    train: PartitionInfo
    validation: PartitionInfo
    test: PartitionInfo
    temporal_order_verified: bool
    feature_count: int
    feature_names: list[str]


def chronological_split(
    features_df: pd.DataFrame,
    targets_df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> tuple[
    pd.DataFrame,
    pd.Series,
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.DataFrame,
    dict[str, Any],
]:
    """Partition telemetry into strictly chronological train, val, and test splits.

    Args:
        features_df: Cleaned feature matrix without targets or raw IDs.
        targets_df: Metadata and labels DataFrame containing 'timestamp', 'is_anomaly', 'event_id'.
        train_ratio: Fraction of records for training.
        val_ratio: Fraction of records for validation.
        test_ratio: Fraction of records for held-out testing.

    Returns:
        Tuple of:
        (X_train, y_train, meta_train,
         X_val, y_val, meta_val,
         X_test, y_test, meta_test,
         split_report_dict)

    Raises:
        ValueError: If row counts mismatch or ratios do not sum to 1.0.
    """
    if len(features_df) != len(targets_df):
        raise ValueError(
            f"Row count mismatch: features ({len(features_df)}) vs targets ({len(targets_df)})."
        )

    if not abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-6:
        raise ValueError("Train, val, and test ratios must sum to 1.0.")

    total_rows = len(features_df)
    if total_rows == 0:
        raise ValueError("Cannot split an empty dataset (0 rows).")

    # Defensive check: ensure prohibited columns are not in features_df
    prohibited = {"is_anomaly", "anomaly_scenario", "event_id", "user_id", "file_id", "timestamp"}
    leaked = prohibited.intersection(features_df.columns)
    if leaked:
        raise ValueError(f"CRITICAL TARGET LEAKAGE: Prohibited columns in features: {leaked}")

    # Ensure sorting by timestamp
    ts_series = pd.to_datetime(targets_df["timestamp"])
    if not ts_series.is_monotonic_increasing:
        sort_order = ts_series.argsort(kind="mergesort")
        features_df = features_df.iloc[sort_order].reset_index(drop=True)
        targets_df = targets_df.iloc[sort_order].reset_index(drop=True)
        ts_series = ts_series.iloc[sort_order].reset_index(drop=True)

    n_train = int(total_rows * train_ratio)
    n_val = int(total_rows * val_ratio)
    n_test = total_rows - n_train - n_val

    # Slice partitions
    X_train = features_df.iloc[:n_train].copy().reset_index(drop=True)
    meta_train = targets_df.iloc[:n_train].copy().reset_index(drop=True)
    y_train = meta_train["is_anomaly"].astype(int)

    X_val = features_df.iloc[n_train : n_train + n_val].copy().reset_index(drop=True)
    meta_val = targets_df.iloc[n_train : n_train + n_val].copy().reset_index(drop=True)
    y_val = meta_val["is_anomaly"].astype(int)

    X_test = features_df.iloc[n_train + n_val :].copy().reset_index(drop=True)
    meta_test = targets_df.iloc[n_train + n_val :].copy().reset_index(drop=True)
    y_test = meta_test["is_anomaly"].astype(int)

    # Verify chronological ordering
    train_end = ts_series.iloc[n_train - 1]
    val_start = ts_series.iloc[n_train]
    val_end = ts_series.iloc[n_train + n_val - 1]
    test_start = ts_series.iloc[n_train + n_val]

    temporal_ok = (train_end <= val_start) and (val_end <= test_start)

    def _summarize_partition(meta: pd.DataFrame) -> PartitionInfo:
        anom_s = meta["is_anomaly"]
        scen_s = meta["anomaly_scenario"] if "anomaly_scenario" in meta.columns else pd.Series(dtype=str)
        norm_cnt = int((anom_s == 0).sum())
        anom_cnt = int((anom_s == 1).sum())
        prev = float(anom_cnt / len(meta)) if len(meta) > 0 else 0.0
        scen_counts = scen_s.value_counts().to_dict() if len(scen_s) > 0 else {}
        return PartitionInfo(
            row_count=len(meta),
            start_timestamp=str(meta["timestamp"].min()),
            end_timestamp=str(meta["timestamp"].max()),
            normal_count=norm_cnt,
            anomaly_count=anom_cnt,
            anomaly_prevalence=prev,
            scenario_counts={k: int(v) for k, v in scen_counts.items()},
        )

    report = SplitReport(
        total_rows=total_rows,
        train=_summarize_partition(meta_train),
        validation=_summarize_partition(meta_val),
        test=_summarize_partition(meta_test),
        temporal_order_verified=temporal_ok,
        feature_count=features_df.shape[1],
        feature_names=list(features_df.columns),
    )

    return (
        X_train,
        y_train,
        meta_train,
        X_val,
        y_val,
        meta_val,
        X_test,
        y_test,
        meta_test,
        asdict(report),
    )


def load_and_split_data(
    features_path: str | Path = "data/processed/features.csv",
    targets_path: str | Path = "data/processed/targets.csv",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> tuple[
    pd.DataFrame,
    pd.Series,
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.DataFrame,
    dict[str, Any],
]:
    """Convenience helper to read processed CSVs from disk and partition chronologically."""
    f_path = Path(features_path)
    t_path = Path(targets_path)

    if not f_path.exists():
        raise FileNotFoundError(f"Features file not found at: {f_path}")
    if not t_path.exists():
        raise FileNotFoundError(f"Targets file not found at: {t_path}")

    features_df = pd.read_csv(f_path)
    targets_df = pd.read_csv(t_path)

    return chronological_split(
        features_df=features_df,
        targets_df=targets_df,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )


def main() -> None:
    """CLI runner to inspect chronological split statistics."""
    parser = argparse.ArgumentParser(description="Audit chronological dataset split.")
    parser.add_argument("--features", type=str, default="data/processed/features.csv")
    parser.add_argument("--targets", type=str, default="data/processed/targets.csv")
    args = parser.parse_args()

    _, _, _, _, _, _, _, _, _, report = load_and_split_data(args.features, args.targets)

    print("=" * 70)
    print(" CHRONOLOGICAL DATASET SPLIT REPORT ".center(70))
    print("=" * 70)
    print(f"Total Rows:              {report['total_rows']:,}")
    print(f"Feature Columns:         {report['feature_count']}")
    print(f"Temporal Order Verified: {report['temporal_order_verified']}")
    print("-" * 70)
    for name in ["train", "validation", "test"]:
        p = report[name]
        print(f"[{name.upper()}]")
        print(f"  Rows:        {p['row_count']:,} ({p['row_count'] / report['total_rows']:.1%})")
        print(f"  Timeline:    {p['start_timestamp']} -> {p['end_timestamp']}")
        print(f"  Normal:      {p['normal_count']:,}")
        print(f"  Threats:     {p['anomaly_count']:,} ({p['anomaly_prevalence']:.2%})")
        print(f"  Scenarios:   {p['scenario_counts']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
