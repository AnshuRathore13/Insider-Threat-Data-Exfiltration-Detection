"""Final Model Selection, Robustness, Threshold Sensitivity, and Scenario-3 Study for CMU-CERT r4.2.

Strictly preserves all existing models, processed datasets, synthetic pipeline artifacts,
and baseline reports. Writes all quantitative study outputs to:
    reports/cert_r42/leakage_audit/model_selection_results.json
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.data.cert_r42_ingest import SCENARIO_NAMES
from src.evaluation.cert_r42_evaluate import (
    _tune_binary_threat_threshold,
    compute_multiclass_metrics,
    split_chronological_cert,
    split_user_disjoint,
)
from src.evaluation.cost_evaluation import evaluate_precision_recall_at_k_curve
from src.models.cert_multiclass_model import CERTMultiClassXGBoost


OUT_DIR = Path("reports/cert_r42/leakage_audit")
OUT_DIR.mkdir(parents=True, exist_ok=True)

EXCL_B = [
    "http_job_site_count",
    "http_leak_site_count",
    "http_keylogger_site_count",
    "http_upload_site_count",
    "job_browse_plus_usb_flag",
]

EXCL_C = EXCL_B + [
    "usb_plus_after_hours_flag",
    "device_connect_without_file_copy_flag",
    "file_exe_count",
    "device_connect_count",
    "device_disconnect_count",
    "device_total_events",
    "unique_device_pcs",
    "first_device_hour",
    "last_device_hour",
    "after_hours_device_count",
    "user_device_connect_zscore",
    "user_usb_ratio_to_30d_mean",
    "after_hours_logon_count",
    "after_hours_logon_ratio",
    "after_hours_file_count",
    "after_hours_email_count",
    "after_hours_http_count",
    "after_hours_http_ratio",
    "after_hours_total_events",
    "after_hours_total_ratio",
    "external_email_count",
    "unique_external_email_domains",
    "external_recipient_ratio",
    "graph_new_pc_today_count",
    "graph_new_usb_pc_today_count",
    "graph_new_ext_domain_today_count",
    "graph_new_http_domain_today_count",
    "graph_new_http_domain_ratio",
]

PRE_DAY_CUTOFF_27 = [
    "day_of_week",
    "ldap_known_prior_month",
    "ldap_is_it_admin",
    "ldap_is_executive",
    "ldap_is_manager_or_sup",
    "ldap_fu_0",
    "ldap_fu_1",
    "ldap_fu_2",
    "ldap_fu_3",
    "ldap_fu_4",
    "ldap_fu_5",
    "ldap_fu_6",
    "user_prior_active_days",
    "days_since_prev_activity",
    "user_prior_ever_used_usb",
    "user_prior_ever_after_hours_logon",
    "user_prior_7d_device_connects",
    "user_prior_30d_mean_device_connect",
    "user_prior_30d_mean_after_hours",
    "user_prior_30d_mean_email",
    "user_prior_30d_mean_http",
    "user_prior_30d_mean_logon",
    "user_prior_30d_mean_file_copy",
    "graph_user_pc_degree",
    "graph_user_usb_pc_degree",
    "graph_user_ext_domain_degree",
    "graph_user_http_domain_degree",
]

BUDGET_RATIOS = [0.0025, 0.005, 0.01, 0.02, 0.05]


def wilson_ci_95(k: int, n: int) -> list[float]:
    """Return 95% Wilson score confidence interval [low, high] for proportion k / n."""
    if n <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return [float(max(0.0, center - half)), float(min(1.0, center + half))]


def verify_experiment_b_integrity(
    features_df: pd.DataFrame,
    targets_df: pd.DataFrame,
    exp1_split: dict[str, Any],
    exp2_split: dict[str, Any],
) -> dict[str, Any]:
    """Verify Experiment B feature list, zero answer-key leakage, and split integrity."""
    with open("reports/cert_r42/feature_documentation.json", "r", encoding="utf-8") as f:
        feat_doc = json.load(f)

    all_cols = list(features_df.columns)
    kept_b = [c for c in all_cols if c not in set(EXCL_B)]
    prohibited_cols = set(feat_doc.get("excluded_prohibited_columns", []))
    target_cols = set(targets_df.columns)

    leakage_overlap_prohibited = sorted(set(kept_b) & prohibited_cols)
    leakage_overlap_targets = sorted(set(kept_b) & target_cols)

    # Split integrity checks
    tr_u = set(exp1_split["meta_train"]["user_id"].unique())
    va_u = set(exp1_split["meta_val"]["user_id"].unique())
    te_u = set(exp1_split["meta_test"]["user_id"].unique())

    tr_d = exp2_split["meta_train"]["date"].astype(str)
    va_d = exp2_split["meta_val"]["date"].astype(str)
    te_d = exp2_split["meta_test"]["date"].astype(str)

    return {
        "row_count_alignment": len(features_df) == len(targets_df),
        "total_baseline_features": len(all_cols),
        "experiment_b_feature_count": len(kept_b),
        "experiment_b_excluded_count": len(EXCL_B),
        "experiment_b_excluded_columns": EXCL_B,
        "experiment_b_kept_features": kept_b,
        "prohibited_column_overlap": leakage_overlap_prohibited,
        "target_column_overlap": leakage_overlap_targets,
        "zero_answer_key_leakage_verified": (len(leakage_overlap_prohibited) == 0 and len(leakage_overlap_targets) == 0),
        "tuning_leakage_controls": {
            "feature_exclusion_source": "Pre-specified domain indicator exclusion list (no test metrics used)",
            "imputer_fit_scope": "Training split only (SimpleImputer median)",
            "early_stopping_scope": "Validation split only (mlogloss, merror)",
            "weight_power_selection_scope": "Validation macro_f1 only over {0.5, 1.0}",
            "threshold_tuning_scope": "Validation probabilities/labels only",
        },
        "exp1_user_disjoint_verified": {
            "train_users": len(tr_u),
            "val_users": len(va_u),
            "test_users": len(te_u),
            "train_val_overlap": len(tr_u & va_u),
            "train_test_overlap": len(tr_u & te_u),
            "val_test_overlap": len(va_u & te_u),
        },
        "exp2_chronological_verified": {
            "train_range": [str(tr_d.min()), str(tr_d.max())],
            "val_range": [str(va_d.min()), str(va_d.max())],
            "test_range": [str(te_d.min()), str(te_d.max())],
            "strict_order": bool(str(tr_d.max()) < str(va_d.min()) and str(va_d.max()) < str(te_d.min())),
        },
    }


def train_and_evaluate_variant(
    variant_name: str,
    split_name: str,
    split_bundle: dict[str, Any],
    excluded_cols: list[str],
    class_weight_mode: str = "balanced",
    forced_weight_power: float | None = None,
) -> dict[str, Any]:
    """Fit 4-class XGBoost strictly on train/val and return metrics, P@K/R@K, and probs."""
    t0 = time.time()
    all_cols = list(split_bundle["X_train"].columns)
    kept_cols = [c for c in all_cols if c not in set(excluded_cols)]

    X_tr = split_bundle["X_train"][kept_cols]
    y_tr = split_bundle["y_train"].values.astype(int)
    X_va = split_bundle["X_val"][kept_cols]
    y_va = split_bundle["y_val"].values.astype(int)
    X_te = split_bundle["X_test"][kept_cols]
    y_te = split_bundle["y_test"].values.astype(int)

    candidates = [forced_weight_power] if forced_weight_power is not None else [0.5, 1.0]
    if class_weight_mode == "none":
        candidates = [1.0]

    best_clf: CERTMultiClassXGBoost | None = None
    best_val_f1 = -1.0
    best_wp = 1.0
    val_selection_log: list[dict[str, Any]] = []

    for wp in candidates:
        cand = CERTMultiClassXGBoost(
            n_estimators=250,
            max_depth=5,
            learning_rate=0.06,
            class_weight_mode=class_weight_mode,
            weight_power=float(wp),
            random_state=42,
            n_jobs=-1,
        )
        cand.fit(X_tr, y_tr, X_val=X_va, y_val=y_va, early_stopping_rounds=25)
        va_preds = np.argmax(cand.predict_proba(X_va), axis=1)
        m_f1 = float(f1_score(y_va, va_preds, labels=[0, 1, 2, 3], average="macro", zero_division=0))
        val_selection_log.append({
            "weight_power": float(wp),
            "val_macro_f1": m_f1,
            "best_iteration": cand.best_iteration,
            "class_weights_summary": cand.class_weights_summary,
        })
        if m_f1 > best_val_f1:
            best_val_f1 = m_f1
            best_clf = cand
            best_wp = float(wp)

    assert best_clf is not None
    va_probs = best_clf.predict_proba(X_va)
    va_threat = 1.0 - va_probs[:, 0]
    bin_thresh, va_bin_f1 = _tune_binary_threat_threshold(y_va, va_threat)

    te_probs = best_clf.predict_proba(X_te)
    te_preds = np.argmax(te_probs, axis=1).astype(int)
    te_threat = 1.0 - te_probs[:, 0]
    metrics = compute_multiclass_metrics(
        y_true=y_te,
        probs_4=te_probs,
        y_pred_4=te_preds,
        binary_threshold=bin_thresh,
    )

    y_te_bin = (y_te > 0).astype(int)
    pk_rk_curve = evaluate_precision_recall_at_k_curve(
        y_true=y_te_bin,
        y_scores=te_threat,
        budget_ratios=BUDGET_RATIOS,
    )

    gain_dict = best_clf.model.get_booster().get_score(importance_type="gain")
    top_gain = sorted(
        (
            {"feature": kept_cols[int(k[1:])], "gain": float(v)}
            for k, v in gain_dict.items()
            if k.startswith("f") and k[1:].isdigit()
        ),
        key=lambda x: x["gain"],
        reverse=True,
    )[:15]

    elapsed = round(time.time() - t0, 1)
    print(
        f"[+] {variant_name} | {split_name} | feats={len(kept_cols)} | wp={best_wp} "
        f"| iter={best_clf.best_iteration} | MacroF1={metrics['macro_f1']:.4f} "
        f"| BinPR-AUC={metrics['derived_binary_threat_argmax']['pr_auc']:.4f} | {elapsed}s",
        flush=True,
    )

    return {
        "variant": variant_name,
        "split": split_name,
        "feature_count": len(kept_cols),
        "excluded_feature_count": len(excluded_cols),
        "excluded_features": excluded_cols,
        "weight_power_selected": best_wp,
        "best_iteration": best_clf.best_iteration,
        "val_selection_log": val_selection_log,
        "val_binary_threshold": float(bin_thresh),
        "val_binary_f1": float(va_bin_f1),
        "metrics": metrics,
        "precision_recall_at_k": pk_rk_curve,
        "top_gain_features": top_gain,
        "elapsed_s": elapsed,
        "_va_probs": va_probs,
        "_te_probs": te_probs,
    }


def analyze_why_b_beats_a(
    split_bundle: dict[str, Any],
    res_a: dict[str, Any],
    res_b: dict[str, Any],
) -> dict[str, Any]:
    """Quantify why removing the 5 scenario URL/composite indicators improves B over A."""
    X_te = split_bundle["X_test"]
    y_te = split_bundle["y_test"].values.astype(int)
    pred_a = np.argmax(res_a["_te_probs"], axis=1).astype(int)
    pred_b = np.argmax(res_b["_te_probs"], axis=1).astype(int)

    fp_a_mask = (y_te == 0) & (pred_a > 0)
    fp_b_mask = (y_te == 0) & (pred_b > 0)
    fp_a_only = (y_te == 0) & (pred_a > 0) & (pred_b == 0)

    proxy_trigger_on_fp_a = {
        col: int((X_te.loc[fp_a_mask, col].values > 0).sum())
        for col in EXCL_B
    }
    proxy_trigger_on_fp_a_only = {
        col: int((X_te.loc[fp_a_only, col].values > 0).sum())
        for col in EXCL_B
    }

    return {
        "a_weight_power": res_a["weight_power_selected"],
        "b_weight_power": res_b["weight_power_selected"],
        "a_best_iteration": res_a["best_iteration"],
        "b_best_iteration": res_b["best_iteration"],
        "a_normal_false_positives": int(fp_a_mask.sum()),
        "b_normal_false_positives": int(fp_b_mask.sum()),
        "normal_fps_eliminated_by_b": int(fp_a_only.sum()),
        "proxy_counts_among_a_fps": proxy_trigger_on_fp_a,
        "proxy_counts_among_fps_eliminated_by_b": proxy_trigger_on_fp_a_only,
        "a_normal_fp_to_class": {str(c): int(((y_te == 0) & (pred_a == c)).sum()) for c in (1, 2, 3)},
        "b_normal_fp_to_class": {str(c): int(((y_te == 0) & (pred_b == c)).sum()) for c in (1, 2, 3)},
    }


def _eval_multiclass_threshold_rule(
    y_true: np.ndarray,
    probs_4: np.ndarray,
    rule_name: str,
    y_pred: np.ndarray,
    details: dict[str, Any],
) -> dict[str, Any]:
    """Compute alert volume, binary FP/FN, Macro F1, and per-scenario detection rate."""
    y_bin_true = (y_true > 0).astype(int)
    y_bin_pred = (y_pred > 0).astype(int)
    cm_bin = confusion_matrix(y_bin_true, y_bin_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(x) for x in cm_bin.ravel())

    rec_per_cls = recall_score(y_true, y_pred, labels=[0, 1, 2, 3], average=None, zero_division=0)
    f1_per_cls = f1_score(y_true, y_pred, labels=[0, 1, 2, 3], average=None, zero_division=0)

    return {
        "rule": rule_name,
        "details": details,
        "alert_volume": int(y_bin_pred.sum()),
        "alert_rate_pct": float(100.0 * y_bin_pred.mean()),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "binary_precision": float(precision_score(y_bin_true, y_bin_pred, zero_division=0)),
        "binary_recall": float(recall_score(y_bin_true, y_bin_pred, zero_division=0)),
        "binary_f1": float(f1_score(y_bin_true, y_bin_pred, zero_division=0)),
        "macro_f1": float(np.mean(f1_per_cls)),
        "scenario_detection_rates": {
            "normal_specificity": float(rec_per_cls[0]),
            "scenario_1_recall": float(rec_per_cls[1]),
            "scenario_2_recall": float(rec_per_cls[2]),
            "scenario_3_recall": float(rec_per_cls[3]),
        },
        "per_class_f1": {SCENARIO_NAMES[i]: float(f1_per_cls[i]) for i in range(4)},
        "confusion_matrix_4x4": confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3]).tolist(),
    }


def evaluate_threshold_sensitivity_b(
    split_bundle: dict[str, Any],
    res_b: dict[str, Any],
) -> list[dict[str, Any]]:
    """Compare argmax vs. multiple validation-tuned threshold rules on Experiment B."""
    y_va = split_bundle["y_val"].values.astype(int)
    y_te = split_bundle["y_test"].values.astype(int)
    va_probs = res_b["_va_probs"]
    te_probs = res_b["_te_probs"]

    va_threat = 1.0 - va_probs[:, 0]
    te_threat = 1.0 - te_probs[:, 0]

    def gated_pred(probs: np.ndarray, t: float) -> np.ndarray:
        threat_score = 1.0 - probs[:, 0]
        sub_cls = 1 + np.argmax(probs[:, 1:], axis=1)
        return np.where(threat_score >= t, sub_cls, 0).astype(int)

    rows: list[dict[str, Any]] = []

    # 1. Standard 4-class argmax
    pred_argmax = np.argmax(te_probs, axis=1).astype(int)
    rows.append(
        _eval_multiclass_threshold_rule(
            y_te,
            te_probs,
            "1. Standard Argmax (argmax_c P(c))",
            pred_argmax,
            {"tuned_on": "none"},
        )
    )

    # 2. Validation-tuned Binary Threat Gate maximizing Val Binary F1
    t_bin_f1, va_bin_f1 = _tune_binary_threat_threshold(y_va, va_threat)
    rows.append(
        _eval_multiclass_threshold_rule(
            y_te,
            te_probs,
            "2. Val-Tuned Binary F1 Gate (1 - P0 >= t_bin)",
            gated_pred(te_probs, t_bin_f1),
            {"tuned_on": "val_binary_f1", "threshold": float(t_bin_f1), "val_binary_f1": float(va_bin_f1)},
        )
    )

    # 3. Validation-tuned Gate maximizing Val 4-class Macro F1
    cand_grid = np.unique(
        np.concatenate([
            np.linspace(0.05, 0.98, 94),
            np.quantile(va_threat, np.linspace(0.95, 0.9995, 40)),
        ])
    )
    best_t_macro, best_va_macro = 0.50, -1.0
    for t in cand_grid:
        vp = gated_pred(va_probs, float(t))
        mf1 = float(f1_score(y_va, vp, labels=[0, 1, 2, 3], average="macro", zero_division=0))
        if mf1 > best_va_macro:
            best_va_macro = mf1
            best_t_macro = float(t)
    rows.append(
        _eval_multiclass_threshold_rule(
            y_te,
            te_probs,
            "3. Val-Tuned Macro-F1 Gate (1 - P0 >= t_macro)",
            gated_pred(te_probs, best_t_macro),
            {"tuned_on": "val_macro_f1", "threshold": float(best_t_macro), "val_macro_f1": float(best_va_macro)},
        )
    )

    # 4. Validation-calibrated High-Recall Operating Point (val p99.0 = ~1.0% alert budget)
    t_va_top1pct = float(np.quantile(va_threat, 0.990))
    rows.append(
        _eval_multiclass_threshold_rule(
            y_te,
            te_probs,
            "4. Val Top-1.0% Alert Budget Threshold (val q=0.990)",
            gated_pred(te_probs, t_va_top1pct),
            {"tuned_on": "val_quantile_0.990", "threshold": t_va_top1pct},
        )
    )

    # 5. Validation-calibrated Tighter Triage Budget (val p99.5 = ~0.5% alert budget)
    t_va_top05pct = float(np.quantile(va_threat, 0.995))
    rows.append(
        _eval_multiclass_threshold_rule(
            y_te,
            te_probs,
            "5. Val Top-0.5% Alert Budget Threshold (val q=0.995)",
            gated_pred(te_probs, t_va_top05pct),
            {"tuned_on": "val_quantile_0.995", "threshold": t_va_top05pct},
        )
    )

    return rows


def run_scenario3_resampling_and_weighting_study(
    split_name: str,
    split_bundle: dict[str, Any],
) -> dict[str, Any]:
    """Separately evaluate weighting and training-only resampling on Model B for Scenario 3."""
    all_cols = list(split_bundle["X_train"].columns)
    kept_cols = [c for c in all_cols if c not in set(EXCL_B)]
    y_tr = split_bundle["y_train"].values.astype(int)
    y_va = split_bundle["y_val"].values.astype(int)
    y_te = split_bundle["y_test"].values.astype(int)

    support_by_split = {
        "train": {SCENARIO_NAMES[c]: int((y_tr == c).sum()) for c in range(4)},
        "val": {SCENARIO_NAMES[c]: int((y_va == c).sum()) for c in range(4)},
        "test": {SCENARIO_NAMES[c]: int((y_te == c).sum()) for c in range(4)},
    }

    experiments: list[dict[str, Any]] = []

    configs = [
        ("unweighted_none", "none", 1.0, False),
        ("balanced_wp_0.5", "balanced", 0.5, False),
        ("balanced_wp_1.0", "balanced", 1.0, False),
        ("train_only_oversample_s1_s3_floor150_unweighted", "none", 1.0, True),
    ]

    for label, cw_mode, wp, do_resample in configs:
        X_tr_use = split_bundle["X_train"][kept_cols].copy()
        y_tr_use = y_tr.copy()

        if do_resample:
            rng = np.random.default_rng(42)
            extra_idx: list[np.ndarray] = [np.arange(len(y_tr_use))]
            for rare_cls, target_floor in [(1, 150), (3, 150)]:
                cls_idx = np.where(y_tr_use == rare_cls)[0]
                if 0 < len(cls_idx) < target_floor:
                    needed = target_floor - len(cls_idx)
                    extra_idx.append(rng.choice(cls_idx, size=needed, replace=True))
            comb_idx = np.concatenate(extra_idx)
            rng.shuffle(comb_idx)
            X_tr_use = X_tr_use.iloc[comb_idx].reset_index(drop=True)
            y_tr_use = y_tr_use[comb_idx]

        clf = CERTMultiClassXGBoost(
            n_estimators=250,
            max_depth=5,
            learning_rate=0.06,
            class_weight_mode=cw_mode,
            weight_power=wp,
            random_state=42,
            n_jobs=-1,
        )
        clf.fit(
            X_tr_use,
            y_tr_use,
            X_val=split_bundle["X_val"][kept_cols],
            y_val=y_va,
            early_stopping_rounds=25,
        )
        te_probs = clf.predict_proba(split_bundle["X_test"][kept_cols])
        te_preds = np.argmax(te_probs, axis=1).astype(int)
        m = compute_multiclass_metrics(y_true=y_te, probs_4=te_probs, y_pred_4=te_preds)

        s3_sup = m["per_class"]["Scenario 3 - IT Sabotage"]["support"]
        s3_rec = m["per_class"]["Scenario 3 - IT Sabotage"]["recall"]
        s3_tp = int(round(s3_rec * s3_sup))
        s3_prec = m["per_class"]["Scenario 3 - IT Sabotage"]["precision"]
        s3_f1 = m["per_class"]["Scenario 3 - IT Sabotage"]["f1"]
        s3_prauc = m["per_class"]["Scenario 3 - IT Sabotage"]["pr_auc"]

        experiments.append({
            "strategy": label,
            "train_rows": int(len(y_tr_use)),
            "train_s3_count": int((y_tr_use == 3).sum()),
            "best_iteration": clf.best_iteration,
            "macro_f1": m["macro_f1"],
            "binary_pr_auc": m["derived_binary_threat_argmax"]["pr_auc"],
            "s1_f1": m["per_class"]["Scenario 1 - Data Exfiltration"]["f1"],
            "s2_f1": m["per_class"]["Scenario 2 - Intellectual Property Theft"]["f1"],
            "s3_tp": s3_tp,
            "s3_support": s3_sup,
            "s3_precision": s3_prec,
            "s3_recall": s3_rec,
            "s3_recall_wilson_95ci": wilson_ci_95(s3_tp, s3_sup),
            "s3_f1": s3_f1,
            "s3_pr_auc": s3_prauc,
            "confusion_matrix_4x4": m["confusion_matrix_4x4"],
        })

    return {
        "split": split_name,
        "class_support_by_partition": support_by_split,
        "experiments": experiments,
    }


def _strip_private(res: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in res.items() if not k.startswith("_")}


def main() -> None:
    print("[*] Loading processed CERT r4.2 features and targets (read-only)...", flush=True)
    features_df = pd.read_parquet("data/processed/cert_r42/features.parquet")
    targets_df = pd.read_parquet("data/processed/cert_r42/targets.parquet")

    exp1_split = split_user_disjoint(features_df, targets_df, random_state=42)
    exp2_split = split_chronological_cert(features_df, targets_df)

    print("[*] Section 1: Verifying Experiment B integrity...", flush=True)
    b_verification = verify_experiment_b_integrity(features_df, targets_df, exp1_split, exp2_split)

    all_cols = list(features_df.columns)
    excl_d = [c for c in all_cols if c not in set(PRE_DAY_CUTOFF_27)]

    print("[*] Section 2: Running A, B, C, and D across Exp 1 (User-Disjoint) and Exp 2 (Chronological)...", flush=True)
    raw_runs: dict[str, dict[str, dict[str, Any]]] = {}
    for split_key, split_label, split_bundle in [
        ("exp1_user_disjoint", "Experiment 1: User-Disjoint", exp1_split),
        ("exp2_chronological", "Experiment 2: Chronological", exp2_split),
    ]:
        raw_runs[split_key] = {
            "A_original_94": train_and_evaluate_variant("A_original_94", split_label, split_bundle, []),
            "B_no_5_url_composite": train_and_evaluate_variant("B_no_5_url_composite", split_label, split_bundle, EXCL_B),
            "C_no_33_signatures": train_and_evaluate_variant("C_no_33_signatures", split_label, split_bundle, EXCL_C),
            "D_pre_day_27": train_and_evaluate_variant("D_pre_day_27", split_label, split_bundle, excl_d),
        }

    # Check reproducibility of A vs baseline evaluation_report.json and B vs leakage_audit_results.json
    archive_a_eval = Path("archive/cert_r42/experiments/experiment_A_original/evaluation_report.json")
    baseline_a_path = archive_a_eval if archive_a_eval.exists() else Path("reports/cert_r42/evaluation_report.json")
    with open(baseline_a_path, "r", encoding="utf-8") as f:
        eval_report = json.load(f)
    with open("reports/cert_r42/leakage_audit/leakage_audit_results.json", "r", encoding="utf-8") as f:
        audit_report = json.load(f)
    with open("reports/cert_r42/evaluation_report.json", "r", encoding="utf-8") as f:
        active_b_report = json.load(f) if Path("reports/cert_r42/evaluation_report.json").exists() else {}

    repro_summary: dict[str, Any] = {}
    for split_key, report_key in [
        ("exp1_user_disjoint", "experiment_1_user_disjoint"),
        ("exp2_chronological", "experiment_2_chronological"),
    ]:
        saved_a = eval_report[report_key]["xgboost_multiclass_metrics"]
        fresh_a = raw_runs[split_key]["A_original_94"]["metrics"]
        saved_b = audit_report["ablation_experiments"]["B_no_url_scenario_indicators"][split_key]["metrics"]
        fresh_b = raw_runs[split_key]["B_no_5_url_composite"]["metrics"]
        entry = {
            "A_macro_f1_diff_vs_archived_baseline": abs(fresh_a["macro_f1"] - saved_a["macro_f1"]),
            "A_confusion_matrix_exact_match": fresh_a["confusion_matrix_4x4"] == saved_a["confusion_matrix_4x4"],
            "B_macro_f1_diff_vs_leakage_audit": abs(fresh_b["macro_f1"] - saved_b["macro_f1"]),
            "B_binary_pr_auc_diff_vs_leakage_audit": abs(
                fresh_b["derived_binary_threat_argmax"]["pr_auc"]
                - saved_b["derived_binary_threat_argmax"]["pr_auc"]
            ),
            "B_confusion_matrix_exact_match": fresh_b["confusion_matrix_4x4"] == saved_b["confusion_matrix_4x4"],
        }
        if active_b_report.get("model_variant") == "Experiment B (89 features)":
            act_b = active_b_report[report_key]["xgboost_multiclass_metrics"]
            entry["B_macro_f1_diff_vs_active_eval_report"] = abs(fresh_b["macro_f1"] - act_b["macro_f1"])
            entry["B_active_eval_cm_exact_match"] = fresh_b["confusion_matrix_4x4"] == act_b["confusion_matrix_4x4"]
        repro_summary[split_key] = entry

    print("[*] Section 2b: Quantifying why B improves over A...", flush=True)
    why_b_beats_a = {
        "exp1_user_disjoint": analyze_why_b_beats_a(
            exp1_split,
            raw_runs["exp1_user_disjoint"]["A_original_94"],
            raw_runs["exp1_user_disjoint"]["B_no_5_url_composite"],
        ),
        "exp2_chronological": analyze_why_b_beats_a(
            exp2_split,
            raw_runs["exp2_chronological"]["A_original_94"],
            raw_runs["exp2_chronological"]["B_no_5_url_composite"],
        ),
    }

    print("[*] Section 3: Evaluating validation-tuned threshold sensitivity on Experiment B...", flush=True)
    threshold_sensitivity = {
        "exp1_user_disjoint": evaluate_threshold_sensitivity_b(
            exp1_split,
            raw_runs["exp1_user_disjoint"]["B_no_5_url_composite"],
        ),
        "exp2_chronological": evaluate_threshold_sensitivity_b(
            exp2_split,
            raw_runs["exp2_chronological"]["B_no_5_url_composite"],
        ),
    }

    print("[*] Section 4: Evaluating Scenario 3 sample-size & train-only resampling/weighting...", flush=True)
    scenario3_study = {
        "exp1_user_disjoint": run_scenario3_resampling_and_weighting_study("Experiment 1: User-Disjoint", exp1_split),
        "exp2_chronological": run_scenario3_resampling_and_weighting_study("Experiment 2: Chronological", exp2_split),
    }

    stripped_runs = {
        split_k: {var_k: _strip_private(var_v) for var_k, var_v in split_v.items()}
        for split_k, split_v in raw_runs.items()
    }

    payload = {
        "experiment_b_verification": b_verification,
        "independent_reproducibility": repro_summary,
        "ablation_comparison": stripped_runs,
        "why_b_improves_over_a": why_b_beats_a,
        "threshold_sensitivity_b": threshold_sensitivity,
        "scenario_3_sample_size_study": scenario3_study,
    }

    out_json = OUT_DIR / "model_selection_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[+] Saved complete model selection study -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
