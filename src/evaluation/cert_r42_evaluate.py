"""End-to-End Multi-Class Training, Dual-Protocol Evaluation, and SHAP Reporting for CERT r4.2.

Executes two strictly separate evaluation protocols on the Policy B user-day dataset:
1. Experiment 1: Scenario-Stratified User-Disjoint Evaluation (generalization to unseen users).
2. Experiment 2: Strict Chronological Evaluation (temporal generalization with zero record shuffling).

Evaluates:
- Four-Class XGBoost (`multi:softprob`, `num_class=4`)
- Independent Normal-Trained Isolation Forest
- Validated Dual-Layer Ensemble (`w * P_xgb(threat) + (1 - w) * iso_norm`)
- Multi-Class TreeSHAP global, class-specific, and local alert attributions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedShuffleSplit

from src.data.cert_r42_ingest import SCENARIO_NAMES
from src.evaluation.cost_evaluation import evaluate_precision_recall_at_k_curve
from src.evaluation.metrics import compute_precision_at_k
from src.features.cert_r42_features import EXPERIMENT_B_EXCLUDED_FEATURES, select_experiment_b_features
from src.models.cert_explainability import CERTMultiClassExplainer
from src.models.cert_multiclass_model import CERTDualLayerEnsemble, CERTMultiClassXGBoost
from src.models.isolation_forest_model import IsolationForestThreatDetector
from src.visualization.cert_plots import generate_all_cert_visual_metrics
from src.visualization.shap_plots import plot_precision_at_k_curve


def split_user_disjoint(
    features_df: pd.DataFrame,
    targets_df: pd.DataFrame,
    train_size: float = 0.60,
    val_size: float = 0.20,
    test_size: float = 0.20,
    random_state: int = 42,
) -> dict[str, Any]:
    """Partition user-days strictly by user_id stratified by each user's scenario class."""
    if not abs((train_size + val_size + test_size) - 1.0) < 1e-6:
        raise ValueError("Split sizes must sum to 1.0.")

    user_class = (
        targets_df.groupby("user_id")["scenario_id"]
        .max()
        .reset_index()
        .sort_values("user_id")
        .reset_index(drop=True)
    )

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=(val_size + test_size), random_state=random_state)
    tr_idx, vt_idx = next(sss1.split(user_class["user_id"], user_class["scenario_id"]))
    train_users = set(user_class.iloc[tr_idx]["user_id"].tolist())

    vt_df = user_class.iloc[vt_idx].reset_index(drop=True)
    val_frac_of_vt = val_size / (val_size + test_size)
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=(1.0 - val_frac_of_vt), random_state=random_state)
    va_sub, te_sub = next(sss2.split(vt_df["user_id"], vt_df["scenario_id"]))
    val_users = set(vt_df.iloc[va_sub]["user_id"].tolist())
    test_users = set(vt_df.iloc[te_sub]["user_id"].tolist())

    # Strict disjointness verification
    assert len(train_users & val_users) == 0
    assert len(train_users & test_users) == 0
    assert len(val_users & test_users) == 0

    m_tr = targets_df["user_id"].isin(train_users).values
    m_va = targets_df["user_id"].isin(val_users).values
    m_te = targets_df["user_id"].isin(test_users).values

    return {
        "X_train": features_df.loc[m_tr].reset_index(drop=True),
        "y_train": targets_df.loc[m_tr, "scenario_id"].astype(int).reset_index(drop=True),
        "meta_train": targets_df.loc[m_tr].reset_index(drop=True),
        "X_val": features_df.loc[m_va].reset_index(drop=True),
        "y_val": targets_df.loc[m_va, "scenario_id"].astype(int).reset_index(drop=True),
        "meta_val": targets_df.loc[m_va].reset_index(drop=True),
        "X_test": features_df.loc[m_te].reset_index(drop=True),
        "y_test": targets_df.loc[m_te, "scenario_id"].astype(int).reset_index(drop=True),
        "meta_test": targets_df.loc[m_te].reset_index(drop=True),
        "split_info": {
            "protocol": "Experiment 1: Scenario-Stratified User-Disjoint Split",
            "train_users": len(train_users),
            "val_users": len(val_users),
            "test_users": len(test_users),
            "disjoint_verified": True,
            "excluded_users": 0,
        },
    }


def split_chronological_cert(
    features_df: pd.DataFrame,
    targets_df: pd.DataFrame,
    train_end_date: str = "2010-11-30",
    val_end_date: str = "2011-01-31",
) -> dict[str, Any]:
    """Partition user-days strictly by calendar date without moving records for balance."""
    dates = targets_df["date"].astype(str)
    m_tr = (dates <= train_end_date).values
    m_va = ((dates > train_end_date) & (dates <= val_end_date)).values
    m_te = (dates > val_end_date).values

    if not (m_tr.any() and m_va.any() and m_te.any()):
        raise ValueError("Chronological cutoffs produced an empty partition.")

    tr_max = str(dates[m_tr].max())
    va_min, va_max = str(dates[m_va].min()), str(dates[m_va].max())
    te_min = str(dates[m_te].min())
    assert tr_max < va_min and va_max < te_min

    return {
        "X_train": features_df.loc[m_tr].reset_index(drop=True),
        "y_train": targets_df.loc[m_tr, "scenario_id"].astype(int).reset_index(drop=True),
        "meta_train": targets_df.loc[m_tr].reset_index(drop=True),
        "X_val": features_df.loc[m_va].reset_index(drop=True),
        "y_val": targets_df.loc[m_va, "scenario_id"].astype(int).reset_index(drop=True),
        "meta_val": targets_df.loc[m_va].reset_index(drop=True),
        "X_test": features_df.loc[m_te].reset_index(drop=True),
        "y_test": targets_df.loc[m_te, "scenario_id"].astype(int).reset_index(drop=True),
        "meta_test": targets_df.loc[m_te].reset_index(drop=True),
        "split_info": {
            "protocol": "Experiment 2: Strict Chronological Split",
            "train_range": f"{dates[m_tr].min()} -> {tr_max}",
            "val_range": f"{va_min} -> {va_max}",
            "test_range": f"{te_min} -> {dates[m_te].max()}",
            "temporal_order_verified": True,
        },
    }


def compute_multiclass_metrics(
    y_true: np.ndarray,
    probs_4: np.ndarray,
    y_pred_4: Optional[np.ndarray] = None,
    binary_threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute full 4-class and derived binary threat metrics."""
    y_t = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs_4, dtype=float)
    y_p = np.argmax(probs, axis=1).astype(int) if y_pred_4 is None else np.asarray(y_pred_4, dtype=int)

    cm = confusion_matrix(y_t, y_p, labels=[0, 1, 2, 3])
    prec_c, rec_c, f1_c, sup_c = precision_recall_fscore_support(
        y_t, y_p, labels=[0, 1, 2, 3], zero_division=0
    )

    per_class: dict[str, Any] = {}
    roc_ovr: dict[str, Optional[float]] = {}
    pr_auc_per_class: dict[str, Optional[float]] = {}

    for cls_id in range(4):
        name = SCENARIO_NAMES[cls_id]
        y_bin_c = (y_t == cls_id).astype(int)
        if len(np.unique(y_bin_c)) == 2:
            roc_val: Optional[float] = float(roc_auc_score(y_bin_c, probs[:, cls_id]))
            pr_val: Optional[float] = float(average_precision_score(y_bin_c, probs[:, cls_id]))
        else:
            roc_val = None
            pr_val = None
        roc_ovr[name] = roc_val
        pr_auc_per_class[name] = pr_val
        per_class[name] = {
            "class_id": cls_id,
            "precision": float(prec_c[cls_id]),
            "recall": float(rec_c[cls_id]),
            "f1": float(f1_c[cls_id]),
            "support": int(sup_c[cls_id]),
            "ovr_roc_auc": roc_val,
            "pr_auc": pr_val,
        }

    valid_rocs = [v for v in roc_ovr.values() if v is not None]
    macro_roc_ovr = float(np.mean(valid_rocs)) if valid_rocs else None

    # Multi-class log loss (clip probs safely for numerical stability)
    probs_clipped = np.clip(probs, 1e-12, 1.0)
    probs_clipped = probs_clipped / probs_clipped.sum(axis=1, keepdims=True)
    mlogloss = float(log_loss(y_t, probs_clipped, labels=[0, 1, 2, 3]))

    # Binary threat metrics derived from 4-class predictions & overall_threat_probability
    y_bin_true = (y_t > 0).astype(int)
    threat_prob = 1.0 - probs[:, 0]
    y_bin_argmax = (y_p > 0).astype(int)
    y_bin_thresh = (threat_prob >= binary_threshold).astype(int)

    bin_roc = float(roc_auc_score(y_bin_true, threat_prob)) if len(np.unique(y_bin_true)) == 2 else None
    bin_pr = float(average_precision_score(y_bin_true, threat_prob)) if len(np.unique(y_bin_true)) == 2 else None

    return {
        "sample_count": int(len(y_t)),
        "accuracy": float(accuracy_score(y_t, y_p)),
        "macro_precision": float(precision_score(y_t, y_p, labels=[0, 1, 2, 3], average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_t, y_p, labels=[0, 1, 2, 3], average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_t, y_p, labels=[0, 1, 2, 3], average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_t, y_p, labels=[0, 1, 2, 3], average="weighted", zero_division=0)),
        "multiclass_log_loss": mlogloss,
        "macro_ovr_roc_auc": macro_roc_ovr,
        "confusion_matrix_4x4": cm.tolist(),
        "per_class": per_class,
        "derived_binary_threat_argmax": {
            "precision": float(precision_score(y_bin_true, y_bin_argmax, zero_division=0)),
            "recall": float(recall_score(y_bin_true, y_bin_argmax, zero_division=0)),
            "f1": float(f1_score(y_bin_true, y_bin_argmax, zero_division=0)),
            "roc_auc": bin_roc,
            "pr_auc": bin_pr,
        },
        "derived_binary_threat_tuned_threshold": {
            "threshold": float(binary_threshold),
            "precision": float(precision_score(y_bin_true, y_bin_thresh, zero_division=0)),
            "recall": float(recall_score(y_bin_true, y_bin_thresh, zero_division=0)),
            "f1": float(f1_score(y_bin_true, y_bin_thresh, zero_division=0)),
        },
    }


def _tune_binary_threat_threshold(y_val: np.ndarray, val_scores: np.ndarray) -> tuple[float, float]:
    y_bin = (np.asarray(y_val, dtype=int) > 0).astype(int)
    scores = np.asarray(val_scores, dtype=float)
    candidates = np.unique(np.concatenate([
        np.linspace(0.05, 0.95, 37),
        np.quantile(scores, np.linspace(0.90, 0.999, 25)),
    ]))
    best_t, best_f1 = 0.5, -1.0
    for t in candidates:
        preds = (scores >= t).astype(int)
        f1 = float(f1_score(y_bin, preds, zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t, best_f1


def _plot_multiclass_confusion_matrix(cm: list[list[int]], title: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(cm, dtype=int)
    labels = ["Normal (0)", "Scen 1 (1)", "Scen 2 (2)", "Scen 3 (3)"]
    fig, ax = plt.subplots(figsize=(7.5, 6), dpi=150)
    sns.heatmap(arr, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Official Policy B Ground Truth")
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _plot_shap_bars(records: list[dict[str, Any]], key_val: str, title: str, output_path: Path, top_n: int = 12) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    top = list(reversed(records[:top_n]))
    names = [r["feature"] for r in top]
    vals = [r[key_val] for r in top]
    fig, ax = plt.subplots(figsize=(9, max(4.5, 0.42 * len(names))), dpi=150)
    ax.barh(names, vals, color="#1f77b4", alpha=0.9)
    ax.set_xlabel("Mean |TreeSHAP| (log-odds impact)")
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _evaluate_single_protocol(
    exp_name: str,
    split_bundle: dict[str, Any],
    models_out_dir: Path,
    figures_out_dir: Path,
    preds_out_path: Path,
) -> dict[str, Any]:
    """Train and evaluate 4-class XGBoost, IsoForest, Ensemble, and TreeSHAP on one protocol."""
    print(f"\n=== Running {exp_name}: {split_bundle['split_info']['protocol']} ===")
    X_tr, y_tr, meta_tr = split_bundle["X_train"], split_bundle["y_train"], split_bundle["meta_train"]
    X_va, y_va, meta_va = split_bundle["X_val"], split_bundle["y_val"], split_bundle["meta_val"]
    X_te, y_te, meta_te = split_bundle["X_test"], split_bundle["y_test"], split_bundle["meta_test"]

    y_tr_arr = y_tr.values.astype(int)
    y_va_arr = y_va.values.astype(int)
    y_te_arr = y_te.values.astype(int)
    y_tr_bin = (y_tr_arr > 0).astype(int)
    y_va_bin = (y_va_arr > 0).astype(int)
    y_te_bin = (y_te_arr > 0).astype(int)

    # 1. Fit 4-Class XGBoost (balanced sample weights with weight_power=0.5 sqrt smoothing vs full balanced:
    # let's test weight_power=0.5 vs 1.0 on validation macro_f1 / logloss strictly on validation!)
    best_xgb: Optional[CERTMultiClassXGBoost] = None
    best_val_macro_f1 = -1.0
    best_power = 1.0
    for wp in (0.5, 1.0):
        cand = CERTMultiClassXGBoost(
            n_estimators=250,
            max_depth=5,
            learning_rate=0.06,
            class_weight_mode="balanced",
            weight_power=wp,
            random_state=42,
            n_jobs=-1,
        )
        cand.fit(X_tr, y_tr_arr, X_val=X_va, y_val=y_va_arr, early_stopping_rounds=25)
        va_probs = cand.predict_proba(X_va)
        va_preds = np.argmax(va_probs, axis=1)
        m_f1 = float(f1_score(y_va_arr, va_preds, labels=[0, 1, 2, 3], average="macro", zero_division=0))
        if m_f1 > best_val_macro_f1:
            best_val_macro_f1 = m_f1
            best_xgb = cand
            best_power = wp

    assert best_xgb is not None
    xgb_clf = best_xgb
    print(f"    XGBoost selected weight_power={best_power} (Val Macro-F1={best_val_macro_f1:.4f}, best_iter={xgb_clf.best_iteration})")

    xgb_val_probs = xgb_clf.predict_proba(X_va)
    xgb_val_threat = 1.0 - xgb_val_probs[:, 0]
    xgb_bin_thresh, _ = _tune_binary_threat_threshold(y_va_arr, xgb_val_threat)

    # Optional validation-tuned high-recall quantile q=0.995 SOC alert-budget threshold
    val_q995_thresh = float(np.quantile(xgb_val_threat, 0.995))

    xgb_test_struct = xgb_clf.predict_structured(X_te)
    xgb_test_probs = xgb_test_struct[["prob_normal", "prob_scenario_1", "prob_scenario_2", "prob_scenario_3"]].values
    xgb_test_threat = xgb_test_struct["overall_threat_probability"].values

    xgb_metrics = compute_multiclass_metrics(
        y_true=y_te_arr,
        probs_4=xgb_test_probs,
        y_pred_4=xgb_test_struct["predicted_class_id"].values,
        binary_threshold=xgb_bin_thresh,
    )
    q995_bin_preds = (xgb_test_threat >= val_q995_thresh).astype(int)
    xgb_metrics["optional_soc_high_recall_q995"] = {
        "validation_quantile": 0.995,
        "threshold": val_q995_thresh,
        "alert_volume": int(q995_bin_preds.sum()),
        "alert_rate_pct": float(100.0 * q995_bin_preds.mean()),
        "precision": float(precision_score(y_te_bin, q995_bin_preds, zero_division=0)),
        "recall": float(recall_score(y_te_bin, q995_bin_preds, zero_division=0)),
        "f1": float(f1_score(y_te_bin, q995_bin_preds, zero_division=0)),
    }

    # Save XGBoost model
    models_out_dir.mkdir(parents=True, exist_ok=True)
    xgb_clf.save(models_out_dir / "xgboost_multiclass")

    # 2. Fit Independent Isolation Forest strictly on normal training data (y_train == 0)
    print("    Fitting independent Isolation Forest on normal training user-days only...")
    X_tr_clean = pd.DataFrame(xgb_clf.transform_features(X_tr), columns=xgb_clf.feature_names)
    X_va_clean = pd.DataFrame(xgb_clf.transform_features(X_va), columns=xgb_clf.feature_names)
    X_te_clean = pd.DataFrame(xgb_clf.transform_features(X_te), columns=xgb_clf.feature_names)

    iso_det = IsolationForestThreatDetector(n_estimators=120, max_samples=512, random_state=42, n_jobs=-1)
    iso_det.fit(X_tr_clean, y=y_tr_bin)
    iso_det.tune_threshold_on_validation(X_va_clean, y_va_bin, metric="f1")
    iso_det.save(models_out_dir / "isolation_forest.joblib")

    iso_tr_scores = iso_det.score_samples(X_tr_clean)
    iso_va_scores = iso_det.score_samples(X_va_clean)
    iso_te_scores = iso_det.score_samples(X_te_clean)
    iso_te_preds = iso_det.predict(X_te_clean)

    iso_bin_metrics = {
        "operational_threshold": float(iso_det.operational_threshold or 0.5),
        "precision": float(precision_score(y_te_bin, iso_te_preds, zero_division=0)),
        "recall": float(recall_score(y_te_bin, iso_te_preds, zero_division=0)),
        "f1": float(f1_score(y_te_bin, iso_te_preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_te_bin, iso_te_scores)) if len(np.unique(y_te_bin)) == 2 else None,
        "pr_auc": float(average_precision_score(y_te_bin, iso_te_scores)) if len(np.unique(y_te_bin)) == 2 else None,
    }

    # 3. Validate Dual-Layer Ensemble Weight on Validation PR-AUC
    best_ens: Optional[CERTDualLayerEnsemble] = None
    best_ens_pr = -1.0
    best_w = 0.85
    for w in (0.70, 0.85, 0.95):
        ens = CERTDualLayerEnsemble(xgb_weight=w).fit_normalizer(iso_tr_scores)
        va_ens = ens.score(xgb_val_threat, iso_va_scores)
        pr_va = float(average_precision_score(y_va_bin, va_ens)) if len(np.unique(y_va_bin)) == 2 else 0.0
        if pr_va > best_ens_pr:
            best_ens_pr = pr_va
            best_ens = ens
            best_w = w
    assert best_ens is not None
    ens_va_scores = best_ens.score(xgb_val_threat, iso_va_scores)
    ens_thresh, _ = _tune_binary_threat_threshold(y_va_arr, ens_va_scores)
    ens_te_scores = best_ens.score(xgb_test_threat, iso_te_scores)
    ens_te_preds = (ens_te_scores >= ens_thresh).astype(int)

    ens_bin_metrics = {
        "xgb_weight": float(best_w),
        "iso_norm_bounds": [best_ens.iso_low, best_ens.iso_high],
        "operational_threshold": float(ens_thresh),
        "precision": float(precision_score(y_te_bin, ens_te_preds, zero_division=0)),
        "recall": float(recall_score(y_te_bin, ens_te_preds, zero_division=0)),
        "f1": float(f1_score(y_te_bin, ens_te_preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_te_bin, ens_te_scores)) if len(np.unique(y_te_bin)) == 2 else None,
        "pr_auc": float(average_precision_score(y_te_bin, ens_te_scores)) if len(np.unique(y_te_bin)) == 2 else None,
    }

    # 4. Precision@K & Recall@K comparison across XGBoost, IsolationForest, and Ensemble
    budgets = [0.0025, 0.005, 0.01, 0.02, 0.05]
    pk_curves = {
        "XGBoost": evaluate_precision_recall_at_k_curve(y_te_bin, xgb_test_threat, budgets),
        "Dual-Layer Ensemble": evaluate_precision_recall_at_k_curve(y_te_bin, ens_te_scores, budgets),
        "Isolation Forest": evaluate_precision_recall_at_k_curve(y_te_bin, iso_te_scores, budgets),
    }

    # 5. Sensitivity Analysis: Policy B+ (includes Day-2 masqueraded supervisor accounts)
    y_te_b_plus = meta_te["policy_b_plus_anomaly"].values.astype(int)
    p1_b, _, _ = compute_precision_at_k(y_te_bin, xgb_test_threat, ratio=0.01)
    p1_b_plus, _, _ = compute_precision_at_k(y_te_b_plus, xgb_test_threat, ratio=0.01)
    policy_b_plus_check = {
        "policy_b_positives_in_test": int(y_te_bin.sum()),
        "policy_b_plus_positives_in_test": int(y_te_b_plus.sum()),
        "xgb_pr_auc_policy_b": xgb_metrics["derived_binary_threat_argmax"]["pr_auc"],
        "xgb_pr_auc_policy_b_plus": float(average_precision_score(y_te_b_plus, xgb_test_threat)) if len(np.unique(y_te_b_plus)) == 2 else None,
        "xgb_precision_at_1pct_policy_b": p1_b,
        "xgb_precision_at_1pct_policy_b_plus": p1_b_plus,
    }

    # 6. Multi-Class TreeSHAP Explanations & Verification
    print("    Computing 4-class TreeSHAP explanations and verifying additivity...")
    shap_exp = CERTMultiClassExplainer(xgb_clf)
    # Verify exact additivity on up to 500 test samples
    shap_sample = X_te.iloc[: min(500, len(X_te))]
    additivity = shap_exp.verify_additivity(shap_sample, atol=1e-4)
    print(f"    4-Class TreeSHAP additivity max diff: {additivity['max_abs_diff_overall']:.2e} (passed={additivity['passed']})")

    # Global SHAP summary on stratified sample of test set (all malicious + up to 2,500 normal)
    mal_idx = np.where(y_te_arr > 0)[0]
    norm_idx = np.where(y_te_arr == 0)[0]
    rng = np.random.RandomState(42)
    norm_sample_idx = rng.choice(norm_idx, size=min(2500, len(norm_idx)), replace=False) if len(norm_idx) > 0 else norm_idx
    explain_idx = np.concatenate([mal_idx, norm_sample_idx])
    global_shap = shap_exp.explain_global(X_te.iloc[explain_idx], top_n=15)

    # Local SHAP explanation for top-ranked threat user-day
    top_row_idx = int(np.argmax(xgb_test_threat))
    top_local_shap = shap_exp.explain_user_day(X_te.iloc[[top_row_idx]], top_k=8)
    top_local_shap["user_id"] = str(meta_te.iloc[top_row_idx]["user_id"])
    top_local_shap["date"] = str(meta_te.iloc[top_row_idx]["date"])
    top_local_shap["actual_scenario_id"] = int(y_te_arr[top_row_idx])

    # 7. Export Figures
    _plot_multiclass_confusion_matrix(
        xgb_metrics["confusion_matrix_4x4"],
        title=f"{exp_name}: 4-Class Confusion Matrix (Policy B)",
        output_path=figures_out_dir / f"{exp_name}_confusion_matrix.png",
    )
    plot_precision_at_k_curve(
        pk_curves,
        baseline_prevalence=float(np.mean(y_te_bin)),
        output_path=figures_out_dir / f"{exp_name}_precision_at_k.png",
    )
    _plot_shap_bars(
        global_shap["overall_top_features"],
        key_val="mean_abs_shap_overall",
        title=f"{exp_name}: Global Multi-Class TreeSHAP Importance",
        output_path=figures_out_dir / f"{exp_name}_shap_global.png",
    )
    for cls_id in (1, 2, 3):
        cname = SCENARIO_NAMES[cls_id]
        _plot_shap_bars(
            global_shap["class_specific_top_features"][cname],
            key_val="mean_abs_shap",
            title=f"{exp_name}: {cname} TreeSHAP Drivers",
            output_path=figures_out_dir / f"{exp_name}_shap_scenario_{cls_id}.png",
        )

    # 8. Export Test Predictions Parquet for Dashboard Integration
    preds_out_path.parent.mkdir(parents=True, exist_ok=True)
    test_preds_df = pd.concat(
        [
            meta_te.reset_index(drop=True),
            xgb_test_struct.reset_index(drop=True),
            pd.DataFrame({
                "iso_anomaly_score": iso_te_scores,
                "iso_normalized_score": best_ens.normalize_iso(iso_te_scores),
                "alert_priority_score": ens_te_scores,
                "row_index": np.arange(len(meta_te), dtype=int),
            }),
        ],
        axis=1,
    )
    test_preds_df.to_parquet(preds_out_path, index=False)

    return {
        "split_info": split_bundle["split_info"],
        "partition_class_counts": {
            "train": {str(int(k)): int(v) for k, v in pd.Series(y_tr_arr).value_counts().sort_index().items()},
            "val": {str(int(k)): int(v) for k, v in pd.Series(y_va_arr).value_counts().sort_index().items()},
            "test": {str(int(k)): int(v) for k, v in pd.Series(y_te_arr).value_counts().sort_index().items()},
        },
        "xgboost_config": {
            "weight_power": best_power,
            "class_weights_summary": xgb_clf.class_weights_summary,
            "best_iteration": xgb_clf.best_iteration,
        },
        "xgboost_multiclass_metrics": xgb_metrics,
        "isolation_forest_binary_metrics": iso_bin_metrics,
        "ensemble_binary_metrics": ens_bin_metrics,
        "precision_at_k_comparison": pk_curves,
        "policy_b_plus_sensitivity": policy_b_plus_check,
        "shap_verification": additivity,
        "shap_global_top15": global_shap["overall_top_features"],
        "shap_class_specific_top10": {
            k: v[:10] for k, v in global_shap["class_specific_top_features"].items()
        },
        "top_alert_example": top_local_shap,
    }


def run_cert_evaluation(
    processed_dir: str = "data/processed/cert_r42",
    models_dir: str = "models/cert_r42",
    reports_dir: str = "reports/cert_r42",
) -> dict[str, Any]:
    """Run both Experiment 1 (User-Disjoint) and Experiment 2 (Chronological) evaluations."""
    proc_path = Path(processed_dir)
    mod_path = Path(models_dir)
    rep_path = Path(reports_dir)
    fig_path = rep_path / "figures"
    mod_path.mkdir(parents=True, exist_ok=True)
    fig_path.mkdir(parents=True, exist_ok=True)

    print("[*] Loading CERT r4.2 features and isolated Policy B targets...")
    raw_features_df = pd.read_parquet(proc_path / "features.parquet")
    targets_df = pd.read_parquet(proc_path / "targets.parquet")

    if len(raw_features_df) != len(targets_df):
        raise ValueError("Row mismatch between CERT features.parquet and targets.parquet.")

    # Apply official Experiment B feature selection (89 features; excludes 5 scenario URL/composite proxies)
    features_df = select_experiment_b_features(raw_features_df)

    exp1_split = split_user_disjoint(features_df, targets_df, random_state=42)
    exp2_split = split_chronological_cert(features_df, targets_df)

    exp1_res = _evaluate_single_protocol(
        exp_name="exp1_user_disjoint",
        split_bundle=exp1_split,
        models_out_dir=mod_path / "exp1_user_disjoint",
        figures_out_dir=fig_path,
        preds_out_path=proc_path / "exp1_test_predictions.parquet",
    )

    exp2_res = _evaluate_single_protocol(
        exp_name="exp2_chronological",
        split_bundle=exp2_split,
        models_out_dir=mod_path / "exp2_chronological",
        figures_out_dir=fig_path,
        preds_out_path=proc_path / "exp2_test_predictions.parquet",
    )

    full_report = {
        "dataset": "CMU-CERT r4.2",
        "model_variant": "Experiment B (89 features)",
        "detection_scope": "Same-day / end-of-day insider-threat detection (not prospective prediction)",
        "default_classification_rule": "standard_argmax",
        "optional_alert_budget_rule": "validation_quantile_0.995",
        "excluded_features": EXPERIMENT_B_EXCLUDED_FEATURES,
        "prediction_unit": "(user_id, calendar_date)",
        "primary_target_policy": "Policy B",
        "scenario_3_statistical_limitation": (
            "Scenario 3 contains only 20 positive user-days across 10 users in the entire dataset "
            "(2-4 test samples per split), yielding wide precision/recall variance on Scenario 3 alone."
        ),
        "experiment_1_user_disjoint": exp1_res,
        "experiment_2_chronological": exp2_res,
    }

    with open(rep_path / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    train_cfg = {
        "model_variant": "Experiment B (89 features)",
        "detection_scope": "Same-day / end-of-day insider-threat detection (not prospective prediction)",
        "default_classification_rule": "standard_argmax",
        "optional_high_recall_quantile": 0.995,
        "feature_count": int(features_df.shape[1]),
        "feature_names": list(features_df.columns),
        "excluded_features": EXPERIMENT_B_EXCLUDED_FEATURES,
        "total_user_days": int(len(features_df)),
        "xgboost_objective": "multi:softprob",
        "num_class": 4,
        "weight_power": 0.5,
        "random_state": 42,
        "isolation_forest": {"n_estimators": 120, "max_samples": 512, "normal_only_fit": True},
        "exp1_split": exp1_res["split_info"],
        "exp2_split": exp2_res["split_info"],
    }
    with open(rep_path / "training_config.json", "w", encoding="utf-8") as f:
        json.dump(train_cfg, f, indent=2)

    # Write Experiment B active feature documentation alongside training_config.json
    feat_doc_path = rep_path / "feature_documentation.json"
    feat_doc = {
        "model_variant": "Experiment B (89 features)",
        "row_count": int(len(features_df)),
        "feature_count": int(features_df.shape[1]),
        "excluded_scenario_proxy_features": EXPERIMENT_B_EXCLUDED_FEATURES,
        "feature_names": list(features_df.columns),
        "safeguards": {
            "psychometric_excluded": True,
            "ldap_uses_strictly_prior_month": True,
            "rolling_baselines_use_shift_1": True,
            "graph_updated_strictly_after_day_t": True,
            "same_day_aggregation_notice": "Uses day-t behavioral telemetry; end-of-day triage only (not prospective)",
        },
    }
    with open(feat_doc_path, "w", encoding="utf-8") as f:
        json.dump(feat_doc, f, indent=2)

    generate_all_cert_visual_metrics(processed_dir=proc_path, reports_dir=rep_path)

    print(f"\n[+] Exported CERT Experiment B evaluation report -> {rep_path / 'evaluation_report.json'}")
    return full_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate CERT r4.2 4-class models.")
    parser.add_argument("--processed-dir", type=str, default="data/processed/cert_r42")
    parser.add_argument("--models-dir", type=str, default="models/cert_r42")
    parser.add_argument("--reports-dir", type=str, default="reports/cert_r42")
    args = parser.parse_args()

    run_cert_evaluation(
        processed_dir=args.processed_dir,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
    )


if __name__ == "__main__":
    main()
