# Final CMU-CERT r4.2 Model Selection and Robustness Study

## Executive Summary

Following the independent leakage audit ([leakage_and_evaluation_audit.md](file:///c:/insider-threat-detection/reports/cert_r42/leakage_audit/leakage_and_evaluation_audit.md)), we conducted a complete model-selection, threshold-sensitivity, and minority-class robustness study across Experiment A (94 features), Experiment B (89 features, excluding 5 scenario-aligned URL/composite indicators), Experiment C (61 features, excluding 33 answer-signature features), and Experiment D (27 strictly pre-day-`t` features), using both evaluation protocols (`Experiment 1: User-Disjoint` and `Experiment 2: Chronological`).

All existing baseline models, baseline JSON reports, synthetic pipeline modules, raw CERT telemetry, and ground-truth files were preserved untouched. All study results are archived in [model_selection_results.json](file:///c:/insider-threat-detection/reports/cert_r42/leakage_audit/model_selection_results.json) and reproduced via [cert_r42_model_selection.py](file:///c:/insider-threat-detection/src/evaluation/cert_r42_model_selection.py).

### Primary Recommendations

| Operational Use Case | Recommended Model | Key Evidence | Scope Boundary |
|---|---|---|---|
| **End-of-Day SOC Triage** | **Experiment B (`89` features, 4-class XGBoost, `weight_power=0.5`, Standard Argmax)** | Highest same-day `Macro F1` on both splits (`0.9573` User-Disjoint, `0.8521` Chronological), lowest normal false positives (`8` of `66,343` in Exp 1; `5` of `64,863` in Exp 2), and `Binary PR-AUC` of `0.9734` (Exp 1) / `0.9837` (Exp 2). | **Same-day / post-activity detection only.** Aggregates full day-`t` (`00:00:00–23:59:59`) telemetry; must NOT be described as prospective prediction. |
| **Prospective Research Baseline** | **Experiment D (`27` features strictly available before `t 00:00:00`)** | Zero intra-day event leakage; only variant restricted strictly to pre-day-`t` history (`day_of_week`, `M-1` LDAP, `.shift(1)` rolling baselines, prior-day graph degrees). | **Not operationally sufficient alone** (`Macro F1 = 0.4270` Exp 1 / `0.4600` Exp 2; `Binary PR-AUC = 0.2763` Exp 1 / `0.4636` Exp 2; Scenario 3 recall = `0.0000`). Intended solely as the leakage-free baseline for future sub-daily / sequence forecasting research. |

---

## 1. Independent Verification of Experiment B

All integrity, leakage-isolation, and reproducibility checks passed for Experiment B (`B_no_5_url_composite`):

1. **Feature List Verification (`89` retained, `5` excluded):**
   - Total aligned user-day rows verified: `330,452` (`row_count_alignment = true`).
   - Exact `5` excluded indicators:
     `http_job_site_count`, `http_leak_site_count`, `http_keylogger_site_count`, `http_upload_site_count`, `job_browse_plus_usb_flag`.
   - Exact `89` retained features verified across all behavioral, logon, device, file, email, non-proxy HTTP, past-only rolling baseline, prior-month `M-1` LDAP, and temporal NetworkX graph categories.
2. **Zero Answer-Key Information in Features:**
   - Verified `prohibited_column_overlap = []` and `target_column_overlap = []` against `targets.parquet` and [feature_documentation.json](file:///c:/insider-threat-detection/reports/cert_r42/feature_documentation.json) (`zero_answer_key_leakage_verified = true`).
3. **Strict Train/Validation Hygiene for Feature Selection & Hyperparameters:**
   - The `5` feature exclusions in Experiment B were specified a priori from domain/proxy analysis; `X_test` and `y_test` were never consulted.
   - `SimpleImputer(strategy="median")` was fitted on `X_train` only.
   - XGBoost `early_stopping_rounds=25` (`mlogloss`, `merror`) and `weight_power in {0.5, 1.0}` selection (`Val Macro-F1`) used `(X_val, y_val)` strictly.
   - Binary threat thresholds were tuned strictly on `(y_val, va_probs)`.
4. **Dual-Protocol Split Integrity:**
   - **Experiment 1 (User-Disjoint):** `600 train / 200 val / 200 test users`; pairwise user intersections verified as `0 / 0 / 0`. Test set `N = 66,539` (`66,343` Normal, `20` S1, `172` S2, `4` S3).
   - **Experiment 2 (Chronological):** `train = 2010-01-02..2010-11-30`, `val = 2010-12-01..2011-01-31`, `test = 2011-02-01..2011-05-17` (`strict_order = true`). Test set `N = 65,031` (`64,863` Normal, `9` S1, `157` S2, `2` S3).
5. **Independent Metric Reproducibility:**
   - Experiment A matched saved [evaluation_report.json](file:///c:/insider-threat-detection/reports/cert_r42/evaluation_report.json) with `0.0` Macro F1 diff and exact 4×4 confusion matrix equality on both splits.
   - Experiment B matched saved [leakage_audit_results.json](file:///c:/insider-threat-detection/reports/cert_r42/leakage_audit/leakage_audit_results.json) with `0.0` Macro F1 diff, `0.0` Binary PR-AUC diff, and exact 4×4 confusion matrix equality on both splits.

---

## 2. Comparison of Experiment B vs. A and C

### Core Multi-Class & Binary Detection Comparison

| Split | Variant | Feats (Excl) | Macro F1 | Binary PR-AUC | S0 F1 / Rec | S1 F1 / Rec | S2 F1 / Rec | S3 F1 / Rec |
|---|---|---:|---:|---:|---|---|---|---|
| **Exp 1: User-Disjoint** | **A (Original)** | `94 (0)` | `0.8492` | `0.9696` | `0.9995 / 0.9992` | `0.8718 / 0.8500` | `0.8586 / 0.9535` | `0.6667 / 1.0000` |
| **Exp 1: User-Disjoint** | **B (No 5 URL/Comp)** | `89 (5)` | **`0.9573`** | **`0.9734`** | **`0.9998 / 0.9999`** | **`0.8947 / 0.8500`** | **`0.9345 / 0.9128`** | **`1.0000 / 1.0000`** |
| **Exp 1: User-Disjoint** | **C (No 33 Signatures)** | `61 (33)` | `0.8500` | `0.9506` | `0.9997 / 0.9999` | `0.8421 / 0.8000` | `0.8916 / 0.8372` | `0.6667 / 0.5000` |
| **Exp 2: Chronological** | **A (Original)** | `94 (0)` | `0.8075` | **`0.9862`** | `0.9998 / 0.9996` | `0.7368 / 0.7778` | `0.9222 / 0.9809` | `0.5714 / 1.0000` |
| **Exp 2: Chronological** | **B (No 5 URL/Comp)** | `89 (5)` | **`0.8521`** | `0.9837` | **`0.9999 / 0.9999`** | **`0.7778 / 0.7778`** | **`0.9642 / 0.9427`** | **`0.6667 / 1.0000`** |
| **Exp 2: Chronological** | **C (No 33 Signatures)** | `61 (33)` | `0.8407` | `0.9708` | `0.9998 / 0.9997` | `0.7778 / 0.7778` | `0.9188 / 0.9363` | `0.6667 / 0.5000` |

### 4×4 Confusion Matrices (`rows = True 0,1,2,3; cols = Pred 0,1,2,3`)

- **Experiment 1 (User-Disjoint):**
  - **Model A:** `[[66291, 2, 46, 4], [3, 17, 0, 0], [8, 0, 164, 0], [0, 0, 0, 4]]`
  - **Model B:** `[[66335, 1, 7, 0], [3, 17, 0, 0], [15, 0, 157, 0], [0, 0, 0, 4]]`
  - **Model C:** `[[66334, 2, 7, 0], [4, 16, 0, 0], [28, 0, 144, 0], [2, 0, 0, 2]]`
- **Experiment 2 (Chronological):**
  - **Model A:** `[[64835, 3, 23, 2], [1, 7, 0, 1], [3, 0, 154, 0], [0, 0, 0, 2]]`
  - **Model B:** `[[64858, 2, 2, 1], [1, 7, 0, 1], [9, 0, 148, 0], [0, 0, 0, 2]]`
  - **Model C:** `[[64845, 2, 16, 0], [2, 7, 0, 0], [10, 0, 147, 0], [1, 0, 0, 1]]`

### Precision@K and Recall@K Across SOC Alert Budgets

| Split | Budget (`k`) | Model A `P@K / R@K` | Model B `P@K / R@K` | Model C `P@K / R@K` |
|---|---:|---:|---:|---:|
| **Exp 1** | `0.25%` (`k=166`) | `0.9940 / 0.8418` (`165/196`) | **`0.9940 / 0.8418`** (`165/196`) | `0.9578 / 0.8112` (`159/196`) |
| **Exp 1** | `0.50%` (`k=332`) | `0.5693 / 0.9643` (`189/196`) | **`0.5753 / 0.9745`** (`191/196`) | `0.5723 / 0.9694` (`190/196`) |
| **Exp 1** | `1.00%` (`k=665`) | **`0.2947 / 1.0000`** (`196/196`) | `0.2932 / 0.9949` (`195/196`) | `0.2932 / 0.9949` (`195/196`) |
| **Exp 1** | `2.00%` (`k=1330`) | `0.1474 / 1.0000` (`196/196`) | `0.1474 / 1.0000` (`196/196`) | `0.1474 / 1.0000` (`196/196`) |
| **Exp 1** | `5.00%` (`k=3326`) | `0.0589 / 1.0000` (`196/196`) | `0.0589 / 1.0000` (`196/196`) | `0.0589 / 1.0000` (`196/196`) |
| **Exp 2** | `0.25%` (`k=162`) | `0.9691 / 0.9345` (`157/168`) | **`0.9753 / 0.9405`** (`158/168`) | `0.9383 / 0.9048` (`152/168`) |
| **Exp 2** | `0.50%` (`k=325`) | **`0.5138 / 0.9940`** (`167/168`) | `0.5108 / 0.9881` (`166/168`) | **`0.5138 / 0.9940`** (`167/168`) |
| **Exp 2** | `1.00%` (`k=650`) | `0.2585 / 1.0000` (`168/168`) | `0.2585 / 1.0000` (`168/168`) | `0.2585 / 1.0000` (`168/168`) |
| **Exp 2** | `2.00%` (`k=1300`) | `0.1292 / 1.0000` (`168/168`) | `0.1292 / 1.0000` (`168/168`) | `0.1292 / 1.0000` (`168/168`) |
| **Exp 2** | `5.00%` (`k=3251`) | `0.0517 / 1.0000` (`168/168`) | `0.0517 / 1.0000` (`168/168`) | `0.0517 / 1.0000` (`168/168`) |

At tight Tier-1 triage budgets (`0.25%`–`0.50%`), **Model B** achieves the best or tied-best `Precision@K` and `Recall@K` on Exp 1 (`97.45%` threat capture at `0.50%` budget vs `96.43%` for A) and Exp 2 (`97.53%` precision at `0.25%` budget vs `96.91%` for A).

### Empirical Explanation: Why Removing 5 Scenario Indicators Improves Model B Over Model A

1. **Elimination of High-False-Positive Job-Browsing Proxies:**
   In the full dataset, `http_job_site_count > 0` fires on `84,934` normal days (`0.75%` S2 precision) and `job_browse_plus_usb_flag > 0` fires on `13,903` normal days (`4.13%` S2 precision).
   - **Exp 1:** Model A generated `52` Normal false positives (`46` predicted as Scenario 2, `4` as Scenario 3, `2` as Scenario 1). Model B dropped Normal false positives from **`52` to `8`** (eliminating `46` FPs; **`42` of those `46` eliminated FPs had `http_job_site_count > 0`**, and **`38` had `job_browse_plus_usb_flag > 0`**).
   - **Exp 2:** Model A generated `28` Normal false positives (`23` predicted as Scenario 2, `3` as Scenario 1, `2` as Scenario 3). Model B cut Normal false positives from **`28` to `5`** (eliminating `24` FPs; `10` had `http_job_site_count > 0` and `9` had `job_browse_plus_usb_flag > 0`).
2. **Stabilization of Validation Class-Weight Selection & Early Stopping:**
   - In Model A (`94` features), `weight_power=0.5` stalled at **`best_iteration = 0`** on validation (`val_macro_f1 = 0.8572` Exp 1, `0.8352` Exp 2) because greedy initial splits over-indexed on sparse/noisy shortcut features (`usb_plus_after_hours_flag`, `http_upload_site_count`, `http_leak_site_count`). Consequently, validation selected **`weight_power = 1.0`**, applying extreme inverse-frequency sample weights (`4,142.7x` on Scenario 3 and `956.0x` on Scenario 1 in Exp 1; `3,561.8x` and `890.4x` in Exp 2).
   - With the 5 URL/composite shortcuts removed in Model B, validation converged smoothly under moderate sqrt weighting (**`weight_power = 0.5`**; weights `64.4x` S3 / `30.9x` S1 in Exp 1 and `59.7x` S3 / `29.8x` S1 in Exp 2) at **`best_iteration = 179`** (Exp 1) and **`198`** (Exp 2), achieving higher validation Macro F1 (`0.9297` Exp 1, `0.9594` Exp 2) and substantially cleaner precision without overfitting to URL keywords.

---

## 3. Threshold Sensitivity Study on Preferred Model B

All thresholds below were selected strictly on `(X_val, y_val)` and evaluated once on `(X_test, y_test)`. For gated rules (`1 - P(Normal) >= t`), positive alerts are assigned to `argmax_{c in {1,2,3}} P(c)`.

### Experiment 1 (User-Disjoint, `N_test = 66,539`, `196` true malicious days)

| Decision Rule | Val-Tuned Threshold | Alert Vol (`%`) | TP | FP | FN | Bin F1 | Macro F1 | S1 Rec | S2 Rec | S3 Rec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1. Standard Argmax** | `argmax` (`—`) | `186` (`0.28%`) | `178` | `8` | `18` | **`0.9319`** | **`0.9573`** | `0.8500` | `0.9128` | `1.0000` |
| **2. Val Binary-F1 Gate** | `0.7000` | `174` (`0.26%`) | `169` | `5` | `27` | `0.9135` | `0.9454` | `0.8000` | `0.8663` | `1.0000` |
| **3. Val Macro-F1 Gate** | `0.7000` | `174` (`0.26%`) | `169` | `5` | `27` | `0.9135` | `0.9454` | `0.8000` | `0.8663` | `1.0000` |
| **4. Val Top-1.0% Budget (`q=0.990`)** | `0.0093` | `765` (`1.15%`) | **`196`** | `569` | **`0`** | `0.4079` | `0.5507` | **`1.0000`** | **`1.0000`** | `1.0000` |
| **5. Val Top-0.5% Budget (`q=0.995`)** | `0.0309` | `457` (`0.69%`) | `194` | `263` | `2` | `0.5942` | `0.6834` | `0.9500` | `0.9942` | `1.0000` |

### Experiment 2 (Chronological, `N_test = 65,031`, `168` true malicious days)

| Decision Rule | Val-Tuned Threshold | Alert Vol (`%`) | TP | FP | FN | Bin F1 | Macro F1 | S1 Rec | S2 Rec | S3 Rec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1. Standard Argmax** | `argmax` (`—`) | `163` (`0.25%`) | `158` | **`5`** | `10` | **`0.9547`** | **`0.8521`** | `0.7778` | `0.9427` | `1.0000` |
| **2. Val Binary-F1 Gate** | `0.5000` | `163` (`0.25%`) | `158` | **`5`** | `10` | **`0.9547`** | **`0.8521`** | `0.7778` | `0.9427` | `1.0000` |
| **3. Val Macro-F1 Gate** | `0.3300` | `181` (`0.28%`) | `161` | `20` | `7` | `0.9226` | `0.8338` | `0.7778` | `0.9618` | `1.0000` |
| **4. Val Top-1.0% Budget (`q=0.990`)** | `0.0107` | `488` (`0.75%`) | **`168`** | `320` | **`0`** | `0.5122` | `0.5363` | **`0.8889`** | **`1.0000`** | `1.0000` |
| **5. Val Top-0.5% Budget (`q=0.995`)** | `0.0486` | `256` (`0.39%`) | `165` | `91` | `3` | `0.7783` | `0.6983` | **`0.8889`** | `0.9809` | `1.0000` |

- **Key Finding:** Because `weight_power=0.5` produces well-calibrated multi-class probabilities, **Standard Argmax** achieves the highest `Macro F1` and `Binary F1` on both splits (`0.9573 / 0.9319` in Exp 1; `0.8521 / 0.9547` in Exp 2) with tiny triage volume (`0.25%–0.28%` of user-days, only `5–8` false positives). If a SOC prioritizes zero/near-zero misses over precision, the validation `q=0.995` quantile threshold captures `98.2%–99.0%` of all threats under `<0.7%` alert volume (`256–457` alerts across 4+ months).

---

## 4. Scenario 3 (IT Sabotage) Sample-Size Limitations & Resampling Experiments

Scenario 3 contains only **`20` positive user-days across the entire `330,452`-row dataset (`0.006%`)**:
- **Experiment 1 partitions:** Train = `12`, Val = `4`, Test = `4`.
- **Experiment 2 partitions:** Train = `16`, Val = `2`, Test = `2`.

### Separate Training-Only Weighting & Resampling Experiments on Model B (Zero Test Resampling)

| Split | Training Strategy | Train S3 Rows | S3 TP / Sup | S3 Precision | S3 Recall (Wilson 95% CI) | S3 F1 | Macro F1 | Bin PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Exp 1** | Unweighted (`mode="none"`) | `12` | `0 / 4` | `0.0000` | `0.0000` `[0.0000, 0.4899]` | `0.0000` | `0.6244` | `0.9003` |
| **Exp 1** | Balanced `weight_power=0.5` | `12` | `4 / 4` | **`1.0000`** | `1.0000` `[0.5101, 1.0000]` | **`1.0000`** | **`0.9573`** | `0.9734` |
| **Exp 1** | Balanced `weight_power=1.0` | `12` | `4 / 4` | `0.5714` | `1.0000` `[0.5101, 1.0000]` | `0.7273` | `0.8964` | **`0.9856`** |
| **Exp 1** | Train-only Oversample S1/S3 (floor `150`, unweighted) | `150` | `2 / 4` | `0.6667` | `0.5000` `[0.1500, 0.8500]` | `0.5714` | `0.7675` | `0.8921` |
| **Exp 2** | Unweighted (`mode="none"`) | `16` | `0 / 2` | `0.0000` | `0.0000` `[0.0000, 0.6576]` | `0.0000` | `0.6021` | `0.9022` |
| **Exp 2** | Balanced `weight_power=0.5` | `16` | `2 / 2` | **`0.5000`** | `1.0000` `[0.3424, 1.0000]` | **`0.6667`** | **`0.8521`** | `0.9837` |
| **Exp 2** | Balanced `weight_power=1.0` | `16` | `2 / 2` | `0.4000` | `1.0000` `[0.3424, 1.0000]` | `0.5714` | `0.8293` | **`0.9843`** |
| **Exp 2** | Train-only Oversample S1/S3 (floor `150`, unweighted) | `150` | `1 / 2` | `0.3333` | `0.5000` `[0.0945, 0.9055]` | `0.4000` | `0.7431` | `0.9093` |

### Statistical Interpretation
- **Do NOT claim reliable Scenario 3 generalization:** With only **`4`** test positives (Exp 1) and **`2`** test positives (Exp 2), `4/4` recall carries a Wilson 95% CI of **`[51.0%, 100.0%]`**, and `2/2` recall carries a Wilson 95% CI of **`[34.2%, 100.0%]`**. A single false negative flips Chronological S3 recall from `1.00` to `0.50`.
- Moderate class weighting (`balanced`, `weight_power=0.5`) decisively outperforms both unweighted training (`0.0000` S3 recall in both splits) and unweighted duplicate oversampling (`0.5000` S3 recall; inferior overall `Macro F1 = 0.7675 / 0.7431`), while avoiding the false-positive inflation caused by full `weight_power=1.0`.

---

## 5. Final Model Recommendation

1. **Selected Model for End-of-Day SOC Triage:** **Experiment B (`B_no_5_url_composite`)** — `89`-feature 4-class `XGBClassifier` (`weight_power=0.5`, Standard Argmax for precision-balanced alerting or validation `q=0.995` gate for high-recall triage), paired with the independent normal-trained Isolation Forest anomaly layer. It dominates Experiments A and C on `Macro F1`, eliminates brittle URL keyword reliance, slashes Normal false positives by `82%–85%` (`52 -> 8` Exp 1, `28 -> 5` Exp 2), and achieves the best precision-to-recall efficiency in Tier-1 top-K triage. **Operational classification:** strictly **same-day / post-activity detection** (NOT prospective prediction).
2. **Selected Baseline for Prospective Research:** **Experiment D (`D_pre_day_27`)** — `27`-feature strictly pre-day-`t` baseline. Its sharp performance drop (`Macro F1 = 0.4270 / 0.4600`, `Binary PR-AUC = 0.2763 / 0.4636`, `Scenario 3 recall = 0.0000`) proves that next-day forecasting cannot rely on daily summaries prior to `t 00:00:00` and requires sub-daily / streaming prefix event modeling in future work.

---

## 6. Exact Reproduction Commands & Test Results

### Reproduction Commands

```powershell
# 1. Run full model-selection, A/B/C/D comparison, threshold sensitivity, and Scenario-3 study
$env:PYTHONPATH = "c:\insider-threat-detection"
.\.venv\Scripts\python.exe -u -m src.evaluation.cert_r42_model_selection

# 2. Run the complete existing + CERT r4.2 pytest verification suite
$env:PYTHONPATH = "c:\insider-threat-detection"
.\.venv\Scripts\pytest.exe tests
```

### Observed Test Results

- `.\.venv\Scripts\pytest.exe tests`: **`63 passed`** in `35.71s` across all 10 test modules (`test_cert_r42_pipeline.py` 9 passed, `test_cost_evaluation.py` 6 passed, `test_dashboard.py` 5 passed, `test_evaluation.py` 6 passed, `test_explainability.py` 4 passed, `test_features.py` 8 passed, `test_graph.py` 4 passed, `test_models.py` 5 passed, `test_preprocessing.py` 8 passed, `test_synthetic_data.py` 8 passed).
- Preserved artifacts verified unchanged: `models/cert_r42/*`, `reports/cert_r42/*.json`, `data/processed/cert_r42/*`, `data/raw/*`, synthetic pipeline (`src/data/synthetic*`, `src/models/xgboost_model.py`, `src/models/isolation_forest_model.py`), and `tests/*`.
