# Independent Leakage & Evaluation Audit — CMU-CERT r4.2 4-Class Pipeline

## Executive Summary

An independent leakage and evaluation audit was conducted on the completed CMU-CERT r4.2 4-class insider-threat detection pipeline (`src/data/cert_r42_ingest.py`, `src/features/cert_r42_features.py`, `src/features/cert_r42_graph.py`, `src/models/cert_multiclass_model.py`, and `src/evaluation/cert_r42_evaluate.py`) without modifying any existing source files, models, processed datasets, or baseline reports. Raw ablation outputs are stored alongside this report in [leakage_audit_results.json](file:///c:/insider-threat-detection/reports/cert_r42/leakage_audit/leakage_audit_results.json).

### Audit Verdict (Three-Way Operational Assessment)

| Capability | Verdict | Justification |
|---|---|---|
| **1. Retrospective Anomaly & Threat Detection** | **Supported** | Zero answer-key label/ID leakage, bit-for-bit reproducible evaluation (`0.0` metric diff against saved test predictions), strict user-disjoint and day-level chronological splits, and strong post-hoc separation (`Macro F1 = 0.8492` User-Disjoint, `0.8075` Chronological; `Binary PR-AUC = 0.9696` User-Disjoint, `0.9862` Chronological). |
| **2. Same-Day Insider-Threat Detection** | **Supported** | Appropriate for end-of-day batch triage (`00:00:00–23:59:59` aggregation). Even after removing the 5 scenario-specific URL/composite indicators (Ablation B) or all 33 identifiable answer-event signature features (Ablation C), same-day volume and behavioral features still yield `Macro F1 = 0.8500–0.9573` (User-Disjoint) and `0.8407–0.8521` (Chronological). |
| **3. Prospective Insider-Threat Prediction** | **NOT Supported** | `67` of `94` features (`71.3%`) incorporate events occurring on day `t` itself (`00:00:00–23:59:59`), including events after or during the attack. Restricting strictly to the `27` features known before day `t` begins (Ablation D) causes performance to collapse (`Macro F1 = 0.4270` User-Disjoint, `0.4600` Chronological; `Binary PR-AUC = 0.2763` User-Disjoint, `0.4636` Chronological; **Scenario 3 recall = `0.0000`** in both splits). |

---

## Findings for Investigation Points 1–8

### 1. Do any of the 94 features directly encode official scenario definitions?
- **No ground-truth labels or scenario IDs are encoded**, and prohibited fields (user ID, raw event IDs, insider IDs, scenario IDs, answer-file paths, target-derived fields) are excluded from the 94-feature matrix.
- However, **domain-knowledge feature engineering in HTTP ingestion directly mirrors CMU-CERT r4.2 scenario mechanics**:
  - `http_leak_site_count` matches `wikileaks` domains (directly corresponding to Scenario 1: Data Exfiltration to WikiLeaks).
  - `http_job_site_count` matches job-hunting websites (corresponding to Scenario 2: IP Theft before resignation).
  - `http_keylogger_site_count` matches keylogger/spyware sites (corresponding to Scenario 3: IT Sabotage via keylogger download).
  - `http_upload_site_count` matches file-sharing/upload URLs, and composite flags (`job_browse_plus_usb_flag`, `usb_plus_after_hours_flag`, `device_connect_without_file_copy_flag`) directly reflect multi-modal scenario patterns.

### 2. Do URL-derived job-search, leak, keylogger, and upload indicators act as direct proxies for ground-truth labels?
Measured empirically across all `330,452` user-day records (`329,486` Normal, `85` Scenario 1, `861` Scenario 2, `20` Scenario 3):

| Feature | Target Scenario | Rows `> 0` | Class Breakdown `{0, 1, 2, 3}` | Proxy Precision | Proxy Recall |
|---|---|---|---|---:|---:|
| `http_leak_site_count` | Scenario 1 (Data Exfiltration) | `68` | `{0: 0, 1: 68, 2: 0, 3: 0}` | **1.0000** (`68/68`) | `0.8000` (`68/85`) |
| `http_keylogger_site_count` | Scenario 3 (IT Sabotage) | `9` | `{0: 0, 1: 0, 2: 0, 3: 9}` | **1.0000** (`9/9`) | `0.4500` (`9/20`) |
| `http_job_site_count` | Scenario 2 (IP Theft) | `85,608` | `{0: 84934, 1: 27, 2: 640, 3: 7}` | `0.0075` | `0.7433` |
| `http_upload_site_count` | Scenario 1 (Data Exfiltration) | `35,513` | `{0: 35384, 1: 69, 2: 58, 3: 2}` | `0.0019` | `0.8118` |
| `job_browse_plus_usb_flag` | Scenario 2 (IP Theft) | `14,527` | `{0: 13903, 1: 21, 2: 600, 3: 3}` | `0.0413` | `0.6969` |
| `usb_plus_after_hours_flag` | Scenario 1 (Data Exfiltration) | `27,205` | `{0: 26802, 1: 67, 2: 322, 3: 14}` | `0.0025` | `0.7882` |
| `file_exe_count` | Scenario 3 (IT Sabotage) | `2,827` | `{0: 2798, 1: 0, 2: 19, 3: 10}` | `0.0035` | `0.5000` |

- **Finding:** `http_leak_site_count > 0` and `http_keylogger_site_count > 0` are **exact 100%-precision proxies** for Scenario 1 (`68/85` positive days) and Scenario 3 (`9/20` positive days), respectively—zero normal user-days in the entire dataset ever trigger them. By contrast, `http_job_site_count` and `http_upload_site_count` fire frequently on benign users (`0.75%` and `0.19%` precision).
- Crucially, **Ablation B** (removing all 5 scenario URL/composite indicators) **increased** test Macro F1 (`0.8492 -> 0.9573` in Exp 1; `0.8075 -> 0.8521` in Exp 2), showing that the pipeline does **not** collapse without URL keyword shortcuts—because same-day general activity, USB, after-hours, and rolling deviation features still capture same-day attacks cleanly.

### 3. Are same-day malicious events included in features used to predict that same day's target?
- **Yes.** Of the `94` features, **`67` (`71.3%`)** depend on telemetry events from calendar day `t` (`00:00:00–23:59:59`).
- Only **`27` (`28.7%`)** features are strictly computable prior to `00:00:00` on day `t` (`day_of_week`, 11 prior-month `M-1` LDAP attributes, 11 `.shift(1)` past-only rolling/historical counts & means, and 4 prior-day graph degrees).
- Rolling baselines (`user_prior_*`), LDAP snapshots (`M-1`), and graph historical degrees (`graph_user_*_degree`) properly use `.shift(1)` / prior-month / post-day flush mechanics, so they do **not** leak day `t` into themselves; however, the `67` same-day aggregates and z-scores directly observe day `t`'s attack telemetry.

### 4. Does user-day aggregation represent detection after an attack has already occurred rather than predictive detection?
- **Yes.** Because a user-day `(user_id, date)` aggregates every logon, USB connect/disconnect, file copy, email, and HTTP event across the full calendar day `t`, the target label (`Policy B`: user has `>= 1` official answer-key event on day `t`) and `67` of the `94` input features are computed over the **exact same 24-hour window**. Therefore, the model flags an attack **after** day `t`'s telemetry has already been logged (end-of-day retrospective / same-day detection), not before the attack occurs.

### 5. Can any feature indirectly reconstruct answer-key event IDs or labels?
- **Direct ID reconstruction:** No. Aggregations are daily user-level summaries; raw event IDs, timestamps, URLs, and email recipients are not retained in the 94-feature matrix.
- **Label reconstruction via deterministic signatures:** Two sparse binary/count HTTP features (`http_leak_site_count > 0` -> Scenario 1 with `100%` precision; `http_keylogger_site_count > 0` -> Scenario 3 with `100%` precision) deterministically identify `68/85` Scenario 1 user-days and `9/20` Scenario 3 user-days without any answer-key access, simply because benign simulated users in CERT r4.2 never visit `wikileaks` or keylogger URLs.

### 6. Is train, validation, and test feature construction temporally isolated?
- **Yes, across calendar days:**
  - Rolling baselines use `.shift(1)` (strictly `<= t - 1`).
  - LDAP context joins month `M` user-days only to month `M - 1` snapshots.
  - NetworkX graph edges from day `t` are held in `pending_updates` and flushed into the graph only after day `t` features are emitted.
  - Class weights, imputation medians, and Isolation Forest normalization statistics are fitted strictly on the training split.
- **User-Disjoint split (Experiment 1):** Users are disjoint (`600 train / 200 val / 200 test users`), eliminating user-history memorization across splits. Note that within the test split, rolling/graph features still accumulate across consecutive test days for the same unseen user.

### 7. Does the chronological experiment truly respect the prediction cutoff?
- **Inter-day cutoff (`train <= 2010-11-30`, `val: 2010-12-01..2011-01-31`, `test: 2011-02-01..2011-05-17`):** **Yes**, no information from day `> t` enters day `t`, and no validation/test dates leak into training.
- **Intra-day prospective cutoff (`t 00:00:00`):** **No**, day `t`'s feature vector contains day `t`'s full 24-hour activity (`67` same-day features). Thus, the chronological cutoff models an **end-of-day deployment** across future calendar periods rather than a **before-attack forecasting** cutoff.
- Additionally, in **Ablation D** (strictly pre-day-`t`), multi-day Scenario 2 episodes spanning across consecutive days still elevate prior rolling baselines (`user_prior_30d_mean_device_connect`) on subsequent attack days `(t + 1, t + 2, ...)`. That explains why Scenario 2 retains modest pre-day-`t` PR-AUC (`0.2802` in Exp 1; `0.4745` in Exp 2) while single-event / sparse Scenario 3 collapses to `0.0000` recall (`0/4` in Exp 1; `0/2` in Exp 2).

### 8. Are the evaluation metrics reproducible from saved predictions and confusion matrices?
- **Yes — bit-for-bit exact (`0.0` numerical discrepancy).** Recomputing metrics independently from `data/processed/cert_r42/exp1_test_predictions.parquet` (`N = 66,539`) and `data/processed/cert_r42/exp2_test_predictions.parquet` (`N = 65,031`) matches `reports/cert_r42/evaluation_report.json` exactly:

| Check | Experiment 1 (User-Disjoint) | Experiment 2 (Chronological) |
|---|---:|---:|
| Accuracy Diff | `0.0` | `0.0` |
| Macro F1 Diff | `0.0` | `0.0` |
| Weighted F1 Diff | `0.0` | `0.0` |
| Multi-class LogLoss Diff | `0.0` | `0.0` |
| Binary Threat PR-AUC Diff | `0.0` | `0.0` |
| 4×4 Confusion Matrix Exact Match | `True` | `True` |
| Max `|sum(P) - 1.0|` | `8.82e-08` | `8.91e-08` |

---

## Ablation Experiments (A, B, C, D)

All four ablations trained the 4-class `XGBClassifier` (`objective="multi:softprob"`, `num_class=4`) using the exact same validation-tuned power class-weighting procedure (`weight_power in {0.5, 0.75, 1.0}`) on identical train/val/test partitions:
- **Experiment 1 (User-Disjoint):** `600 train / 200 val / 200 test users`; Test `N = 66,539` (`66,343` Normal, `20` Scenario 1, `172` Scenario 2, `4` Scenario 3).
- **Experiment 2 (Chronological):** `train <= 2010-11-30`, `val = 2010-12-01..2011-01-31`, `test = 2011-02-01..2011-05-17`; Test `N = 65,031` (`64,863` Normal, `9` Scenario 1, `157` Scenario 2, `2` Scenario 3).

### Summary Comparison Table

| Experiment / Split | Features | Excluded | Macro F1 | Binary Threat PR-AUC | Accuracy | LogLoss | S1 F1 | S2 F1 | S3 F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A: Original** (Exp 1 User-Disjoint) | `94` | `0` | `0.8492` | `0.9696` | `0.9991` | `0.002075` | `0.8718` | `0.8586` | `0.6667` |
| **A: Original** (Exp 2 Chronological) | `94` | `0` | `0.8075` | `0.9862` | `0.9995` | `0.001690` | `0.7368` | `0.9222` | `0.5714` |
| **B: No Scenario URLs** (Exp 1 User-Disjoint) | `89` | `5` | `0.9573` | `0.9734` | `0.9996` | `0.001521` | `0.8947` | `0.9345` | `1.0000` |
| **B: No Scenario URLs** (Exp 2 Chronological) | `89` | `5` | `0.8521` | `0.9837` | `0.9998` | `0.001038` | `0.7778` | `0.9642` | `0.6667` |
| **C: No Answer Signatures** (Exp 1 User-Disjoint) | `61` | `33` | `0.8500` | `0.9506` | `0.9994` | `0.001966` | `0.8421` | `0.8916` | `0.6667` |
| **C: No Answer Signatures** (Exp 2 Chronological) | `61` | `33` | `0.8407` | `0.9708` | `0.9995` | `0.001563` | `0.7778` | `0.9188` | `0.6667` |
| **D: Strict Pre-Day-`t`** (Exp 1 User-Disjoint) | `27` | `67` | `0.4270` | `0.2763` | `0.9953` | `0.014129` | `0.3684` | `0.3418` | `0.0000` |
| **D: Strict Pre-Day-`t`** (Exp 2 Chronological) | `27` | `67` | `0.4600` | `0.4636` | `0.9970` | `1.004798` | `0.2034` | `0.6380` | `0.0000` |

---

### Detailed Metrics & Confusion Matrices

#### Ablation A — Original 94-Feature Model (`0` excluded)

- **Experiment 1 (User-Disjoint)** — `Macro F1 = 0.8492`, `Binary Threat PR-AUC = 0.9696`
  - Per-class (`P / R / F1 / PR-AUC`):
    - Class 0 (Normal): `0.9998 / 0.9992 / 0.9995 / 1.0000`
    - Class 1 (Scenario 1): `0.8947 / 0.8500 / 0.8718 / 0.9538`
    - Class 2 (Scenario 2): `0.7810 / 0.9535 / 0.8586 / 0.9730`
    - Class 3 (Scenario 3): `0.5000 / 1.0000 / 0.6667 / 1.0000`
  - 4×4 Confusion Matrix (rows = actual `0,1,2,3`, cols = predicted `0,1,2,3`):
    ```
    [[66291,  2,  46,  4],
     [    3, 17,   0,  0],
     [    8,  0, 164,  0],
     [    0,  0,   0,  4]]
    ```
- **Experiment 2 (Chronological)** — `Macro F1 = 0.8075`, `Binary Threat PR-AUC = 0.9862`
  - Per-class (`P / R / F1 / PR-AUC`):
    - Class 0 (Normal): `0.9999 / 0.9996 / 0.9998 / 1.0000`
    - Class 1 (Scenario 1): `0.7000 / 0.7778 / 0.7368 / 0.9112`
    - Class 2 (Scenario 2): `0.8701 / 0.9809 / 0.9222 / 0.9899`
    - Class 3 (Scenario 3): `0.4000 / 1.0000 / 0.5714 / 1.0000`
  - 4×4 Confusion Matrix:
    ```
    [[64835,  3,  23,  2],
     [    1,  7,   0,  1],
     [    3,  0, 154,  0],
     [    0,  0,   0,  2]]
    ```

#### Ablation B — Excluding Direct Scenario-Specific URL Indicators (`89` features, `5` excluded)
- **Exact Feature Exclusions (5):**
  `http_job_site_count`, `http_leak_site_count`, `http_keylogger_site_count`, `http_upload_site_count`, `job_browse_plus_usb_flag`
- **Experiment 1 (User-Disjoint)** — `Macro F1 = 0.9573`, `Binary Threat PR-AUC = 0.9734`
  - Per-class (`P / R / F1 / PR-AUC`):
    - Class 0 (Normal): `0.9997 / 0.9999 / 0.9998 / 1.0000`
    - Class 1 (Scenario 1): `0.9444 / 0.8500 / 0.8947 / 0.9671`
    - Class 2 (Scenario 2): `0.9573 / 0.9128 / 0.9345 / 0.9745`
    - Class 3 (Scenario 3): `1.0000 / 1.0000 / 1.0000 / 1.0000`
  - 4×4 Confusion Matrix:
    ```
    [[66335,  1,   7,  0],
     [    3, 17,   0,  0],
     [   15,  0, 157,  0],
     [    0,  0,   0,  4]]
    ```
- **Experiment 2 (Chronological)** — `Macro F1 = 0.8521`, `Binary Threat PR-AUC = 0.9837`
  - Per-class (`P / R / F1 / PR-AUC`):
    - Class 0 (Normal): `0.9998 / 0.9999 / 0.9999 / 1.0000`
    - Class 1 (Scenario 1): `0.7778 / 0.7778 / 0.7778 / 0.9211`
    - Class 2 (Scenario 2): `0.9867 / 0.9427 / 0.9642 / 0.9873`
    - Class 3 (Scenario 3): `0.5000 / 1.0000 / 0.6667 / 1.0000`
  - 4×4 Confusion Matrix:
    ```
    [[64858,  2,   2,  1],
     [    1,  7,   0,  1],
     [    9,  0, 148,  0],
     [    0,  0,   0,  2]]
    ```

#### Ablation C — Excluding All Identifiable Answer-Event Signature Features (`61` features, `33` excluded)
- **Exact Feature Exclusions (33):**
  `http_job_site_count`, `http_leak_site_count`, `http_keylogger_site_count`, `http_upload_site_count`, `job_browse_plus_usb_flag`, `usb_plus_after_hours_flag`, `device_connect_without_file_copy_flag`, `file_exe_count`, `device_connect_count`, `device_disconnect_count`, `device_total_events`, `unique_device_pcs`, `first_device_hour`, `last_device_hour`, `after_hours_device_count`, `user_device_connect_zscore`, `user_usb_ratio_to_30d_mean`, `after_hours_logon_count`, `after_hours_logon_ratio`, `after_hours_file_count`, `after_hours_email_count`, `after_hours_http_count`, `after_hours_http_ratio`, `after_hours_total_events`, `after_hours_total_ratio`, `external_email_count`, `unique_external_email_domains`, `external_recipient_ratio`, `graph_new_pc_today_count`, `graph_new_usb_pc_today_count`, `graph_new_ext_domain_today_count`, `graph_new_http_domain_today_count`, `graph_new_http_domain_ratio`
- **Experiment 1 (User-Disjoint)** — `Macro F1 = 0.8500`, `Binary Threat PR-AUC = 0.9506`
  - Per-class (`P / R / F1 / PR-AUC`):
    - Class 0 (Normal): `0.9995 / 0.9999 / 0.9997 / 1.0000`
    - Class 1 (Scenario 1): `0.8889 / 0.8000 / 0.8421 / 0.9077`
    - Class 2 (Scenario 2): `0.9536 / 0.8372 / 0.8916 / 0.9557`
    - Class 3 (Scenario 3): `1.0000 / 0.5000 / 0.6667 / 0.9167`
  - 4×4 Confusion Matrix:
    ```
    [[66334,  2,   7,  0],
     [    4, 16,   0,  0],
     [   28,  0, 144,  0],
     [    2,  0,   0,  2]]
    ```
- **Experiment 2 (Chronological)** — `Macro F1 = 0.8407`, `Binary Threat PR-AUC = 0.9708`
  - Per-class (`P / R / F1 / PR-AUC`):
    - Class 0 (Normal): `0.9998 / 0.9997 / 0.9998 / 1.0000`
    - Class 1 (Scenario 1): `0.7778 / 0.7778 / 0.7778 / 0.8919`
    - Class 2 (Scenario 2): `0.9018 / 0.9363 / 0.9188 / 0.9743`
    - Class 3 (Scenario 3): `1.0000 / 0.5000 / 0.6667 / 1.0000`
  - 4×4 Confusion Matrix:
    ```
    [[64845,  2,  16,  0],
     [    2,  7,   0,  0],
     [   10,  0, 147,  0],
     [    1,  0,   0,  1]]
    ```

#### Ablation D — Strict Temporal Prediction Using Only Pre-Day-`t` Information (`27` features, `67` excluded)
- **Retained Strictly Pre-Day-`t` Features (27):**
  `day_of_week`, `ldap_known_prior_month`, `ldap_is_it_admin`, `ldap_is_executive`, `ldap_is_manager_or_sup`, `ldap_fu_0`, `ldap_fu_1`, `ldap_fu_2`, `ldap_fu_3`, `ldap_fu_4`, `ldap_fu_5`, `ldap_fu_6`, `user_prior_active_days`, `days_since_prev_activity`, `user_prior_ever_used_usb`, `user_prior_ever_after_hours_logon`, `user_prior_7d_device_connects`, `user_prior_30d_mean_device_connect`, `user_prior_30d_mean_after_hours`, `user_prior_30d_mean_email`, `user_prior_30d_mean_http`, `user_prior_30d_mean_logon`, `user_prior_30d_mean_file_copy`, `graph_user_pc_degree`, `graph_user_usb_pc_degree`, `graph_user_ext_domain_degree`, `graph_user_http_domain_degree`
- **Exact Feature Exclusions — Same-Day-`t` Dependent (67):**
  `logon_count`, `logoff_count`, `after_hours_logon_count`, `weekend_logon_count`, `is_weekend`, `first_logon_hour`, `last_logoff_hour`, `unique_pcs_logged_on`, `logon_logoff_diff`, `after_hours_logon_ratio`, `workday_span_hours`, `device_connect_count`, `device_disconnect_count`, `device_total_events`, `after_hours_device_count`, `first_device_hour`, `last_device_hour`, `unique_device_pcs`, `file_copy_count`, `file_doc_count`, `file_pdf_count`, `file_txt_count`, `file_jpg_count`, `file_zip_count`, `file_exe_count`, `after_hours_file_count`, `file_unique_extensions`, `emails_sent_count`, `external_email_count`, `total_email_bytes`, `total_attachments`, `emails_with_attachments`, `large_attachment_email_count`, `after_hours_email_count`, `unique_recipients_count`, `unique_external_email_domains`, `external_recipient_ratio`, `mean_email_bytes`, `http_request_count`, `after_hours_http_count`, `http_job_site_count`, `http_leak_site_count`, `http_keylogger_site_count`, `http_upload_site_count`, `unique_http_domains`, `after_hours_http_ratio`, `total_all_events`, `active_modalities_count`, `after_hours_total_events`, `after_hours_total_ratio`, `log_total_email_bytes`, `device_connect_without_file_copy_flag`, `usb_plus_after_hours_flag`, `job_browse_plus_usb_flag`, `user_device_connect_zscore`, `user_after_hours_zscore`, `user_email_zscore`, `user_http_zscore`, `user_logon_zscore`, `user_file_copy_zscore`, `user_usb_ratio_to_30d_mean`, `graph_new_pc_today_count`, `graph_accessed_pc_user_degree_max`, `graph_new_usb_pc_today_count`, `graph_new_ext_domain_today_count`, `graph_new_http_domain_today_count`, `graph_new_http_domain_ratio`
- **Experiment 1 (User-Disjoint)** — `Macro F1 = 0.4270`, `Binary Threat PR-AUC = 0.2763`
  - Per-class (`P / R / F1 / PR-AUC`):
    - Class 0 (Normal): `0.9983 / 0.9970 / 0.9976 / 1.0000`
    - Class 1 (Scenario 1): `0.3889 / 0.3500 / 0.3684 / 0.3636`
    - Class 2 (Scenario 2): `0.2835 / 0.4302 / 0.3418 / 0.2802`
    - Class 3 (Scenario 3): `0.0000 / 0.0000 / 0.0000 / 0.1297`
  - 4×4 Confusion Matrix:
    ```
    [[66145, 11, 187,  0],
     [   13,  7,   0,  0],
     [   98,  0,  74,  0],
     [    4,  0,   0,  0]]
    ```
- **Experiment 2 (Chronological)** — `Macro F1 = 0.4600`, `Binary Threat PR-AUC = 0.4636` (`best_iteration = 3`, `LogLoss = 1.004798`)
  - Per-class (`P / R / F1 / PR-AUC`):
    - Class 0 (Normal): `0.9994 / 0.9976 / 0.9985 / 0.9999`
    - Class 1 (Scenario 1): `0.1200 / 0.6667 / 0.2034 / 0.3449`
    - Class 2 (Scenario 2): `0.5294 / 0.8025 / 0.6380 / 0.4745`
    - Class 3 (Scenario 3): `0.0000 / 0.0000 / 0.0000 / 0.0100`
  - 4×4 Confusion Matrix:
    ```
    [[64707, 44, 112,  0],
     [    3,  6,   0,  0],
     [   31,  0, 126,  0],
     [    2,  0,   0,  0]]
    ```

---

## Final Audit Conclusions

1. **Retrospective Anomaly Detection — Supported.** No ground-truth answer-key data leaks into features, splits preserve user-disjointness (Exp 1) and day-level chronology (Exp 2), and every reported metric is bit-for-bit reproducible from saved test predictions.
2. **Same-Day Insider-Threat Detection — Supported.** In an end-of-day SOC triage deployment (processing complete telemetry for calendar day `t`), the model accurately surfaces malicious user-days across Scenario 1, Scenario 2, and Scenario 3—even when explicit scenario URL indicators are removed (`Ablation B`: `Macro F1 = 0.9573 / 0.8521`) or all 33 direct answer-event signature features are excluded (`Ablation C`: `Macro F1 = 0.8500 / 0.8407`).
3. **Prospective Insider-Threat Prediction — NOT Supported.** Experiment D proves that removing same-day (`t`) telemetry causes detection performance to collapse (`Binary Threat PR-AUC` drops from `0.9696` to `0.2763` in Exp 1 and from `0.9862` to `0.4636` in Exp 2; `Scenario 3` recall falls to `0.0000`). The pipeline detects attacks **after** malicious activity has already been logged on day `t`, and must not be described as a pre-incident or prospective predictor.
