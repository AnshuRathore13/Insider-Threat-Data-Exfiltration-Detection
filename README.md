# Insider Threat & Data Exfiltration Detection (CMU-CERT r4.2)

An end-to-end defensive cybersecurity machine learning pipeline for **4-class end-of-day insider threat detection** on the **CMU-CERT Release 4.2** enterprise telemetry dataset, combining streaming multi-modal feature engineering, past-only NetworkX graph analytics, 4-class XGBoost, unsupervised Isolation Forest novelty scoring, multi-class TreeSHAP explainability, and an interactive Streamlit SOC triage console.

---

## Project Architecture

```mermaid
flowchart TD
    subgraph Ingestion["1. Streaming Telemetry Ingestion"]
        Logs["CERT r4.2 Telemetry (32,770,222 raw events)<br/>logon, device, file, email, http + 18 LDAP snapshots"] --> Agg["Chunked PyArrow Aggregation<br/>330,452 (user_id, date) records + Policy B Labels"]
    end

    subgraph FeatureEngineering["2. Leakage-Resistant Feature Engineering"]
        Agg --> PastOnly["Past-Only Behavioral Baselines & Z-Scores<br/>M-1 LDAP Context + .shift(1) Rolling History"]
        Agg --> Graph["Past-Only NetworkX Bipartite Graphs<br/>User -> PC, USB PC, External Email, HTTP Domain"]
        PastOnly & Graph --> ExpB["Experiment B Selection: 89 Features<br/>Excludes 5 brittle URL/composite proxy indicators"]
    end

    subgraph Detection["3. Dual-Layer Detection Engine"]
        ExpB --> XGB["Supervised Layer: 4-Class XGBoost<br/>multi:softprob, num_class=4, weight_power=0.5"]
        ExpB --> ISO["Unsupervised Layer: Isolation Forest<br/>Fitted strictly on Normal (y=0) training days"]
        XGB & ISO --> Ens["Validated Dual-Layer Priority Score"]
    end

    subgraph Triage["4. Explainability, Visual Metrics & SOC Console"]
        Ens --> SHAP["Exact Multi-Class TreeSHAP"]
        SHAP --> Plots["Visual Metrics Suite<br/>Confusion Matrix, ROC/PR, P@K, Ablation Plots"]
        Plots --> UI["Streamlit SOC Triage Console"]
    end
```

---

## Repository Structure

```text
insider-threat-detection/
├── app/
│   ├── cert_dashboard_data.py        # CERT data loader, prior-month LDAP join, raw CSV lookup
│   └── streamlit_app.py              # Interactive CMU-CERT r4.2 SOC triage dashboard
├── archive/cert_r42/experiments/     # Archived Experiment A, C, D artifacts & study JSONs
├── data/
│   ├── raw/                          # Ignored raw CERT CSVs & answers (download separately)
│   └── processed/cert_r42/           # Experiment B runtime Parquets (Git LFS tracked)
├── models/cert_r42/                  # Experiment B serialized XGBoost + IsoForest models (Git LFS)
├── reports/cert_r42/
│   ├── evaluation_report.json        # Authoritative Experiment B evaluation metrics
│   ├── feature_documentation.json    # Active 89 Experiment B features & safeguards
│   ├── ingestion_report.json         # Raw telemetry ingestion stats (32.77M events)
│   ├── label_distribution_report.json# Official Policy B class distribution
│   ├── training_config.json          # Model & dual-protocol split configuration
│   ├── leakage_audit/                # Leakage & A/B/C/D ablation JSON outputs
│   └── figures/                      # 19 visual metric, confusion matrix, ROC/PR, and SHAP plots
├── src/
│   ├── data/cert_r42_ingest.py       # Streaming 5-table CERT ingestion & Policy B labeling
│   ├── features/
│   │   ├── cert_r42_features.py      # 94-feature builder & 89-feature Experiment B selector
│   │   └── cert_r42_graph.py         # Strictly pre-day-t NetworkX bipartite graph builder
│   ├── models/
│   │   ├── cert_multiclass_model.py  # 4-class XGBoost + Dual-Layer Ensemble wrapper
│   │   ├── cert_explainability.py    # 4-class TreeSHAP & additivity verifier
│   │   └── isolation_forest_model.py # Unsupervised normal-trained anomaly detector
│   ├── evaluation/
│   │   ├── cert_r42_evaluate.py      # Dual-protocol training, metrics, SHAP & figure export
│   │   ├── cert_r42_model_selection.py # Full A/B/C/D, threshold sensitivity & Scenario 3 study
│   │   ├── cost_evaluation.py        # Multi-budget Precision@K, Recall@K & cost helpers
│   │   └── metrics.py                # Precision@K & security confusion matrix helpers
│   └── visualization/
│       ├── cert_plots.py             # Per-class, ROC/PR, distribution, ablation & threshold visuals
│       └── shap_plots.py             # Precision@K curve & local SHAP waterfall renderers
└── tests/
    ├── test_cert_r42_pipeline.py     # Schema, leakage, Experiment B inference, dashboard & SHAP tests
    ├── test_cost_evaluation.py       # Cost & Precision@K curve unit tests
    └── test_evaluation.py            # Security metrics & Precision@K unit tests
```

---

## Quick Start & Reproduction

### 1. Clone, Pull LFS Artifacts & Set Up Environment

Pre-built **Experiment B (`89`-feature)** models (`models/cert_r42/`) and runtime Parquets (`features.parquet`, `targets.parquet`, `exp1_test_predictions.parquet`, `exp2_test_predictions.parquet`) are tracked via **Git LFS** so a fresh clone can launch the dashboard and run model/visual evaluation immediately without downloading the ~15 GB raw dataset.

```powershell
git lfs install
git lfs pull

py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Launch Interactive CERT r4.2 SOC Console

```powershell
streamlit run app/streamlit_app.py
```

*(Note: On-demand raw event lookup inside Dashboard Tab 2 streams CSVs from `data/raw/r4.2/r4.2/` and requires local raw files if used.)*

### 3. Regenerate Models, Visual Metrics, or Full Raw Ingestion

```powershell
$env:PYTHONPATH = (Get-Location).Path

# Regenerate CERT visual metric charts from saved predictions/reports (~10s)
python -m src.visualization.cert_plots

# Retrain Experiment B models, 4-class TreeSHAP figures, predictions & evaluation_report.json
python -m src.evaluation.cert_r42_evaluate

# Reproduce Experiment A/B/C/D ablations, threshold sensitivity & Scenario-3 study
python -m src.evaluation.cert_r42_model_selection

# Full from-scratch raw ingestion & feature extraction (requires ~15 GB CERT r4.2 + answers in data/raw/)
python -m src.data.cert_r42_ingest
python -m src.features.cert_r42_features
```

### 4. Run Automated Pytest Suite

```powershell
$env:PYTHONPATH = (Get-Location).Path
.\.venv\Scripts\pytest.exe -v tests
```

---

## Dataset, Model & Primary Benchmark Results (Experiment B)

- **Raw Telemetry & Scale:** `32,770,222` raw events across **five telemetry sources** (`logon.csv`, `device.csv`, `file.csv`, `email.csv`, and `http.csv`) plus 18 monthly `LDAP` snapshots, aggregated into **`330,452` `(user_id, calendar_date)` records**.
- **Policy B Ground-Truth Distribution:** `329,486` Normal (`0`), `85` Scenario 1 — Data Exfiltration (`1`), `861` Scenario 2 — Intellectual Property Theft (`2`), and `20` Scenario 3 — IT Sabotage (`3`).
- **Selected Model (Experiment B — 89 Features):** Multi-class `XGBClassifier` (`objective="multi:softprob"`, `num_class=4`, `weight_power=0.5`, **Standard Argmax** default classification rule) excluding 5 brittle scenario-specific URL/composite proxies (`http_job_site_count`, `http_leak_site_count`, `http_keylogger_site_count`, `http_upload_site_count`, `job_browse_plus_usb_flag`), paired with an unsupervised normal-trained **Isolation Forest** and past-only **NetworkX graph features**. Validation quantile `q=0.995` is retained as an optional high-recall SOC alert-budget rule.

### Held-Out Test Performance (Authoritative Saved Experiment B Results)

| Evaluation Protocol | Accuracy | Macro F1 | Binary Threat PR-AUC | Scenario 1 F1 (Recall) | Scenario 2 F1 (Recall) | Scenario 3 F1 (Recall) | Test Class Counts |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Exp 1: User-Disjoint (`600/200/200` users)** | **99.96%** (`0.999609`) | **0.9573** | **0.9734** | `0.8947` (`0.8500`) | `0.9345` (`0.9128`) | `1.0000` (`1.0000`) | `66,343` S0, `20` S1, `172` S2, `4` S3 |
| **Exp 2: Chronological (`2010-01` -> `2011-05`)** | **99.98%** (`0.999754`) | **0.8521** | **0.9837** | `0.7778` (`0.7778`) | `0.9642` (`0.9427`) | `0.6667` (`1.0000`) | `64,863` S0, `9` S1, `157` S2, `2` S3 |

- **Isolation Forest & Ensemble:** Independent normal-only Isolation Forest achieves `0.8964` ROC-AUC (`Exp 1`) and `0.8722` ROC-AUC (`Exp 2`), kept separate from XGBoost probabilities. Dual-Layer Ensemble (`w=0.95`) reaches `0.9194` binary F1 (`Exp 1`) and `0.9547` binary F1 (`Exp 2`).
- **Exact 4-Class TreeSHAP Additivity:** Verified within `3.59e-06` (`Exp 1`) and `3.89e-06` (`Exp 2`) across all four classes.

### Visual Metrics Overview

Generated in `reports/cert_r42/figures/` and embedded directly in the Streamlit console:

| Diagnostic Plot | Description |
| :--- | :--- |
| `exp1_user_disjoint_per_class_metrics.png` / `exp2_chronological_per_class_metrics.png` | Per-class Precision, Recall, F1, and PR-AUC grouped bars with test support |
| `exp1_user_disjoint_roc_pr_curves.png` / `exp2_chronological_roc_pr_curves.png` | 4-class One-vs-Rest ROC & Precision-Recall curves (XGBoost vs. Ensemble vs. Isolation Forest) |
| `exp1_user_disjoint_confusion_matrix.png` / `exp2_chronological_confusion_matrix.png` | 4×4 confusion matrices against Policy B ground truth |
| `exp1_user_disjoint_precision_at_k.png` / `exp2_chronological_precision_at_k.png` | Tier-1 SOC budget Precision@K and Recall@K curves |
| `cert_policy_b_class_distribution.png` | Log-scale class imbalance (`330,452` user-days) and split counts |
| `cert_ablation_comparison.png` | Model selection summary across Experiments A (94), B (89), C (61), and D (27) |
| `cert_threshold_sensitivity.png` | Argmax vs. validation-tuned threshold trade-offs on alert volume and false positives |
| `*_shap_global.png` & `*_shap_scenario_{1,2,3}.png` | Global and scenario-specific TreeSHAP feature importance |

---

## Explicit Operational Boundaries & Limitations

- **End-of-Day Detection Only (Not Prospective Prediction):** Experiment B aggregates same-day behavioral telemetry (`00:00:00-23:59:59` on day `t`) alongside past-only history (`M-1` LDAP, `.shift(1)` baselines, prior-day graph degrees). It is strictly an **end-of-day retrospective / triage detector**. When restricted solely to the `27` features known before day `t` begins (Experiment D prospective baseline), Macro F1 falls to `0.4270` (`Exp 1`) and `0.4600` (`Exp 2`), and Scenario 3 recall drops to `0.0000`.
- **Scenario 3 Sample-Size Uncertainty:** Across all `330,452` user-days there are only **`20` Scenario 3 positive user-days** (`4` test samples in Exp 1; `2` test samples in Exp 2), yielding wide Wilson 95% confidence intervals (`[0.5101, 1.0000]` for `4/4`; `[0.3424, 1.0000]` for `2/2`). Scenario 3 generalization cannot be reliably claimed from these counts alone.

---

## Audit Outputs & Archived Experiments

- [Authoritative Experiment B Metrics JSON](reports/cert_r42/evaluation_report.json)
- [Ingestion & Label Distribution Reports](reports/cert_r42/ingestion_report.json)
- [Leakage Audit Results JSON](reports/cert_r42/leakage_audit/leakage_audit_results.json)
- [Model Selection & A/B/C/D Ablation Results JSON](reports/cert_r42/leakage_audit/model_selection_results.json)
- [Archived Experiments A, C, D & Study Intermediate Outputs](archive/cert_r42/experiments/)
