#  Insider Threat & Data Exfiltration Detection

An end-to-end defensive cybersecurity machine learning system designed to detect anomalous insider behavior, lateral movement patterns, and unauthorized data exfiltration within enterprise file-access networks.

---

##  Project Objective

Enterprise data exfiltration and insider threats represent critical cybersecurity risks that evade traditional boundary defenses (firewalls, perimeter IDS/IPS) because perpetrators operate with legitimate authentication and granted privileges.

This project builds a multi-layered defensive intelligence pipeline that:
1. Ingests file-access and data-transfer audit telemetry.
2. Extracts high-dimensional behavioral, temporal, and bipartite graph features.
3. Combines unsupervised anomaly detection (Isolation Forest / One-Class SVM) with supervised gradient boosting (XGBoost) and graph centrality analytics.
4. Explains individual alerts using SHAP (SHapley Additive exPlanations) for human-in-the-loop Security Operations Center (SOC) triage.
5. Provides an interactive Streamlit investigation dashboard for cybersecurity analysts.

---

##  Planned Multi-Layer Architecture

```mermaid
flowchart TD
    subgraph Ingestion["1. Telemetry Ingestion"]
        Logs[Enterprise File Access Telemetry] --> Val[Schema & Integrity Validation]
    end

    subgraph FeatureEngineering["2. Feature Engineering"]
        Val --> Agg[User Behavioral Baseline Aggregations\n• Daily transfer volume\n• Off-hours access ratios\n• Unique files accessed]
        Val --> Graph[NetworkX Bipartite Graph Features\n• User-File bipartite degree\n• Cross-department clustering\n• Centrality metrics]
        Val --> Temporal[Temporal Anomaly Features\n• Circadian z-scores\n• Rapid access burst velocity]
    end

    subgraph DetectionEngine["3. Dual-Layer Detection Engine"]
        Agg & Graph & Temporal --> Unsup[Unsupervised Layer\nIsolation Forest\nNovelty / Outlier Scoring]
        Agg & Graph & Temporal --> Sup[Supervised Layer\nXGBoost Classifier\nPattern Recognition]
        Unsup & Sup --> Ensemble[Ensemble Threat Scorer]
    end

    subgraph Explainability["4. Triage & Explainability"]
        Ensemble --> SHAP[SHAP TreeExplainer\nFeature Attribution]
        SHAP --> Alerts[SOC Ranked Threat Alerts]
    end

    subgraph Presentation["5. Analyst Interface"]
        Alerts --> StreamlitApp[Streamlit Threat Investigation Dashboard\nInteractive Graphs & Audit Drilldown]
    end
```

---

##  Repository Structure

```text
insider-threat-detection/
├── data/
│   ├── raw/                 # Unmodified raw access logs (e.g., access_logs.csv)
│   └── processed/           # Transformed datasets with engineered features
├── models/                  # Serialized trained models and scaler weights (.joblib, .pkl)
├── notebooks/               # Exploratory data analysis (EDA) and research notebooks
├── reports/
│   └── figures/             # Exported visualizations, ROC-PR curves, SHAP summary plots
├── src/
│   ├── data/                # Telemetry generation, ingestion, and validation scripts
│   ├── features/            # Behavioral aggregations, circadian metrics, and graph extractors
│   ├── models/              # Model training, isolation forest, XGBoost, and hyperparameter tuning
│   ├── evaluation/          # Confusion matrices, Precision@K, Cost-sensitive security metrics
│   └── visualization/       # Graph topology rendering and SHAP explanation visualizers
├── app/                     # Interactive Streamlit SOC investigation dashboard
├── tests/                   # Pytest automated test suite (schema, reproducibility, models)
├── docs/
│   └── interview_notes/     # Architectural rationale and interview preparation guides
├── .env.example             # Template for local environment configuration
├── .gitignore               # Strict security and data exclusion rules
├── requirements.txt         # Pinned Python package dependencies
└── README.md                # Project documentation and guide
```

---

##  Getting Started (Phase 1 Setup)

### Prerequisites
- Python 3.11 installed (or compatible Python 3.11+ environment)
- Git

### 1. Clone & Set Up Virtual Environment

```powershell
# Open terminal in project root
cd c:\insider-threat-detection

# Create a dedicated virtual environment with Python 3.11
py -3.11 -m venv .venv

# Activate the virtual environment (PowerShell)
.\.venv\Scripts\Activate.ps1
```

*(On macOS/Linux: `python3.11 -m venv .venv && source .venv/bin/activate`)*

### 2. Install Pinned Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Generate Synthetic Access Telemetry

Generate 20,000 deterministic synthetic audit events modeling both benign enterprise workflows and 5 controlled insider threat scenarios:

```powershell
python -m src.data.generate_data --num-events 20000 --seed 42 --anomaly-ratio 0.05 --output data/raw/access_logs.csv
```

### 4. Run Data Quality & Schema Audit

Validate schema compliance, missing values, duplicates, and volume distributions:

```powershell
python -m src.data.validate_data --input data/raw/access_logs.csv
```

### 5. Preprocess & Clean Telemetry (Phase 2)

Execute auditable cleaning, validate non-negative transfer sizes, drop invalid timestamps/duplicates, and normalize categorical values:

```powershell
python -m src.data.preprocess --input data/raw/access_logs.csv --output data/processed/clean_access_logs.csv --report reports/data_quality_report.json
```

### 6. Construct NetworkX Graph & Descriptive Topology (Phase 2)

Compute past-only bipartite graph features and generate the enterprise access network topology visualization:

```powershell
python -m src.features.build_graph --input data/processed/clean_access_logs.csv --output-figure reports/figures/access_graph.png
```

### 7. Extract Behavioral, Temporal & Graph Features (Phase 2)

Engineer 40 high-dimensional features with zero future-data leakage and strict target isolation:

```powershell
python -m src.features.build_features --input data/processed/clean_access_logs.csv --features-out data/processed/features.csv --targets-out data/processed/targets.csv --plot-out reports/figures/feature_distributions.png
```

### 8. Audit Chronological Dataset Split (Phase 3)

Verify temporal ordering (70% train, 15% validation, 15% test) with zero future-data leakage:

```powershell
python -m src.data.split_data
```

### 9. Train & Evaluate Detection Models (Phase 3)

Train unsupervised Isolation Forest (on normal events) and supervised XGBoost (with imbalance weighting), tune operational thresholds on validation data, and evaluate on held-out test events:

```powershell
python -m src.evaluation.evaluate_models
```

### 10. Explainability & Cost-Sensitive Security Evaluation (Phase 4)

Generate global and per-alert TreeSHAP attributions for both models, evaluate multi-budget Precision@K / Recall@K triage curves, and compare F1-optimal vs. cost-optimal thresholds under asymmetric breach economics:

```powershell
python -m src.evaluation.explain_and_cost_eval
```

### 11. Launch Interactive SOC Investigation Dashboard (Phase 5)

Start the Streamlit SOC analyst console for ranked alert triage, live TreeSHAP explainability, NetworkX user ego-graphs, and security cost simulation:

```powershell
streamlit run app/streamlit_app.py
```

### 12. Run CMU-CERT r4.2 Real-Data Multi-Class Pipeline (Optional Benchmark Track)

Pre-built **Experiment B (`89`-feature)** models (`models/cert_r42/`) and runtime Parquets (`features.parquet`, `targets.parquet`, and test prediction Parquets under `data/processed/cert_r42/`) are tracked via **Git LFS** so a fresh clone (with `git lfs pull`) can launch the CERT r4.2 Streamlit dashboard immediately without downloading the ~15 GB raw dataset.

To regenerate everything from scratch after downloading raw `r4.2/` and `answers/` into `data/raw/`, run:

```powershell
python -m src.data.cert_r42_ingest
python -m src.features.cert_r42_features
python -m src.evaluation.cert_r42_evaluate
python -m src.evaluation.cert_r42_model_selection
```

*(Note: Live raw telemetry event lookup inside Dashboard Tab 2 streams CSVs on demand and requires local `data/raw/r4.2/r4.2/`.)*

### 13. Run Full Automated Pytest Test Suite

Execute the complete 64-test verification suite covering both the synthetic benchmark pipeline and the CMU-CERT r4.2 real-data pipeline:

```powershell
pytest -v
```

---

##  Phase 3 Model Performance Comparison

Evaluated on the held-out chronological test partition (3,000 events, 110 true threats, 3.67% baseline prevalence):

| Metric | Isolation Forest (Unsupervised) | XGBoost (Supervised GBDT) | Operational Meaning |
| :--- | :---: | :---: | :--- |
| **Learning Paradigm** | Semi-Supervised Novelty (Normal-only) | Supervised Gradient Boosted Trees | Baseline envelope vs. pattern recognition |
| **Operational Threshold** | `0.53472` (Val F1 search) | `0.84000` (Val PR search) | Tuned strictly on validation partition |
| **Accuracy** | 93.43% | **99.60%** | Overall correct rate |
| **Balanced Accuracy** | 72.11% | **95.42%** | Average of sensitivity and specificity |
| **Precision (Threats)** | 27.69% | **98.04%** | Threat alerts confirmed genuine (100 / 102) |
| **Recall (Threats)** | 49.09% (54 / 110) | **90.91%** (100 / 110) | Percentage of actual attacks intercepted |
| **F1-Score** | 0.3541 | **0.9434** | Harmonic balance of precision and recall |
| **Specificity** | 95.12% | **99.93%** | Benign events correctly ignored |
| **False Positive Rate** | 4.88% (141 FPs) | **0.07%** (2 FPs) | False alarms sent to security analysts |
| **ROC-AUC** | 0.8540 | **0.9968** | Discrimination across all thresholds |
| **PR-AUC (Avg Precision)** | 0.2415 | **0.9757** | Key imbalanced metric (Random = 0.0367) |
| **Precision@1% (Top 30)** | 36.67% (11 / 30) | **100.0%** (30 / 30) | Quality of top 30 alerts investigated |
| **Lift@1% over Random** | **10.0x** | **27.3x** | Efficiency multiplier for Tier-1 SOC analysts |
| **Precision@5% (Top 150)** | 30.00% (45 / 150) | **70.67%** (106 / 150) | Quality of top 150 alerts investigated |
| **True Positives (TP)** | 54 | **100** | Successfully intercepted threat events |
| **False Positives (FP)** | 141 | **2** | False alarms requiring manual review |
| **True Negatives (TN)** | 2,749 | **2,888** | Legitimate actions approved silently |
| **False Negatives (FN)** | 56 | **10** | Undetected threats (breaches) |

---

##  Phase 4 SHAP Explainability & Security Cost Evaluation

Under asymmetric SOC cost assumptions (\$50 per false positive triage, \$150 per true incident response, \$15,000 per undetected breach), tuning decision thresholds strictly on validation data for minimum security cost yields:

| Policy / Model | Val-Tuned Threshold | TP | FP | FN | Total Security Cost | Net Savings vs. No Detection |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **No-Detection Baseline** | — | 0 | 0 | 110 | \$1,650,000 | \$0 |
| **Isolation Forest (F1-Tuned)** | `0.53472` | 54 | 141 | 56 | \$855,150 | \$794,850 (48.2%) |
| **XGBoost (F1-Tuned)** | `0.84000` | 100 | 2 | 10 | \$165,100 | \$1,484,900 (90.0%) |
| **Isolation Forest (Cost-Tuned)** | `0.46531` | 110 | 2,426 | 0 | \$137,800 | \$1,512,200 (91.6%) |
| **Dual-Layer Ensemble (Cost-Tuned)** | `0.13756` | 108 | 338 | 2 | \$63,100 | \$1,586,900 (96.2%) |
| **XGBoost (Cost-Tuned)** | `0.05905` | 109 | 344 | 1 | **\$48,550** | **\$1,601,450 (97.1%)** |

- **TreeSHAP Verification**: Exact additivity verified on held-out test events (`2.44e-06` max error on XGBoost log-odds margins; `3.33e-16` max error on Isolation Forest path-length score reconstruction).
- **Top Global XGBoost Threat Drivers**: `log_bytes_transferred` (36.1% mean $|SHAP|$ share), `user_bytes_deviation` (7.6%), `dest_local_storage` (6.2%), `action_write` (5.7%), `action_preview` (5.7%), `hour_of_day` (4.3%), `is_sensitive_file` (3.9%), and `graph_user_degree` (3.4%).
- **Exported Phase 4 Artifacts**: [`reports/phase4_report.json`](reports/phase4_report.json), [`reports/top_alerts_explanations.json`](reports/top_alerts_explanations.json), and SHAP/cost visualizations in `reports/figures/`.

---

##  CMU-CERT r4.2 Real-Data 4-Class Benchmark (End-of-Day Detection Track)

Alongside the synthetic benchmark above, this repository provides a dedicated, isolated pipeline for the **CMU-CERT Release 4.2** dataset:

- **Raw Telemetry & Scale:** `32,770,222` raw events across **five telemetry sources** (`logon.csv`, `device.csv`, `file.csv`, `email.csv`, and `http.csv`) plus 18 monthly `LDAP` organizational snapshots, aggregated into **`330,452` `(user_id, calendar_date)` user-day records**.
- **Policy B Ground-Truth Labeling:** `329,486` Normal (`0`), `85` Scenario 1 — Data Exfiltration (`1`), `861` Scenario 2 — Intellectual Property Theft (`2`), and `20` Scenario 3 — IT Sabotage (`3`) user-days across four classification categories (`multi:softprob`, `num_class=4`).
- **Primary Model (Experiment B — 89 Selected Features):** Removes 5 brittle scenario-specific URL/composite indicators (`http_job_site_count`, `http_leak_site_count`, `http_keylogger_site_count`, `http_upload_site_count`, `job_browse_plus_usb_flag`), eliminating benign job-browsing false positives and stabilizing balanced class weighting (`weight_power=0.5`, Standard Argmax default classification rule, with validation-tuned `q=0.995` kept as an optional high-recall SOC alert-budget rule).
- **Architecture & Explainability:** Combines 4-class **XGBoost** (`multi:softprob`) with an independent normal-trained **Isolation Forest** anomaly layer, **past-only NetworkX graph features** (`user -> PC`, `USB PC`, `external email domain`, `HTTP domain`), multi-class **TreeSHAP** explanations (verified exact additivity within `3.89e-06`), and the **Streamlit End-of-Day Insider-Threat Detection Dashboard**.

### Experiment B Primary Benchmark Metrics (Held-Out Test Evaluation)

| Protocol | Accuracy | Macro F1 | Binary PR-AUC | S1 F1 (Recall) | S2 F1 (Recall) | S3 F1 (Recall) | Test Class Distribution |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Exp 1: User-Disjoint (600/200/200 users)** | **99.96%** (`0.999609`) | **0.9573** | **0.9734** | `0.8947` (`0.8500`) | `0.9345` (`0.9128`) | `1.0000` (`1.0000`) | `66,343` S0, `20` S1, `172` S2, `4` S3 |
| **Exp 2: Chronological (`2010-01` -> `2011-05`)** | **99.98%** (`0.999754`) | **0.8521** | **0.9837** | `0.7778` (`0.7778`) | `0.9642` (`0.9427`) | `0.6667` (`1.0000`) | `64,863` S0, `9` S1, `157` S2, `2` S3 |

- **Isolation Forest & Dual-Layer Ensemble (Experiment B):** Normal-trained unsupervised Isolation Forest achieves `0.8964` ROC-AUC (`Exp 1`) / `0.8722` ROC-AUC (`Exp 2`) independently (`iso_anomaly_score` kept distinct from XGBoost probabilities); Dual-Layer Ensemble (`w=0.95`) achieves `0.9194` F1 (`Exp 1`) and `0.9547` F1 (`Exp 2`). At a tight `0.50%` triage budget on Exp 1, XGBoost captures `97.45%` of threats (`191/196`), and on Exp 2 achieves `97.53%` Precision@0.25% (`158/162`).
- **End-of-Day Detection vs. Prospective Prediction:** Experiment B performs **end-of-day same-day insider-threat detection** because `62` of its `89` features summarize activity logged across calendar day `t` (`00:00:00-23:59:59`). It must **not** be presented as a prospective predictor: when strictly restricted to the `27` features available before day `t` begins (Experiment D prospective research baseline), `Macro F1` drops to `0.4270` (`Exp 1`) and `0.4600` (`Exp 2`), and Scenario 3 recall drops to `0.0000`.
- **Scenario 3 Statistical Uncertainty:** Across the full dataset there are only **`20` Scenario 3 positive user-days** (`4` test positives in Exp 1; `2` in Exp 2). Consequently, Scenario 3 precision, recall, and F1 carry wide confidence bounds (Wilson 95% CI `[0.5101, 1.0000]` for `4/4`; `[0.3424, 1.0000]` for `2/2`) and cannot support strong generalization claims for Scenario 3 alone.
- **Reports, Audit & Archived Experiments:** [`reports/cert_r42_dataset_audit.md`](reports/cert_r42_dataset_audit.md), [`reports/cert_r42_ground_truth_audit.md`](reports/cert_r42_ground_truth_audit.md), [`reports/cert_r42/leakage_audit/leakage_and_evaluation_audit.md`](reports/cert_r42/leakage_audit/leakage_and_evaluation_audit.md), [`reports/cert_r42/final_model_selection_report.md`](reports/cert_r42/final_model_selection_report.md), [`reports/cert_r42/evaluation_report.json`](reports/cert_r42/evaluation_report.json), and [`archive/cert_r42/experiments/`](archive/cert_r42/experiments/).

---

##  Synthetic Data & Ground Truth Disclaimer

The synthetic access logs (`data/raw/access_logs.csv`) include an `is_anomaly` column representing synthetic ground truth.

> [!IMPORTANT]
> **Ground-Truth Safeguard**: The `is_anomaly` column is generated solely via controlled simulation rules to evaluate detection performance. It **must never** be included in model training matrices or feature engineering pipelines. Doing so would cause label leakage and invalidate model validity. In our pipeline, `is_anomaly` is strictly quarantined in `data/processed/targets.csv`.

In production cybersecurity environments, absolute ground-truth labels are rarely available due to unconfirmed incidents, reporting delays, and stealthy adversaries. Synthetic benchmark labels provide a controlled baseline to measure detection recall, precision, and alert fatigue.

---

##  Roadmap & Development Status

| Phase | Milestone | Status |
| :--- | :--- | :---: |
| **Phase 1** | Repository foundation, reproducible data generator, schema validation, Pytest suite | **Completed** |
| **Phase 2** | Data cleaning, temporal & behavioral feature engineering, past-only NetworkX graph features | **Completed** |
| **Phase 3** | Anomaly detection (Isolation Forest) & Supervised classification (XGBoost) | **Completed** |
| **Phase 4** | Model explainability (SHAP) & Security cost evaluation (Precision@K) | **Completed** |
| **Phase 5** | Streamlit SOC analyst investigation dashboard | **Completed** |
