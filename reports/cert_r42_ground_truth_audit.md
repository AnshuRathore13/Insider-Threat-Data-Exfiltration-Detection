# CMU-CERT r4.2 Ground-Truth-Only Audit Report

**Archive Verified:** `data/raw/answers.tar.bz2` (`1,254,678` bytes, bzip2 magic `BZh`, `202` archive members)  
**Extracted Location:** `data/raw/answers/`  
**Existing Telemetry Status:** Untouched (`data/raw/r4.2/r4.2/` and `data/raw/access_logs.csv` unmodified)  
**Pipeline Status:** Ground-truth-only audit — no models trained, no source code modified, no commits or pushes made.

---

## 1. Archive Verification & Extracted Contents

Pre-extraction verification confirmed `data/raw/answers.tar.bz2` is a valid bzip2 tar archive (`BZh` header) containing `202` entries rooted under `answers/`. Extraction into `data/raw/answers/` produced:

- `data/raw/answers/insiders.csv` (`13,792` bytes, `191` incident rows across releases `2`, `3.1`, `3.2`, `4.1`, `4.2`, `5.1`, `5.2`, `6.1`, `6.2`)
- `data/raw/answers/scenarios.txt` (`1,055` bytes, official descriptions for Scenarios 1–5)
- `data/raw/answers/readme.txt` (`820` bytes, format specification for incident observable files)
- `data/raw/answers/license.txt` (`3,923` bytes)
- `data/raw/answers/r4.2-1/` (**30** CSV files: `r4.2-1-<USER>.csv`)
- `data/raw/answers/r4.2-2/` (**30** CSV files: `r4.2-2-<USER>.csv`)
- `data/raw/answers/r4.2-3/` (**10** CSV files: `r4.2-3-<USER>.csv`)

> **Important Format Note (`answers/readme.txt`):** The per-incident files in `r4.2-{1,2,3}/` are **variable-length interleaved logs**, not fixed-schema CSVs. Each row prefixes the raw telemetry row with its source table name (`logon`, `device`, `file`, `email`, or `http`).

---

## 2. Malicious Users & Scenario Mappings (`insiders.csv`, `dataset == 4.2`)

In `data/raw/answers/insiders.csv`, `dataset == 4.2` contains exactly **70 rows** corresponding to **70 unique malicious users** (`0` users appear in more than one scenario):

- **Scenario 1 (`r4.2-1`, 30 users):** `AAM0658`, `AJR0932`, `BDV0168`, `BIH0745`, `BLS0678`, `BTL0226`, `CAH0936`, `DCH0843`, `EHB0824`, `EHD0584`, `FMG0527`, `FTM0406`, `GHL0460`, `HJB0742`, `JMB0308`, `JRG0207`, `KLH0596`, `KPC0073`, `LJR0523`, `LQC0479`, `MAR0955`, `MAS0025`, `MCF0600`, `MYD0978`, `PPF0435`, `RAB0589`, `RGG0064`, `RKD0604`, `TAP0551`, `WDD0366`
- **Scenario 2 (`r4.2-2`, 30 users):** `AAF0535`, `ABC0174`, `AKR0057`, `CCL0068`, `CEJ0109`, `CQW0652`, `DIB0285`, `DRR0162`, `EDB0714`, `EGD0132`, `FSC0601`, `HBO0413`, `HXL0968`, `IJM0776`, `IKR0401`, `IUB0565`, `JJM0203`, `KRL0501`, `LCC0819`, `MDH0580`, `MOS0047`, `NWT0098`, `PNL0301`, `PSF0133`, `RAR0725`, `RHL0992`, `RMW0542`, `TNM0961`, `VSS0154`, `XHW0498`
- **Scenario 3 (`r4.2-3`, 10 users):** `BBS0039`, `BSS0369`, `CCA0046`, `CSC0217`, `GTD0219`, `JGT0221`, `JLM0364`, `JTM0223`, `MPM0220`, `MSO0222`

### Scenario Summary, Date Ranges & Telemetry Modality Mapping

| Scenario | Description (`scenarios.txt`) | Malicious Users | Date Span (`min start` → `max end`) | Duration / Incident (Days: Min / Med / Max) | Total Answer Events | Modality Breakdown |
| :---: | :--- | :---: | :--- | :---: | ---: | :--- |
| **1** | After-hours logon + removable drive + upload to `wikileaks.org`, followed by departure | 30 | `2010-07-07 20:05:29` → `2011-03-03 01:01:02` | `0.01` / `6.19` / `10.86` | **345** | `logon`: 138, `device`: 138, `http`: 69 (`file`: 0, `email`: 0) |
| **2** | Job-search browsing + competitor email solicitation + elevated thumb-drive theft before leaving | 30 | `2010-06-14 09:25:31` → `2011-04-14 20:58:56` | `44.08` / `56.19` / `58.46` | **6,765** | `http`: 3,738, `device`: 2,607, `email`: 420 (`logon`: 0, `file`: 0) |
| **3** | Disgruntled sysadmin downloads keylogger, copies to supervisor's PC via USB, logs in as supervisor next day & sends panic mass email, then leaves | 10 | `2010-06-10 07:54:10` → `2011-04-29 20:04:27` | `1.26` / `1.41` / `1.48` | **213** | `logon`: 60, `http`: 53, `email`: 50, `device`: 40, `file`: 10 |
| **Total** | **All r4.2 Scenarios** | **70** | `2010-06-10 07:54:10` → `2011-04-29 20:04:27` | — | **7,323** | `http`: 3,860, `device`: 2,785, `email`: 470, `logon`: 198, `file`: 10 |

### Referential Integrity Verification Against Raw Telemetry
Cross-checking all `7,323` event IDs from the 70 answer files against the 5 raw CSVs in `data/raw/r4.2/r4.2/` confirmed **100.0% exact matching**:
- `logon.csv`: **198 / 198** matched
- `device.csv`: **2,785 / 2,785** matched
- `file.csv`: **10 / 10** matched
- `email.csv`: **470 / 470** matched
- `http.csv`: **3,860 / 3,860** matched

---

## 3. What Scenario Labels Actually Describe (Users vs. Windows vs. Events)

Inspecting `insiders.csv` alongside all 70 observable files shows that CERT r4.2 ground truth operates at **three hierarchical levels simultaneously**:
1. **User-Episode (`insiders.csv`):** Each row identifies one primary malicious actor (`user`), their `scenario` (`1`, `2`, or `3`), and the episode's `[start, end]` timestamp bounds.
2. **Individual Observable Events (`r4.2-{1,2,3}/*.csv`):** Each file lists the **exact raw events** injected for that campaign. Crucially:
   - Not all events by a malicious user during `[start, end]` are malicious—most daytime work events inside a 56-day Scenario 2 span are normal business activity, and Scenario 1 users have days with zero attack events inside `[start, end]`.
   - Conversely, in **Scenario 3**, `50` of the `213` answer-key events carry a **non-insider `user_id`** (`FAW0032` for 8 incidents on `PC-5866`; `FBA0348` for 2 incidents on `PC-8486`).

---

## 4. Ambiguous Labels, Attribution Edge Cases & Overlap Audit

### Critical Finding: Scenario 3 Supervisor Account Attribution (`50` Events)
Neither `FAW0032` nor `FBA0348` is listed in `insiders.csv` (they are the targeted supervisors). For each of the 10 Scenario 3 episodes:
1. **Day 1 (`20` `email` events — `2` per incident):** The supervisor (`FAW0032` or `FBA0348`) sends reassuring, completely benign replies to the disgruntled admin's complaint emails (e.g., `"lets talk hard job you are appreciated valued employee"`). **These 20 events are contextual conversation turns, NOT malicious acts by the supervisor.**
2. **Day 2 (`20` `logon`/`logoff` + `10` `email` events = `30` events — `3` per incident):** The insider (`BBS0039`, etc.) logs onto the supervisor's PC (`PC-5866` or `PC-8486`) using the supervisor's keylogged credentials (`user = FAW0032` or `FBA0348`) and sends the panic mass email. **Here, the raw `user` column records the compromised victim account (`FAW0032`/`FBA0348`), while the insider also has their own `Logon`/`Logoff` (`2` events) on that same supervisor PC just minutes earlier.**

### Modality Coverage Limitations Across Scenarios
- **Scenario 1** answer files contain **0 `file.csv` rows** and **0 `email.csv` rows** (even though the insider connects a thumb drive and uploads to `wikileaks.org`).
- **Scenario 2** answer files contain **0 `file.csv` rows** and **0 `logon.csv` rows** (the answer key records `device` connect/disconnect, `http` job searches, and `email` competitor communications, without flagging specific `file.csv` copy IDs).
- **Scenario 3** is the only scenario with `file.csv` answer-key rows (`10` total — 1 keylogger `.exe` copy per admin).
- **Scenario Overlaps:** `0` user-days belong to multiple scenarios (`multi_scenario_user_days = 0`). `0` users participate in multiple scenarios.

---

## 5. Class Distribution Across User-Day Labeling Policies

Across the full 18-month telemetry (`2010-01-02` → `2011-05-17`), unioning all active `(user_id, calendar_date)` pairs across `logon`, `device`, `file`, `email`, and `http` yields **`330,452` active user-days** (`0` answer-key user-days are missing from telemetry).

| Labeling Policy | Definition of `is_anomaly = 1` | Malicious User-Days | Normal User-Days | Positive Prevalence | Assessment |
| :--- | :--- | ---: | ---: | :---: | :--- |
| **Policy A (Raw `event_user`)** | `(event_user, date)` has ≥ 1 answer-key event | 986 | 329,466 | **0.2984%** | **Flawed:** Marks 10 benign Day-1 supervisor reply days (`FAW0032`/`FBA0348`) as malicious. |
| **Policy B (Primary `insider_user` Event-Verified)** | `(insider_user, date)` from `insiders.csv` has ≥ 1 answer-key event on `date` | **966** | **329,486** | **0.2923%** | **Recommended Clean Primary Policy:** Zero false-attribution of benign Day-1 supervisor replies; zero empty-day window noise. |
| **Policy B+ (Insider + Day-2 Masquerade Sessions)** | Policy B (`966`) + the `10` Day-2 masqueraded `(supervisor_user, date)` `Logon+Email` sessions | 976 | 329,476 | **0.2954%** | **Optional Compromised-Account Policy:** Flags hijacked Day-2 victim sessions too, while excluding Day-1 benign replies. |
| **Policy C (`[start, end]` Calendar Window)** | `(insider_user, date)` active in telemetry and `start_date <= date <= end_date` | 1,364 | 329,088 | **0.4128%** | **Noisy:** Injects `398` intervening normal workdays (`29.2%` of positives) that contain `0` malicious events. |

### Exact Breakdown Under Recommended Policy B (`966` Malicious User-Days)

| Class / Scenario | User-Days | Share of Total (`330,452`) | Share of Malicious (`966`) | Unique Malicious Users | Total Answer Events |
| :--- | ---: | :---: | :---: | :---: | ---: |
| **Benign (`0`)** | 329,486 | 99.7077% | — | 930 benign + normal days of 70 insiders | — |
| **Scenario 1 (`1`)** | 85 | 0.0257% | 8.80% | 30 | 345 |
| **Scenario 2 (`2`)** | 861 | 0.2606% | 89.13% | 30 | 6,765 |
| **Scenario 3 (`3`)** | 20 | 0.0061% | 2.07% | 10 | 213 *(163 insider + 50 supervisor ID)* |
| **Total Malicious (`1`)** | **966** | **0.2923%** | **100.00%** | **70** | **7,323** |

### Monthly Timeline Distribution of Malicious Answer Events (Splitting Impact)

| Month | Scenario 1 Events | Scenario 2 Events | Scenario 3 Events | Total Answer Events |
| :--- | ---: | ---: | ---: | ---: |
| `2010-01` – `2010-05` | 0 | 0 | 0 | **0** *(5-month clean baseline)* |
| `2010-06` | 0 | 211 | 43 | **254** |
| `2010-07` | 75 | 931 | 45 | **1,051** |
| `2010-08` | 35 | 1,137 | 19 | **1,191** |
| `2010-09` | 70 | 850 | 12 | **932** |
| `2010-10` | 65 | 677 | 30 | **772** |
| `2010-11` | 20 | 678 | 22 | **720** |
| `2010-12` | 20 | 509 | 19 | **548** |
| `2011-01` | 20 | 467 | 0 | **487** |
| `2011-02` | 35 | 677 | 0 | **712** |
| `2011-03` | 5 | 517 | 0 | **522** |
| `2011-04` | 0 | 111 | 23 | **134** |
| `2011-05` | 0 | 0 | 0 | **0** |

> **Critical Splitting Implication:** A naive chronological split (e.g., last 15% of calendar days `~2011-03`–`2011-05`) leaves **Scenario 1 with only 5 events** (ending `2011-03-03`) and **Scenario 3 with only 1 user** (`JLM0364` on `2011-04-28/29`). Therefore, a **stratified user-disjoint split** (`GroupStratified` across the 70 insiders + 930 normal users) alongside a **chronological ablation** (`2010-01`–`2010-11` Train, `2010-12`–`2011-01` Val, `2011-02`–`2011-05` Test) is essential to evaluate both temporal and cross-employee generalization.

---

## 6. Leakage-Safe User-Day Target-Generation Procedure

When approved for implementation, `targets_cert.parquet` / `targets_cert.csv` should be built in complete isolation from `features_cert`:
1. **Enumerate Active Population Purely from Telemetry:** Stream `logon`, `device`, `file`, `email`, and `http` to extract the unique sorted universe of active `(user_id, date)` pairs (`330,452` rows). Never read `answers/` during feature extraction.
2. **Parse Official Answer Key Independently:** Read `insiders.csv` (`dataset == 4.2`) and all `70` files in `r4.2-{1,2,3}/`, validating every `(modality, event_id)` against the raw logs and attaching `(insider_user, event_user, scenario_id, date, modality)`.
3. **Apply Deterministic Policy B (Primary) + Metadata Flags:**
   - Set `is_anomaly = 1` and `scenario_id` ∈ `{1, 2, 3}` when `(user_id, date)` matches `(insider_user, date)` in the parsed answer table; `is_anomaly = 0` (`scenario_id = 0`) otherwise.
   - Optionally store `is_masquerade_victim_day = 1` (not used as a feature!) on the `10` Day-2 `(FAW0032/FBA0348, date)` rows so evaluators can report both Policy B and Policy B+ cleanly.
4. **Strict Quarantine:** Keep `user_id`, `date`, `is_anomaly`, `scenario_id`, and `answer_event_count` strictly inside `targets_cert`, enforcing the existing `chronological_split` / leakage guard (`prohibited` column check) before any model training.

---

## 7. Examples of Labeled User-Days (Observed Directly in Extracted Files)

### Positive Examples (`is_anomaly = 1` under Policy B)

| Scenario | `user_id` | `date` | Answer Events on Day | Modalities Observed in Answer Key | Scenario 3 Victim-Day Note |
| :---: | :--- | :--- | :---: | :--- | :--- |
| **1** | `AAM0658` | `2010-10-23` | 5 | `logon`: 2, `device`: 2, `http`: 1 | — |
| **1** | `AAM0658` | `2010-10-29` | 5 | `logon`: 2, `device`: 2, `http`: 1 | — |
| **1** | `AJR0932` | `2010-09-10` | 5 | `logon`: 2, `device`: 2, `http`: 1 | — |
| **2** | `AAF0535` | `2010-06-28` | 8 | `http`: 8 | — |
| **2** | `AAF0535` | `2010-08-03` | 14 | `device` + `http` / `email` spike | — |
| **3** | `BBS0039` | `2010-08-12` | 12 | `device`: 4, `http`: 3, `email`: 2, `logon`: 2, `file`: 1 | Same day: `FAW0032` has 2 benign reply emails (`event_user=FAW0032`) |
| **3** | `BBS0039` | `2010-08-13` | 2 | `logon`: 2 (on supervisor `PC-5866`) | Same day: `FAW0032` has 2 masqueraded `logon` + 1 panic `email` |

### Normal Examples (`is_anomaly = 0`)

| `user_id` | `date` | `is_anomaly` | `scenario_id` | Notes |
| :--- | :--- | :---: | :---: | :--- |
| `AAE0190` | `2010-01-04` | 0 | 0 | Active baseline employee (`0` events in `answers/`) |
| `AAE0190` | `2010-01-05` | 0 | 0 | Active baseline employee (`0` events in `answers/`) |
| `FAW0032` | `2010-08-12` | 0 *(Policy B)* | 0 | Benign supervisor reply emails to `BBS0039` |

---

*Awaiting your approval before implementing the CERT r4.2 feature, target-generation, and evaluation pipeline.*
