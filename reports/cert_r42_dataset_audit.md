# CMU-CERT r4.2 Dataset Reconnaissance & Audit Report

**Audit Scope:** `data/raw/r4.2/r4.2/`  
**Pipeline Status:** Reconnaissance only — existing synthetic pipeline (`src/`, `data/processed/`, `models/`) untouched; no models trained; no commits or pushes made.

---

## 1. File Inventory & Schemas

Directory inspected: `data/raw/r4.2/r4.2/` (plus `data/raw/`).

| Artifact | Size (Bytes) | Size (Human) | Columns / Schema | Notes |
| :--- | ---: | ---: | :--- | :--- |
| `logon.csv` | 58,514,706 | 55.80 MB | `id`, `date`, `user`, `pc`, `activity` | `activity` in `{Logon, Logoff}`; `date` format `MM/DD/YYYY HH:MM:SS` |
| `device.csv` | 28,982,749 | 27.64 MB | `id`, `date`, `user`, `pc`, `activity` | `activity` in `{Connect, Disconnect}` (removable USB/thumb drive) |
| `file.csv` | 193,055,265 | 184.11 MB | `id`, `date`, `user`, `pc`, `filename`, `content` | Copies to removable media; `content` = hex file header + space-separated keywords |
| `email.csv` | 1,362,101,939 | 1.27 GB | `id`, `date`, `user`, `pc`, `to`, `cc`, `bcc`, `from`, `size`, `attachments`, `content` | **Schema note:** actual header is `attachments` (not `attachment_count` as stated in `readme.txt`) |
| `http.csv` | 14,536,257,467 | 13.54 GB | `id`, `date`, `user`, `pc`, `url`, `content` | Largest telemetry stream (~28.43M rows); requires chunked/streaming ingestion |
| `psychometric.csv` | 44,672 | 43.6 KB | `employee_name`, `user_id`, `O`, `C`, `E`, `A`, `N` | Big Five personality scores (Openness, Conscientiousness, Extraversion, Agreeableness, Neuroticism) |
| `LDAP/*.csv` (18 files) | 2,519,708 | 2.40 MB | `employee_name`, `user_id`, `email`, `role`, `business_unit`, `functional_unit`, `department`, `team`, `supervisor` | Monthly snapshots `2009-12.csv` through `2011-05.csv` |
| `readme.txt` | 6,613 | 6.5 KB | Unstructured text | Release 4.2 generator notes and errata |
| `license.txt` | 3,923 | 3.8 KB | Unstructured text | ExactData license text |
| **Separate `answers` archive** | **MISSING** | — | Expected: `insiders.csv`, `r4.2-1/`, `r4.2-2/`, `r4.2-3/` | **Not present** in `data/raw/` or `Downloads` at time of audit |

---

## 2. Empirical Dataset Statistics

Measured directly across all files in `data/raw/r4.2/r4.2/` (streaming `http.csv` via PyArrow C++ CSV reader):

| File | Row Count | Unique Users | Unique PCs | Date Range | Missing Values |
| :--- | ---: | ---: | ---: | :--- | :--- |
| `logon.csv` | 854,859 | 1,000 | 1,003 | `2010-01-02 06:49:00` → `2011-05-17 06:43:35` | `0` across all columns |
| `device.csv` | 405,380 | 265 | 971 | `2010-01-02 07:21:06` → `2011-05-16 23:22:34` | `0` across all columns |
| `file.csv` | 445,581 | 264 | 956 | `2010-01-02 07:23:14` → `2011-05-16 23:22:34` | `0` across all columns |
| `email.csv` | 2,629,979 | 1,000 | 1,000 | `2010-01-02 07:11:45` → `2011-05-16 21:16:26` | `cc`: 1,617,054; `bcc`: 2,212,977 (all others `0`) |
| `http.csv` | 28,434,423 | 1,000 | 1,000 | `2010-01-02 06:55:16` → `2011-05-16 21:23:10` | `0` across all columns |
| `psychometric.csv` | 1,000 | 1,000 | — | Static | `0` across all columns |
| `LDAP/*.csv` (18 files) | 16,743 | 1,000 (ever) | — | `2009-12` → `2011-05` | `functional_unit`: 36; `department`: 252; `team`: 2,194; `supervisor`: 18 |

**Total Telemetry Events:** `32,770,222` events across the 5 behavioral log tables (`logon`, `device`, `file`, `email`, `http`).

### Key Domain Observations from Direct Inspection
1. **Identity & Subset Alignment:**
   - The exact same `1,000` users appear in `logon.csv`, `email.csv`, `http.csv`, `psychometric.csv`, and across the `LDAP` union.
   - Only `265` users appear in `device.csv` and `264` in `file.csv` (every `file.csv` user is in `device.csv`; `KPC0073` connected a device without copying files).
2. **Activity & Payload Distributions:**
   - `logon.csv`: `Logon` = 470,591 vs. `Logoff` = 384,268 (86,323 more logons than logoffs because screen unlocks are logged as `Logon` while screen locks are not logged, per `readme.txt`).
   - `logon.csv` PC multiplicity: 320 users log onto >1 PC (min=1, median=1, max=720 PCs per user — reflecting `ITAdmin` global privileges and 100 shared lab machines).
   - `device.csv`: `Connect` = 203,339 vs. `Disconnect` = 202,041 (1,298 unclosed connects, e.g., machine powered off before ejecting drive).
   - `file.csv` extensions (445,581 events): `.doc` (285,897), `.pdf` (87,953), `.txt` (23,033), `.jpg` (22,895), `.zip` (22,829), `.exe` (2,974).
   - `email.csv`: `size` ranges from `6,182` to `141,909` bytes (mean `29,992.3` bytes); `attachments` ranges `0` to `9` (`563,296` emails / `21.4%` have `attachments > 0`); in a 100k-row sample, `43.72%` of emails include at least one non-`@dtaa.com` external recipient in `to`.
   - `psychometric.csv`: `O, C, E, A, N` values span `10`–`50` (means `28.8`–`33.2`).
3. **Organizational Attrition & LDAP Nulls:**
   - Active employees in `LDAP` decline monotonically from `1,000` (`2009-12.csv`) to `845` (`2011-05.csv`) — `155` departures over the 18-month window.
   - `42` unique roles, `22` unique departments, and `6` functional units exist.
   - `department` and `team` are legitimately `NaN` for executive roles (`President`, `VicePresident`, `AdministrativeAssistant`), and `functional_unit` is `NaN` for the President's assistant (`PBP0002`). Joins must coalesce `department -> functional_unit -> "Executive_Unassigned"`.

---

## 3. Ground-Truth Structure & Gap Notice

> [!IMPORTANT]
> **Missing Dependency (`answers` archive):** The separate CMU-CERT `answers` archive (`answers.tar.bz2`, containing `insiders.csv` and per-incident CSVs) is **not present** in `data/raw/` or `Downloads`. Because ground-truth labels must never be invented or inferred from anomalous behavior, exact malicious user counts, exact event counts, and exact scenario timestamps **cannot be verified locally until `answers` is downloaded and extracted**.

### Expected Structure (Per CMU-CERT r4.2 Specification — Pending Local Verification)
- `answers/insiders.csv`: Master index listing each malicious insider (`dataset`, `scenario`, `details`, `user`, `start`, `end`).
- `answers/r4.2-1/`, `answers/r4.2-2/`, `answers/r4.2-3/`: Per-insider CSV files containing the exact malicious event rows (`id`, `date`, `user`, `pc`, ... across `logon`/`device`/`file`/`email`/`http`) belonging to each red-team campaign.
- `readme.txt` confirms `r4.2` is a **"dense needles"** dataset (*"This is a 'dense needles' dataset. There is an unrealistically high amount of red team data interspersed"*), and states that event `id` values are unique within a CSV file but not guaranteed globally unique across different CSV files.

---

## 4. Three Official Insider-Threat Scenarios (r4.2 Benchmark)

*(Benchmark definitions per CMU-CERT r4.2 documentation; exact user IDs and date spans require local `answers/insiders.csv` inspection.)*

| Scenario | Threat Pattern | Primary Telemetry Sources | Distinguishable? |
| :--- | :--- | :--- | :--- |
| **Scenario 1: Data Exfiltration (WikiLeaks)** | User who did not previously work after hours or use removable media begins logging in after hours, using thumb drives (`device.csv` / `file.csv`), and uploading data to external sites such as `wikileaks.org` (`http.csv`), often leaving the org shortly afterward. | `logon.csv`, `device.csv`, `file.csv`, `http.csv`, `LDAP` | **Yes** — distinct combination of after-hours logon + USB usage + suspicious/WikiLeaks HTTP uploads. |
| **Scenario 2: IP Theft / Competitor Solicitation** | Employee visits job-search websites (`http.csv`), communicates with external/competitor email addresses (`email.csv`), and sharply increases copying proprietary files onto removable media (`device.csv`, `file.csv`) prior to departure. | `http.csv`, `email.csv`, `device.csv`, `file.csv`, `LDAP` | **Yes** — job-search HTTP signals + external email + USB spike, typically daytime/pre-resignation. |
| **Scenario 3: IT Sabotage / Keylogger & Masquerading** | Disgruntled `ITAdmin` / privileged user downloads a keylogger (`http.csv` / `.exe`), transfers it via thumb drive (`device.csv`, `file.csv`) onto a supervisor's/coworker's PC, logs in as that supervisor the next day (`logon.csv`), sends mass panic/disruptive emails (`email.csv`), and leaves immediately. | `logon.csv`, `device.csv`, `file.csv`, `email.csv`, `LDAP` (`role=ITAdmin`) | **Partially at event level, Yes at user-day / session level** — keylogger `.exe` + cross-PC/supervisor logon + mass email burst. |

### Event-Level vs. User-Day Label Granularity & Class Imbalance
- **Can exact event-level labels be obtained?** Once `answers` is extracted, the per-incident CSVs in `r4.2-{1,2,3}/` list the specific raw event `id`s involved in each red-team episode, so **both event-level labels and user-day labels** can be constructed without guessing.
- **Why single-event classification is weak for multi-modal threats:** In `r4.2`, an attack spans multiple tables (`http` job search + `device` connect + `file` copy + `logon` on another PC). A single `http.csv` row (`28.43M` rows total) or single `logon` row lacks the cross-table context needed to separate scenarios reliably.
- **Class Imbalance:** With `32.77M` raw events (`~500` days × `1,000` users ≈ `~450k`–`500k` active user-days), positive malicious events/user-days are heavily outnumbered (typically `< 0.5%`–`2%` even in dense-needle `r4.2`), requiring `PR-AUC`, `Precision@K`, `Recall@K`, `scale_pos_weight`, and cost-sensitive evaluation—matching our existing Phase 3/4 design.

---

## 5. Proposed Prediction Unit & Label-Generation Strategy

### Recommended Prediction Unit: **User-Day (`user_id`, `date`)** *(Primary)* + **Event-Level Drilldown on High-Risk Channels** *(Secondary)*
- **Primary Unit (`user_id`, `calendar_date`):**
  - Aggregates all 5 telemetry tables (`logon`, `device`, `file`, `email`, `http`) for an active user on a given day into one unified behavioral feature vector (`~300k–450k` total rows instead of `32.77M` raw rows).
  - Directly captures cross-channel attack chains (e.g., Scenario 1's after-hours logon + USB connect + HTTP upload; Scenario 2's job-site browsing + USB file copy; Scenario 3's `.exe` USB copy + foreign PC logon).
  - Keeps graph construction, TreeSHAP, and Streamlit triage fast and memory-safe.
- **Secondary Drilldown (Optional Phase 2):** Within flagged high-risk user-days, individual `file.csv` / `email.csv` / `device.csv` events can be surfaced in the SOC dashboard for analyst inspection.

### Label-Generation Strategy (Zero Heuristic Labeling)
1. **Strict Ground-Truth Source:** Labels come **exclusively** from the extracted `answers/insiders.csv` and `answers/r4.2-{1,2,3}/*.csv` files.
2. **User-Day Labeling Rule:** A `(user_id, date)` record receives `is_anomaly = 1` (and `scenario_id` ∈ `{1, 2, 3}`) **if and only if** at least one event `id` from `answers/r4.2-{1,2,3}/` occurs for that `user_id` on that `date` (verified against `insiders.csv` `[start, end]` window). All other active `(user_id, date)` pairs receive `is_anomaly = 0`.
3. **Quarantine:** `is_anomaly`, `scenario_id`, `user_id`, and `date` remain strictly in `targets.csv`, never in `features.csv`.

---

## 6. Potential Leakage Risks

1. **Answer-Key Leakage:** Never merge `insiders.csv` columns (`start`, `end`, `details`, `scenario`) into `features.csv`.
2. **LDAP Departure / Termination Lookahead:** `LDAP` shrinks from 1,000 to 845 users over 18 months. Knowing a user *will* disappear next month is future leakage. Only use the **prior/current month's LDAP snapshot** (`2009-12` for `2010-01`, etc.) and never derive "days until termination."
3. **Entity Memorization via `psychometric.csv` & Static User Traits:** `O, C, E, A, N` are fixed per user (`1,000` rows). If the same insider user appears in train and test (or if a tree memorizes `O=37, C=19, E=41...` uniquely identifying one employee), the model learns *who* the insider is rather than *malicious behavior*. **Recommendation:** Exclude `psychometric.csv` (and raw `user_id`/`email`) from primary behavioral models, or evaluate it only in an ablation under user-disjoint splits.
4. **Rolling Baseline & Graph Lookahead:** Rolling z-scores (`user_bytes_deviation`), user cumulative counts, and NetworkX graphs (user-PC, user-email-recipient, user-domain) must be computed strictly **past-only** (`< t`, never `<= t` or full-horizon).
5. **Cross-Table Event `id` Collision:** Per `readme.txt`, `id` is unique within a CSV file but not guaranteed unique across CSVs—always namespace event IDs (`logon:{id}`, `file:{id}`, etc.) when joining with `answers`.
6. **"Dense Needles" Realism Caveat:** `readme.txt` explicitly notes `r4.2` injects an unrealistically high volume of red-team events; absolute precision on `r4.2` will overestimate production SOC precision.

---

## 7. Mapping Existing Engineered Features to CMU-CERT r4.2

| Existing Synthetic Feature Family | Directly Derivable? | CERT r4.2 Mapping & Adaptation Required |
| :--- | :---: | :--- |
| **Temporal / Circadian** (`hour_of_day`, `day_of_week`, `is_weekend`, `is_after_hours`, `user_unusual_hour_ratio`) | **Yes** | Directly derivable from `date` in `logon.csv`, `device.csv`, `file.csv`, `email.csv`, `http.csv`. At user-day level: first logon hour, last logoff hour, after-hours event counts/ratios per modality. |
| **Transfer Volume** (`log_bytes_transferred`, `user_bytes_deviation`, `user_prior_total_bytes`) | **Partial** | `email.csv` has exact `size` (bytes) and `attachments`. **`file.csv` has NO byte size column** — must substitute file copy counts, `.zip`/`.exe`/`.doc` extension counts, and `content` keyword length as proxies (never fabricate synthetic byte sizes). |
| **Action & Channel One-Hots** (`action_*`, `dest_*`) | **Partial** | Modality counts serve as actions/channels: `logon/logoff` (`logon.csv`), `usb_connect/disconnect` (`device.csv`), `usb_file_copy` (`file.csv`), `email_sent` + `has_external_recipient` (`email.csv`), `http_visit` (`http.csv`). |
| **Asset Sensitivity** (`is_sensitive_file`) | **No (Direct) / Proxy** | No explicit `is_sensitive` flag exists in `file.csv`. Can derive past-only file-extension indicators (`.doc`, `.pdf`, `.zip`, `.exe`) or non-leaking keyword/domain indicators (e.g., job/upload/executable patterns) without using `answers`. |
| **Department One-Hots** (`dept_*`) | **Adaptation Needed** | `LDAP` has 22 `department`s and 6 `functional_unit`s (plus `role`, e.g., `ITAdmin`, and `NaN`s for executives). Recommend encoding the 6 `functional_unit`s (coalescing missing to `"Executive"`), `is_it_admin`, and dynamic/standardized role groups instead of the synthetic 7 departments. |
| **Past-Only NetworkX Graph Features** (`graph_user_degree`, `graph_file_degree`, `graph_destination_degree`, `graph_user_access_diversity`) | **Yes (Adapted)** | Build strictly past-only graphs over `(user -> pc)`, `(user -> external_email_domain / recipient)`, `(user -> http_domain)`, capturing **new/unseen PC logins** (Scenario 3), **new external email contacts** (Scenario 2), and **new domains / file-extension breadth** (Scenarios 1–3). |
| **Vectorization / Performance** | **Upgrade Required** | Existing `build_features.py` and `build_graph.py` use row-by-row `iterrows()`. With `32.77M` raw events (`28.43M` in `http.csv`), ingestion must aggregate in streaming/PyArrow/vectorized chunks before feature computation. |

---

## 8. Recommended Train / Validation / Test Splitting Strategy

1. **Inspect `answers/insiders.csv` Temporal Distribution First:**
   - Before locking split cutoffs, verify when each of the three scenarios' insiders are active across `2010-01` → `2011-05`. (In Phase 3, blind chronological splitting left `bulk_sensitive_access` with 0 test occurrences.)
2. **Primary Evaluation — Chronological Split (Temporal Generalization):**
   - Partition user-days strictly by calendar date (e.g., first ~65–70% of months Train, next ~15% Validation, final ~15–20% Test), verifying `max(date_train) < min(date_val)` and `max(date_val) < min(date_test)` and ensuring all 3 scenarios appear in Validation and Test if the campaign timeline permits.
3. **Secondary Stress Test — User-Grouped / Entity-Disjoint Cross-Validation:**
   - Because `r4.2` spans only `1,000` users with a limited set of malicious insiders, a pure chronological split can have **the same insider user** appearing in both Train and Test (if a campaign spans a split boundary) or **zero insiders of a scenario** in Test (if a campaign finishes early).
   - Running a **user-disjoint split** (`GroupKFold` / entity holdout where test users were never malicious in train, combined with excluding static `psychometric.csv` IDs) verifies the models detect *malicious behavior* rather than memorizing specific employees.

---

## 9. Next Step (Awaiting Your Approval)

To proceed cleanly once you approve:
1. **Download & extract the `answers` archive** (`answers.tar.bz2` containing `insiders.csv` and `r4.2-{1,2,3}/`) into `data/raw/r4.2/answers/` (or share its path if downloaded elsewhere).
2. We will inspect `insiders.csv` to log exact insider counts, exact scenario spans, and class imbalance, and then build a dedicated, modular CERT pipeline (keeping the existing synthetic pipeline untouched).
