# LogPulse – Predictive Incident Intelligence

**LogPulse** is a fail-safe, multi-agent log intelligence system that turns **any unstructured text or JSON-lines log** into structured event templates, statistical & ML anomalies, cross-service root-cause chains, early failure predictions, and evidence-verified remediation advice — all surfaced in an interactive 12-tab Streamlit dashboard.

---

## How LogPulse Works (Big Picture)

Every agent is an independent module in `agents/` exposing `run(state: dict) -> dict`. Agents do **not** call each other directly — instead they communicate through one shared `state` dictionary and standardized Parquet/JSON files inside `data/processed/` (defined in [`agents/schema.py`](agents/schema.py) and [`agents/io_utils.py`](agents/io_utils.py)):

1. **Ingest & Structure (`parser` → `metrics`)**: Auto-detects timestamp format, log level (or infers from keywords), service, entity ID (VM UUID, HDFS block, YARN job, etc.), request ID, HTTP/duration/resource numbers, and mines event templates using **Drain3**. Aggregates per-minute windows with past-only 60-minute rolling baselines and per-entity lifecycle profiles.
2. **Detect Signals (`patterns`, `trends`, `anomaly`)**: Without ever touching ground-truth labels, finds rare/new/bursting templates, linear upward metric trends ($R^2 \ge 0.7$), time-window z-score spikes ($>3\sigma$), and unusual entity lifecycles via **Isolation Forest**.
3. **Evaluate & Triage (`validate`, `incidents`)**: Evaluates accuracy post-hoc only if labels exist, scores severity (`0–100` with breakdown), filters volume-only benign noise, and maps findings to playbook actions.
4. **Correlate, Predict & Advise (`correlation` → `prediction` → `advisor`)**:
   - **Correlation**: Links findings within 10 minutes and across services via `request_id` / `instance_id`, builds an event timeline, finds the root-cause candidate, computes pairwise correlation scores, and flags recurring problems.
   - **Prediction**: Scores entity failure risk from only the **first 12 events** (before failure), forecasts 6-hour metric threshold crossings, tracks host resource saturation, and scores per-service risk (`0–100`).
   - **Advisor**: Produces `P1`/`P2`/`P3` actions separating **observed**, **correlated**, **possible**, and **predicted** facts, marks system-changing actions as **requiring human approval** ([`agents/actions.py`](agents/actions.py)), and answers natural-language questions via grounded rules or a verified tool-calling LLM.
5. **Report & Guardrail (`log_report` → `verify`)**: Generates the system health verdict and audits every generated explanation sentence-by-sentence against raw detector facts so invented numbers, timestamps, quotes, or claims are stripped out.

> **Fail-safe rule:** Only `parser` and `metrics` are required. If any downstream agent fails or lacks optional inputs, [`agents/supervisor.py`](agents/supervisor.py) records the status in `data/processed/trace.json` and the rest of the pipeline continues uninterrupted.

---

## Architecture & Pipeline Flow Diagram

```mermaid
flowchart TD
    Raw["Raw Logs (.log, .txt, .jsonl)\nOpenStack · Loghub 16 datasets · Uploads"] --> Parser

    subgraph Stage1["1. Ingestion & Baselines (Required)"]
        Parser["Parser Agent\n(Drain3 templates, IDs, timestamps)"] -->|"logs.parquet"| Metrics["Metrics Agent\n(1-min windows, 60m baselines, entity profiles)"]
    end

    Metrics -->|"logs / windows / instances"| Patterns["Pattern Agent\n(rare, new, bursts)"]
    Metrics -->|"windows.parquet"| Trends["Trend Agent\n(linear rises R2 >= 0.7)"]
    Metrics -->|"logs / windows / instances"| Anomaly["Anomaly Agent\n(z-score spikes + Isolation Forest)"]

    subgraph Stage2["2. Signal Detection & Triage"]
        Patterns -->|"patterns.json"| Incidents
        Trends -->|"trends.json"| Incidents
        Anomaly -->|"anomalies.json"| Validate["Validation Agent\n(post-hoc F1 & lead time)"]
        Anomaly -->|"anomalies.json"| Incidents["Incident Agent\n(severity 0-100, benign noise, playbook)"]
    end

    subgraph Stage3["3. Day 2 Intelligence (Correlate -> Predict -> Advise)"]
        Incidents -->|"findings.json"| Correlation["Correlation Agent\n(cross-service chains, origin, recurring)"]
        Correlation -->|"correlation.json"| Prediction["Prediction Agent\n(early VM risk, 6h forecasts, resource saturation)"]
        Trends --> Prediction
        Patterns --> Prediction
        Prediction -->|"predictions.json"| Advisor["Advisor Agent + Safety Rules\n(P1-P3 actions, human approval, Q&A)"]
        Correlation --> Advisor
        Incidents --> Advisor
        Validate --> Advisor
    end

    subgraph Stage4["4. Reporting, Guardrail & UI"]
        Incidents --> LogReport["Log Report Agent\n(Healthy / Watch / Degraded / Critical)"]
        LogReport -->|"log_analysis_report.json/.md"| Advisor
        Advisor -->|"advisor.json"| Verify["Evidence Verification Agent\n(blocks ungrounded claims & numbers)"]
        Incidents --> Verify
        Verify -->|"verification.json"| UI["Streamlit 12-Tab Dashboard (app.py)\nDataset · Agents · Overview · Events · Report · Anomalies\nIncidents · Correlation · Prediction · Advisor · Custom · Insights"]
    end

    Custom["Custom Analysis Agent\n(user-defined metrics)"] -.->|"on demand"| UI
    Insights["Insights Agent\n(Groq -> Gemini -> offline)"] -.->|"verified by Verify"| UI
```

---

## Quick Start

### 1. Setup (once per machine)
```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Get Sample Data
- **Option A – All 16 Loghub 2k datasets** (`OpenStack`, `BGL`, `HDFS`, `Spark`, `Hadoop`, `Zookeeper`, `Android`, `Apache`, `Linux`, etc.):
  ```bash
  git clone --depth 1 https://github.com/logpai/loghub.git data/raw/loghub-repo
  ```
- **Option B – Full OpenStack benchmark (~58 MB, labelled VM failures)**:
  ```bash
  mkdir -p data/raw/openstack && cd data/raw/openstack
  curl -L -o OpenStack.tar.gz "https://zenodo.org/records/3227177/files/OpenStack.tar.gz?download=1"
  tar -xzf OpenStack.tar.gz && cd ../../..
  ```
  Expected files in `data/raw/openstack/`: `openstack_normal1.log`, `openstack_normal2.log`, `openstack_abnormal.log`, `anomaly_labels.txt`.

### 3. Run Pipeline, Tests & Dashboard
```bash
# Run all 22 unit/integration tests on mock fixtures (no log run required)
python tests/run_tests.py

# Run the full 12-agent pipeline + 20 readiness checks on OpenStack 2k
python check_day1.py data/raw/loghub-repo/OpenStack/OpenStack_2k.log

# Run the LangGraph pipeline on any file or folder
python run_pipeline.py data/raw/loghub-repo/OpenStack/OpenStack_2k.log

# Ask the Advisor from the CLI
python -m agents.advisor "What should I fix first?"

# Inspect the shared data contract status
python -m agents.schema

# Launch the 12-tab Streamlit dashboard
streamlit run app.py
```

*(Optional API keys: copy `.env.example` to `.env` and add `GROQ_API_KEY` or `GEMINI_API_KEY` for LLM-phrased summaries in **Advisor** and **Insights**. Everything works 100% locally offline without any API keys.)*

---

## Agents & Data Contract

The exact execution order is defined once in `AGENTS` inside [`agents/supervisor.py`](agents/supervisor.py) and documented in [`agents/schema.py`](agents/schema.py):

| Order | Agent | Module | Reads | Writes (`data/processed/`) |
| :---: | :--- | :--- | :--- | :--- |
| 1 | **Parser** *(req)* | `agents/parser.py` | Raw logs + optional labels | `logs.parquet` |
| 2 | **Metrics** *(req)* | `agents/metrics.py` | `logs.parquet` | `windows.parquet`, `instance_features.parquet`, `summary.json` |
| 3 | **Patterns** | `agents/patterns.py` | `logs.parquet` | `patterns.json` |
| 4 | **Trends** | `agents/trends.py` | `windows.parquet` | `trends.json` |
| 5 | **Anomaly** | `agents/anomaly.py` | `logs`, `windows`, `instance_features` | `anomalies.json` |
| 6 | **Validate** | `agents/validate.py` | `anomalies.json`, labels | `validation.json` |
| 7 | **Incidents** | `agents/incidents.py` | `anomalies`, `logs`, `trends`, `patterns` | `findings.json` |
| 8 | **Correlation** | `agents/correlation.py` | `findings.json`, `logs.parquet` | `correlation.json` |
| 9 | **Prediction** | `agents/prediction.py` | `logs`, `windows`, `findings`, `trends`, `patterns`, `correlation` | `predictions.json` |
| 10 | **Advisor** | `agents/advisor.py` + `actions.py` | `findings`, `correlation`, `predictions`, `log_analysis_report`, `validation` | `advisor.json` |
| 11 | **Log Report** | `agents/log_report.py` | `logs`, `windows`, `summary`, `anomalies`, `findings`, `patterns`, `trends` | `log_analysis_report.json`, `.md` |
| 12 | **Verify** | `agents/verify.py` | `findings.json`, `advisor.json`, LLM text | `verification.json` |
| – | **Custom** *(UI/CLI)* | `agents/custom.py` | `logs.parquet`, `data/custom_metrics.json` | `custom_anomalies.json` |
| – | **Insights** *(UI/CLI)* | `agents/insights.py` | `summary`, `anomalies`, `validation`, `findings`, `patterns`, `trends` | `insights.md` |

---

## Dashboard Tabs (`app.py`)

- **Dataset**: Detected timestamp format, template engine (`drain3`), raw vs. parsed preview, and discovered fields.
- **Agents**: Live execution trace (`ok` / `skipped` / `failed`), timings, 1-line notes, and **Data contract status**.
- **Overview & Events**: Volume/error timelines, p95 latency, compute resource charts, top/rare/bursting templates, and linear trends.
- **Log Analysis Agent**: Overall health verdict (`Healthy` / `Watch` / `Degraded` / `Critical`), per-service health table, and early warnings.
- **Anomalies & Incidents**: Time-window and entity anomalies, post-hoc validation metrics, severity breakdowns (`0–100`), and benign-noise filtering.
- **Correlation**: Cross-service incident chains, root-cause candidates, observed service dependencies, pairwise correlation scores, origin-service chart, recurring problems, and event timelines.
- **Prediction**: Service risk chart (`0–100`), host resource saturation, 6-hour metric forecasts with crossing ETA, 2–3σ pre-alert windows, and early entity risk predictions.
- **Advisor**: Prioritized `P1`/`P2`/`P3` actions with human-approval safety badges, 4-part explanations (`Observed` / `Correlated` / `Possible` / `Predicted`), evidence verification status, quick-ask buttons, and interactive 3-mode Q&A.
- **Custom Analysis & Insights**: Build custom z-score metrics over any filter/regex and generate verified plain-English reports.

---

## Repository Layout

```text
├── app.py                  # 12-tab Streamlit dashboard with sidebar caching & filtering
├── run_pipeline.py         # LangGraph / sequential pipeline entry point
├── check_day1.py           # End-to-end readiness check (pipeline + self-tests + mock tests)
├── llm.py / ml.py / rag.py # Shared LLM, tabular ML, and PDF RAG helpers
├── agents/
│   ├── io_utils.py         # Data paths + CoW in-memory DataFrame cache
│   ├── schema.py           # Full agent I/O and state-key contract
│   ├── supervisor.py       # Single AGENTS registry, fail-safe runner, trace.json, DAG parallelism
│   ├── runner.py           # Dataset discovery, upload handling, per-dataset caching
│   ├── actions.py          # Risky-action detection, cautions & human-approval metadata
│   └── ...                 # 14 modular agents (parser through verify + custom & insights)
└── tests/
    ├── run_tests.py        # Zero-dependency test runner (22 passing tests)
    ├── test_day2.py        # Unit & integration tests for Correlation, Prediction, Advisor & P4
    └── fixtures/           # Mock JSON fixtures for parallel testing
```

---

## Key Schemas & Rules

- **`logs.parquet`**: `timestamp`, `source`, `service`, `component`, `level`, `level_inferred`, `entity_id`, `request_id`, `http_status`, `response_time`, `op`, `op_seconds`, `used_ram_mb`, `used_disk_gb`, `used_vcpus`, `template_id`, `template`, `message`, `label`, `instance_id`
- **`windows.parquet`**: per `source × service × 1min` counts/rates/latencies/resources plus `<metric>_baseline` and `<metric>_z` (rolling 60-minute past-only baseline)
- **`instance_features.parquet`**: per-entity lifecycle counts, duration, `max_op_seconds`, and `cnt_<template_id>` for the top 50 templates
- **Label isolation rule**: Labels are **never** used by any detector or predictor — only by `validate.py` and `prediction.py` post-hoc evaluation.
- **Performance**: Cross-agent Copy-on-Write DataFrame caching, vectorized rolling baselines & sliding-window linear trends, pre-indexed entity/service lookups, and `>= 20k`-line DAG parallelism cut 16-dataset end-to-end runtime by **~32%** and Streamlit page loads by up to **2×** with identical outputs.
