# LogPulse – Predictive Incident Intelligence (Bosch hackathon)

Multi-agent log intelligence for **any unstructured text logs**. Demo dataset: **OpenStack** from Loghub.

The Parser Agent detects the format by itself (tested on OpenStack, HDFS, BGL, Hadoop, Spark, Zookeeper,
Linux syslog, OpenSSH, Apache, Android and HealthApp line formats):
- timestamp format (ISO, syslog, HDFS, BGL, Apache, Android, Spark, HealthApp, Proxifier, epoch)
- log level, or an inferred level from words like error / failed / timeout when a format has none
- component / service, and an entity id that groups related lines (VM instance, HDFS block, Hadoop app, UUID)
- optional numbers when present: HTTP status, response time, "took N seconds", OpenStack resource usage
- optional labels: per-line labels (BGL/Thunderbird) or a labels file (`anomaly_labels.txt`, `*label*.csv`)

Try another dataset from the Loghub repo: `python -m agents.parser data/raw/loghub-repo/HDFS/HDFS_2k.log`

## Setup (once per laptop)

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux:        source .venv/bin/activate
pip install -r requirements.txt
```

## Get the data

**Option A – Full OpenStack benchmark (about 58 MB):**
```bash
mkdir -p data/raw/openstack && cd data/raw/openstack
curl -L -o OpenStack.tar.gz "https://zenodo.org/records/3227177/files/OpenStack.tar.gz?download=1"
tar -xzf OpenStack.tar.gz && ls -lh
cd ../../..
```
Expected: `openstack_normal1.log`, `openstack_normal2.log`, `openstack_abnormal.log`, `anomaly_labels.txt`.
If the files land in a subfolder, move the `.log` files and `anomaly_labels.txt` into `data/raw/openstack/`.

**Option B – All 16 Loghub 2k datasets (OpenStack, BGL, HDFS, Spark, Hadoop, Zookeeper, etc.):**
```bash
git clone --depth 1 https://github.com/logpai/loghub.git data/raw/loghub-repo
```
Quick test on a 2k sample: `python -m agents.parser data/raw/loghub-repo/OpenStack/OpenStack_2k.log`

## Run

```bash
python run_pipeline.py                 # all 12 agents (LangGraph supervisor, fail-safe)
python check_day1.py                   # runs the pipeline + readiness checks (incl. mock tests)
python check_day1.py data/raw/loghub-repo/OpenStack/OpenStack_2k.log   # 20 checks on 2k sample
python tests/run_tests.py              # 22 unit/integration tests on mock fixtures (no pipeline run)
python -m agents.advisor "What should I fix first?"   # ask the Advisor from the terminal
python -m agents.schema                # the state / file contract of every agent
python run_pipeline.py <file|folder>   # same agents on any other log
streamlit run app.py                   # 12-tab dashboard: pick any dataset in the sidebar
```
Each agent also runs alone, e.g. `python -m agents.parser`, `python -m agents.log_report`, `python -m agents.custom`.

## Agents and files (data contract)

| Agent | Owner | Reads | Writes |
| --- | --- | --- | --- |
| Supervisor (`run_pipeline.py`) | P1 | shared state | runs all agents |
| Parser (`agents/parser.py`) | P2 | `data/raw/openstack/*.log`, `anomaly_labels.txt` | `data/processed/logs.parquet` |
| Metrics (`agents/metrics.py`) | P3 | `logs.parquet` | `windows.parquet`, `instance_features.parquet`, `summary.json` |
| Anomaly (`agents/anomaly.py`) | P4 | `windows.parquet`, `instance_features.parquet`, `logs.parquet` | `anomalies.json` |
| Validate (`agents/validate.py`) | P4 | `anomalies.json`, labels | `validation.json` |
| Pattern (`agents/patterns.py`) | P3 | `logs.parquet` | `patterns.json` (frequent, rare, new, bursting, new problem types) |
| Trend (`agents/trends.py`) | P3 | `windows.parquet` | `trends.json` (steady rises, R² ≥ 0.7 – early warning) |
| Incident (`agents/incidents.py`) | P4 | `anomalies.json`, `logs`, `trends.json`, `patterns.json` | `findings.json` (severity 0-100 + breakdown, status, confidence, benign noise, recommended action) |
| Evidence Verification (`agents/verify.py`) | P5 | `findings.json`, `advisor.json`, LLM text | `verification.json` (every number / timestamp / quote / claim must come from the facts) |
| Correlation (`agents/correlation.py`) | P1 | `findings.json`, `logs` | `correlation.json` (cross-service incidents, pairwise scores, timelines, origin, root-cause candidate, recurring problems) |
| Prediction (`agents/prediction.py`) | P2 | `logs`, `windows`, `findings`, `trends`, `patterns`, `correlation` | `predictions.json` (early-event VM risk, linear service forecasts, host resource saturation, pre-alert windows, service risk) |
| Advisor (`agents/advisor.py`, `agents/actions.py`) | P3 | `findings`, `correlation`, `predictions`, log report, validation | `advisor.json` (P1/P2/P3 actions with human-approval safety flags, 4-part explanations, tool-calling & grounded Q&A) |
| Log report (`agents/log_report.py`) | P5 | `logs`, `windows`, `summary.json`, `anomalies.json` | `log_analysis_report.json`, `.md` (health, service status, early warnings) |
| Custom analysis (`agents/custom.py`) | P3 | `logs.parquet`, metric definitions in `data/custom_metrics.json` | `custom_anomalies.json` (also the Custom Analysis tab) |
| Insights (`agents/insights.py`) | P5 | `anomalies.json`, `summary.json`, `validation.json` | `insights.md` (Groq → Gemini → offline) |

Every agent exposes `run(state: dict) -> dict`. The order of the agents is defined once, in `AGENTS` in
`agents/supervisor.py` (used by `run_pipeline.py` and the dashboard). Only the Parser and Metrics agents may stop a
run; if any other agent fails, it is recorded in `data/processed/trace.json` (shown in the Agents tab) and the
pipeline continues. The state keys and files of every agent are in `agents/schema.py`; mock inputs for building
and testing an agent on its own are in `tests/fixtures/` (tests: `tests/test_day2.py`).

The Pattern, Trend, Incident and Evidence Verification agents are adapted from the team's second prototype
(RaviRajChoubey/LogPulse2) and rebuilt for this pipeline and for OpenStack.

### logs.parquet columns
timestamp, source (normal/abnormal), service (nova-api / nova-compute / nova-scheduler), component, level, pid,
request_id, instance_id, http_method, http_status, response_time, host_name, used_ram_mb, phys_ram_mb,
used_disk_gb, phys_disk_gb, used_vcpus, total_vcpus, op, op_seconds, template_id, template, message, label

### windows.parquet columns (per source × service × minute)
log_count, error_count, warn_count, unique_templates, active_instances, http_requests, http_5xx, http_4xx,
resp_mean, resp_p95, used_ram_mb, used_disk_gb, used_vcpus, op_seconds_mean, error_rate, warn_rate,
plus `<metric>_baseline` and `<metric>_z` (rolling 60-minute baseline over past windows only)

### instance_features.parquet (per instance)
source, label, first_ts, last_ts, n_events, n_errors, n_warnings, n_templates, n_services, max_op_seconds,
duration_s, and `cnt_<template_id>` counts for the top 50 templates

## Milestone 1 talking points (fill numbers from `summary.json`)
- Dataset: X lines, 3 OpenStack services, Y hours, Z labelled abnormal instances
- Structure: parsed into N templates; linked by request ID and instance ID; extracted HTTP status, response time and compute resource usage
- Key events: top events / top error and warning events (Events tab)
- Baselines: normal response time p50/p95, normal error rate, normal instance lifecycle length
- First signals: how abnormal instances differ from normal ones (Events tab table)

## Rules
- `incidents/labels` are used only to score results, never as detector input.
- Never commit `.env` or `data/raw/`.

## Milestone 2 – anomaly detection

```bash
python run_pipeline.py          # parser -> metrics -> anomaly -> validate -> log_report
python -m agents.insights       # LLM summary (needs GROQ_API_KEY or GEMINI_API_KEY in .env)
streamlit run app.py            # Agents, Log Analysis Agent, Anomalies, Incidents, Custom Analysis, Insights tabs
```
- Time-window detector: per-service z-score vs a rolling 60-minute baseline (>3σ in 2 of 3 minutes, or >6σ once)
- Entity detector: Isolation Forest on entity lifecycles (event mix, errors, warnings, durations, rare events),
  trained only on normal data when it exists, plus a robust rule for extremely slow operations
- Every anomaly: plain-English reason, first warning time, evidence log lines
- Validation uses labels only after detection (OpenStack: per-VM; BGL: per-line)

## Milestone 3 – correlation, prediction & advisor

```bash
python run_pipeline.py data/raw/loghub-repo/OpenStack/OpenStack_2k.log
python tests/run_tests.py
streamlit run app.py            # adds Correlation, Prediction, Advisor tabs + Data contract status
```
- **Correlation (`agents/correlation.py`)**: groups findings within 10 minutes, links events across services via `request_id` and `instance_id`, computes pairwise correlation scores, extracts error codes, and detects recurring problems.
- **Prediction (`agents/prediction.py`)**: scores entity failure risk from the first 12 events (Isolation Forest), fits 6-hour linear forecasts per service/metric, tracks host resource saturation and 2–3σ pre-alert windows, and computes 0–100 service risk scores.
- **Advisor (`agents/advisor.py` + `agents/actions.py`)**: generates P1/P2/P3 recommendations separating observed, correlated, possible, and predicted facts, flags risky system changes for human approval, and answers natural-language questions (grounded rules or verified tool-calling LLM).
- **Dashboard & Fixtures (`app.py`, `agents/runner.py`, `tests/fixtures/`)**: sidebar service/source filtering across Day 2 tabs, `Refresh results`, `Data contract status`, service-risk and origin-event charts, quick-ask Advisor buttons, and Day 2 mock fixtures (`episodes.json`, `advisor_facts.json`, `prediction_inputs.json`, `day2_outputs.json`).
