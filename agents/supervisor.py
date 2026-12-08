"""Supervisor: the single list of LogPulse agents, run fail-safe with a trace.

- AGENTS is the one place where the order of the agents is defined (run_pipeline.py and the dashboard use it).
- Only REQUIRED agents (Parser, Metrics) may stop a run. If any other agent fails, the error is recorded in the
  trace and the pipeline continues, so one add-on can never crash the whole system or the dashboard.
- Every run writes data/processed/trace.json: per agent its role, status (ok / failed / skipped), seconds,
  a one-line note on what it produced, and the error message if it failed. The dashboard shows this trace.

Day 2 agents: correlation, prediction and advisor run in the pipeline; the advisor also answers questions on demand.
The state keys and files of every agent are documented in agents/schema.py.
"""
from __future__ import annotations

import importlib
import json
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from agents.io_utils import PROCESSED

# (module name, role shown in the trace, required)
AGENTS = [
    ("parser", "Parser Agent: detects the log format and turns raw lines into structured events", True),
    ("metrics", "Metrics Agent: per-minute windows, baselines and z-scores, one profile per entity", True),
    ("patterns", "Pattern Agent: frequent, rare, new and bursting event types", False),
    ("trends", "Trend Agent: steady rises in errors, warnings, latency and durations (early warning)", False),
    ("anomaly", "Anomaly Agent: time-window spikes and Isolation Forest on entity lifecycles", False),
    ("validate", "Validation Agent: scores detections against labels, after detection only", False),
    ("incidents", "Incident Agent: severity 0-100, status, confidence and recommended action per anomaly", False),
    ("correlation", "Correlation Agent: links findings across services into incidents with a timeline and origin", False),
    ("prediction", "Prediction Agent: failure risk per VM from its first events, forecasts per service, service risk", False),
    ("advisor", "Advisor Agent: prioritised, evidence-backed recommended actions (and answers questions on demand)", False),
    ("log_report", "Log Analysis Agent: health verdict, service status, key findings, early warnings", False),
    ("verify", "Evidence Verification Agent: checks every generated statement against the facts", False),
]

# files each run may write into data/processed (besides logs / windows / instance_features / summary)
OUTPUT_FILES = ["patterns.json", "trends.json", "anomalies.json", "validation.json", "findings.json",
                "correlation.json", "predictions.json", "advisor.json",
                "log_analysis_report.json", "log_analysis_report.md", "verification.json", "insights.md",
                "trace.json"]

TRACE = PROCESSED / "trace.json"


def _note(name: str, state: dict) -> str:
    """One line on what the agent produced (best effort; never raises)."""
    try:
        if name == "parser":
            p = state.get("parser_stats", {})
            return f"{p.get('lines_parsed', 0):,} lines, {p.get('templates', 0)} templates, {len(p.get('services', {}))} services"
        if name == "metrics":
            d = state.get("metrics_summary", {}).get("dataset", {})
            return f"{d.get('instances', 0):,} entities, {d.get('templates', 0)} templates summarised"
        if name == "patterns":
            p = state.get("patterns_summary", {})
            return f"{p.get('rare', 0)} rare, {p.get('new', 0)} new, {p.get('bursts', 0)} bursts, {p.get('new_problem', 0)} new warning/error types"
        if name == "trends":
            return f"{state.get('trends_summary', {}).get('rising', 0)} rising trends"
        if name == "anomaly":
            a = state.get("anomaly_summary", {})
            return f"{a.get('window_episodes', 0)} time-window spikes, {a.get('entity_anomalies', 0)} unusual entities"
        if name == "validate":
            v = state.get("validation", {})
            e = v.get("entity_level")
            if e:
                return f"{e['true_positives']}/{e['labelled_failures']} failures caught, {e['false_positives']} false alarms, F1 {e['f1']}"
            w = v.get("window_level")
            return f"episode precision {w['episode_precision']}" if w else (v.get("note") or "no labels")
        if name == "incidents":
            s = state.get("findings_summary", {})
            return f"{s.get('findings', 0)} findings: {s.get('confirmed', 0)} confirmed, {s.get('benign', 0)} benign noise"
        if name == "correlation":
            s = state.get("correlation_summary", {})
            return (f"{s.get('incidents', 0)} incidents ({s.get('cross_service', 0)} across services), "
                    f"{s.get('recurring_problems', 0)} recurring problems")
        if name == "prediction":
            s = state.get("prediction_summary", {})
            v = f", {s['failures_predicted_high']}/{s['labelled_failures']} failures predicted High" if s.get("labelled_failures") else ""
            return f"{s.get('high', 0)} high-risk, {s.get('medium', 0)} medium-risk entities{v}"
        if name == "advisor":
            s = state.get("advisor_summary", {})
            return f"{s.get('recommendations', 0)} recommendations: {s.get('p1', 0)} act now, {s.get('p2', 0)} today, {s.get('p3', 0)} watch"
        if name == "log_report":
            return state.get("log_report_headline", "")
        if name == "verify":
            s = state.get("verification_summary", {})
            return f"{s.get('passed', 0)}/{s.get('checked', 0)} statements passed"
    except Exception:
        pass
    return ""


def run_agent(name: str, state: dict, trace: list | None = None, write: bool = True) -> dict:
    """Run one agent. Required agents re-raise on failure; others are recorded and skipped."""
    role, required = next(((r, req) for n, r, req in AGENTS if n == name), (name, False))
    t0 = time.time()
    entry = {"agent": name, "role": role, "required": required,
             "started": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    try:
        print(f"→ {name} agent")
        mod = importlib.import_module(f"agents.{name}")
        new_state = mod.run(dict(state))
        entry.update(status="ok", note=_note(name, new_state))
        state = new_state
    except FileNotFoundError as e:  # an input from an earlier agent is missing
        entry.update(status="skipped", error=str(e)[:300])
        print(f"  skipped: {e}")
        if required:
            raise
    except Exception as e:
        entry.update(status="failed", error=f"{type(e).__name__}: {e}"[:300],
                     detail=traceback.format_exc(limit=3)[-1500:])
        print(f"  FAILED: {type(e).__name__}: {e}  (pipeline continues)")
        if required:
            raise
    entry["seconds"] = round(time.time() - t0, 2)
    if trace is not None:
        trace.append(entry)
        if write:
            write_trace(trace)
    return state


def write_trace(trace: list) -> None:
    try:
        PROCESSED.mkdir(parents=True, exist_ok=True)
        TRACE.write_text(json.dumps(trace, indent=2, default=str), encoding="utf-8")
    except Exception:
        pass


def run_all(state: dict | None = None, names: list[str] | None = None) -> dict:
    """Run the agents in order (with parallel execution for independent stages when running full pipeline)."""
    state, trace = dict(state or {}), []
    if names is not None:
        for name in names:
            state = run_agent(name, state, trace)
        state["trace"] = trace
        return state

    # Default 12-agent DAG: run independent agents concurrently while keeping trace order canonical.
    order = [n for n, _, _ in AGENTS]
    default_dag = [
        ["parser"],
        ["metrics"],
        ["patterns", "trends", "anomaly"],
        ["validate", "incidents"],
        ["correlation"],
        ["prediction"],
        ["advisor"],
        ["log_report"],
        ["verify"],
    ]
    if [n for stage in default_dag for n in stage] != order:
        for name in order:
            state = run_agent(name, state, trace)
        state["trace"] = trace
        return state

    # Only fan out parallel threads on large datasets (>=20k lines); on smaller logs thread/GIL overhead exceeds gain.
    use_parallel = (state.get("parser_stats") or {}).get("lines_parsed", 0) >= 20_000
    for stage in default_dag:
        if len(stage) == 1 or not use_parallel:
            for name in stage:
                state = run_agent(name, state, trace)
                if name == "parser":
                    use_parallel = (state.get("parser_stats") or {}).get("lines_parsed", 0) >= 20_000
        else:
            base = dict(state)
            trace_lists = {n: [] for n in stage}
            with ThreadPoolExecutor(max_workers=len(stage)) as pool:
                futs = [(n, pool.submit(run_agent, n, dict(base), trace_lists[n], False)) for n in stage]
                results = [(n, f.result()) for n, f in futs]
            for n, new_s in results:
                for k, v in new_s.items():
                    if k not in base or v is not base[k]:
                        state[k] = v
                trace.extend(trace_lists[n])
            write_trace(trace)
    state["trace"] = trace
    return state
