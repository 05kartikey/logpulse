"""Shared state and file contract of every LogPulse agent (the single reference for the team).

Every agent is a module in agents/ with  run(state: dict) -> dict. It reads the files of earlier agents from
data/processed/, writes its own file there, and adds the state keys listed below. The order is AGENTS in
agents/supervisor.py. Mock versions of the inputs are in tests/fixtures/ so an agent can be built and tested
without running the agents before it.

    python -m agents.schema      # prints this contract and checks which files exist right now
"""
from __future__ import annotations

from agents.io_utils import PROCESSED

# agent -> what it reads, what it writes, which state keys it adds
CONTRACT = {
    "parser": {"reads": ["raw log file or folder (state['input'])"], "writes": ["logs.parquet"],
               "state": ["logs_path", "parser_stats"]},
    "metrics": {"reads": ["logs.parquet"], "writes": ["windows.parquet", "instance_features.parquet", "summary.json"],
                "state": ["windows_path", "instances_path", "summary_path", "metrics_summary"]},
    "patterns": {"reads": ["logs.parquet"], "writes": ["patterns.json"], "state": ["patterns_path", "patterns_summary"]},
    "trends": {"reads": ["windows.parquet"], "writes": ["trends.json"], "state": ["trends_path", "trends_summary"]},
    "anomaly": {"reads": ["logs.parquet", "windows.parquet", "instance_features.parquet"], "writes": ["anomalies.json"],
                "state": ["anomalies_path", "anomaly_summary"]},
    "validate": {"reads": ["logs.parquet (labels)", "instance_features.parquet", "anomalies.json"],
                 "writes": ["validation.json"], "state": ["validation_path", "validation"]},
    "incidents": {"reads": ["anomalies.json", "logs.parquet", "trends.json", "patterns.json"], "writes": ["findings.json"],
                  "state": ["findings_path", "findings_summary"]},
    "correlation": {"reads": ["findings.json", "logs.parquet"], "writes": ["correlation.json"],
                    "state": ["correlation_path", "correlation_summary"]},
    "prediction": {"reads": ["logs.parquet", "windows.parquet", "findings.json", "trends.json", "patterns.json",
                             "correlation.json"], "writes": ["predictions.json"],
                   "state": ["predictions_path", "prediction_summary"]},
    "advisor": {"reads": ["findings.json", "correlation.json", "predictions.json", "log_analysis_report.json",
                          "validation.json"], "writes": ["advisor.json"], "state": ["advisor_path", "advisor_summary"]},
    "log_report": {"reads": ["logs.parquet", "windows.parquet", "summary.json", "anomalies.json", "findings.json",
                             "patterns.json", "trends.json"], "writes": ["log_analysis_report.json", "log_analysis_report.md"],
                   "state": ["log_report_path", "log_report_headline"]},
    "verify": {"reads": ["findings.json", "advisor.json", "LLM text"], "writes": ["verification.json"],
               "state": ["verification_path", "verification_summary"]},
    "insights (on demand)": {"reads": ["summary.json", "anomalies.json", "validation.json", "findings.json",
                                       "patterns.json", "trends.json"], "writes": ["insights.md"],
                             "state": ["insights_text", "insights_engine", "insights_verification"]},
}

# key fields of the JSON files the Day 2 agents exchange
FIELDS = {
    "findings.json": ["summary", "findings[]: finding_id, episode_id, type, title, category, service, entity_id, "
                      "window_start, window_end, severity, severity_score, score_breakdown, detectors, status, confidence, "
                      "is_benign_noise, explanation, recommended_action, checks, evidence, facts"],
    "correlation.json": ["summary", "recurring[]: signature, label, occurrences, incidents, first_seen, last_seen, services, "
                         "origin_services, error_codes, worst_severity, recommended_action",
                         "incidents[]: incident_id, title, start, end, findings, services, vms, service_chain, "
                         "origin_service, root_cause_candidate, error_codes, signature, sequence, service_order, timeline"],
    "predictions.json": ["entities[]: entity_id, risk, risk_pct, reason, predicted_at, lead_time_s, in_training",
                         "service_risk[]: service, risk, points, why", "forecasts[]: source, service, metric, label, "
                         "current, threshold, slope_per_hour, r2, eta_hours, status", "pre_alert_windows", "validation"],
    "advisor.json": ["recommendations[]: id, priority, urgency, title, action, checks, why, evidence, based_on, "
                     "confidence, facts", "sample_answers[]: question, answer"],
}


def status() -> dict:
    out = {}
    for agent, c in CONTRACT.items():
        files = [f for f in c["writes"] if "." in f and " " not in f]
        out[agent] = {f: (PROCESSED / f).exists() or (PROCESSED / f.replace(".parquet", ".csv")).exists() for f in files}
    return out


if __name__ == "__main__":
    for agent, files in status().items():
        c = CONTRACT[agent]
        mark = "✓" if files and all(files.values()) else ("–" if not files else "✗")
        print(f"{mark} {agent:<22} reads {', '.join(c['reads'])}\n  {'':<22} writes {', '.join(c['writes'])}"
              f"  · state: {', '.join(c['state'])}")
