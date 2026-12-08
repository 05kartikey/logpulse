"""Log Analysis Agent report (Milestone 2 output, shown in the dashboard).

Turns the outputs of the Parser, Metrics and Anomaly agents into one readable report:
  - overall health status (Healthy / Watch / Degraded / Critical) with a one-line headline
  - per-service health: volume, warning+error share, anomalies, peak severity, trend
  - key findings in plain English
  - early warning signals with evidence (rare events, rising trends, first warnings)
Severity of an anomaly: taken from the Incident Agent (findings.json, 0-100 with breakdown) when it exists,
otherwise from the anomaly score: High (>= 0.8), Medium (>= 0.5), Low (< 0.5).

Reads   data/processed/logs.parquet, windows.parquet, summary.json, anomalies.json
Writes  data/processed/log_analysis_report.json and log_analysis_report.md
Run alone:  python -m agents.log_report
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from agents.io_utils import PATHS, load_df

PROCESSED = Path(PATHS["logs"]).parent
OUT_JSON = PROCESSED / "log_analysis_report.json"
OUT_MD = PROCESSED / "log_analysis_report.md"
SEV_ORDER = {"High": 3, "Medium": 2, "Low": 1, "-": 0}


def severity(score) -> str:
    try:
        s = float(score)
    except (TypeError, ValueError):
        return "-"
    return "High" if s >= 0.8 else "Medium" if s >= 0.5 else "Low"


def _trend(w: pd.DataFrame) -> tuple[str, float, float]:
    """Compare the warning+error rate in the first and last third of a service's windows."""
    w = w.sort_values("window_start")
    n = len(w)
    if n < 6:
        return "not enough data", np.nan, np.nan
    k = max(2, n // 3)
    first, last = w.head(k), w.tail(k)
    def rate(d):
        tot = d["log_count"].sum()
        return float((d["error_count"].sum() + d["warn_count"].sum()) / tot) if tot else 0.0
    a, b = rate(first), rate(last)
    if b > max(a * 1.5, a + 0.01):
        return "rising", a, b
    if a > max(b * 1.5, b + 0.01):
        return "falling", a, b
    return "stable", a, b


def _status(peak: str, trend: str, share: float) -> str:
    if peak == "High":
        return "Critical"
    if peak == "Medium" or trend == "rising":
        return "Degraded" if peak == "Medium" else "Watch"
    if peak == "Low" or share > 0.2:
        return "Watch"
    return "Healthy"


def build_report(logs: pd.DataFrame, windows: pd.DataFrame, summary: dict | None,
                 anomalies: dict | list | None, findings: dict | None = None,
                 patterns: dict | None = None, trends: dict | None = None) -> dict:
    summary = summary or {}
    if isinstance(anomalies, dict):
        eps = anomalies.get("episodes", []) or []
        asum = anomalies.get("summary", {}) or {}
    else:
        eps, asum = (anomalies or []), {}
    A = pd.DataFrame(eps)
    if len(A):
        A["severity"] = A["score"].map(severity)
        # use the Incident Agent's explainable severity (0-100 with breakdown) when it is available
        by_ep = {f.get("episode_id"): f.get("severity") for f in (findings or {}).get("findings", [])}
        if by_ep and "episode_id" in A:
            A["severity"] = A["episode_id"].map(by_ep).fillna(A["severity"])
    lv = logs["level"].astype(str).str.upper()
    errors_all = int(lv.isin(["ERROR", "CRITICAL", "FATAL"]).sum())
    warns_all = int(lv.isin(["WARNING", "WARN"]).sum())

    # ---- per-service health
    win_by_svc = {k: g for k, g in windows.groupby(windows["service"].astype(str), sort=False)} if len(windows) else {}
    rows = []
    for svc, g in logs.groupby(logs["service"].astype(str)):
        glv = g["level"].astype(str).str.upper()
        e = int(glv.isin(["ERROR", "CRITICAL", "FATAL"]).sum())
        wn = int(glv.isin(["WARNING", "WARN"]).sum())
        share = (e + wn) / len(g) if len(g) else 0.0
        if len(A):
            hit = A[A["service"].astype(str).str.split(", ").apply(lambda s: svc in s)]
        else:
            hit = A
        peak = max(hit["severity"], key=lambda s: SEV_ORDER.get(s, 0)) if len(hit) else "-"
        ws = win_by_svc.get(svc, windows.iloc[0:0]) if len(windows) else windows
        trend, r0, r1 = _trend(ws) if len(ws) else ("not enough data", np.nan, np.nan)
        rows.append({"service": svc, "lines": int(len(g)), "errors": e, "warnings": wn,
                     "warn_error_share": round(share, 4), "anomalies": int(len(hit)),
                     "high": int((hit["severity"] == "High").sum()) if len(hit) else 0,
                     "peak_severity": peak, "trend": trend,
                     "rate_start": None if np.isnan(r0) else round(r0, 4),
                     "rate_end": None if np.isnan(r1) else round(r1, 4),
                     "status": _status(peak, trend, share)})
    services = sorted(rows, key=lambda r: (-{"Critical": 3, "Degraded": 2, "Watch": 1, "Healthy": 0}[r["status"]],
                                          -r["anomalies"], -r["lines"]))

    # ---- overall health
    n_high = int((A["severity"] == "High").sum()) if len(A) else 0
    n_med = int((A["severity"] == "Medium").sum()) if len(A) else 0
    n_low = int((A["severity"] == "Low").sum()) if len(A) else 0
    rising = [r["service"] for r in services if r["trend"] == "rising"]
    if n_high >= 3:
        health = "Critical"
    elif n_high or n_med:
        health = "Degraded"
    elif n_low or rising:
        health = "Watch"
    else:
        health = "Healthy"
    affected = [r["service"] for r in services if r["anomalies"]]
    headline = (f"{health}: {len(A)} anomalies ({n_high} high, {n_med} medium, {n_low} low) "
                f"across {len(affected)} of {len(services)} services.") if len(A) else \
        f"{health}: no anomalies detected in {len(logs):,} log lines."

    # ---- key findings
    ds = summary.get("dataset", {})
    findings = [f"Analysed {len(logs):,} log lines from {logs['service'].nunique()} services"
                + (f", {ds.get('time_start', '')} to {ds.get('time_end', '')}." if ds.get("time_start") else ".")]
    findings.append(f"{errors_all:,} error and {warns_all:,} warning lines "
                    f"({(errors_all + warns_all) / max(len(logs), 1):.2%} of all lines).")
    tew = summary.get("top_error_warning_events") or []
    if tew:
        t = tew[0]
        findings.append(f"Most frequent problem event: '{t['template'][:90]}' ({t['level']}, {t['count']:,} times).")
    if len(A):
        top = A.iloc[0]
        who = top["entity_id"] if pd.notna(top.get("entity_id")) and top.get("entity_id") else top["service"]
        findings.append(f"Strongest anomaly: {who} at {top['start']} – {top['reason'][:160]}.")
        ent = int((A["type"] == "entity").sum())
        if ent:
            findings.append(f"{ent} entities (e.g. VMs / blocks) behaved unlike normal ones; "
                            f"{int((A['type'] == 'time_window').sum())} time-window spikes.")
    if asum.get("rare_templates"):
        findings.append(f"{asum['rare_templates']} rare or unseen event types appeared – often the first sign of trouble.")
    if rising:
        findings.append("Warning/error rate is rising in: " + ", ".join(rising) + ".")
    b = summary.get("baseline_normal") or {}
    if b.get("response_time_p95_s"):
        findings.append(f"Normal baseline: p95 response time {b['response_time_p95_s']} s, "
                        f"about {b.get('logs_per_min_mean', 0):.0f} logs per minute.")

    # ---- early warning signals
    signals = []
    for _, r in (A.iterrows() if len(A) else []):
        first = r.get("first_warning")
        has_first = isinstance(first, str) and first
        is_rare = "rare event" in str(r.get("reason", "")) or "unseen" in str(r.get("reason", ""))
        if has_first or is_rare or r["severity"] == "High":
            ev = r.get("evidence") or []
            signals.append({"severity": r["severity"], "when": str(first if has_first else r["start"]),
                            "where": str(r["entity_id"] if pd.notna(r.get("entity_id")) and r.get("entity_id") else r["service"]),
                            "signal": str(r.get("reason", ""))[:220],
                            "lead_time_s": None if pd.isna(r.get("lead_time_s", np.nan)) else r.get("lead_time_s"),
                            "evidence": ev[0] if len(ev) else ""})
    new_problems = (patterns or {}).get("new_problem_types")
    if new_problems is not None:  # Pattern Agent: new / rare warning-error event types (one per event)
        for p in new_problems[:5]:
            more = f" (+{p['related_types']} related lines)" if p.get("related_types") else ""
            signals.append({"severity": "Medium", "when": str(p.get("first_seen", ""))[:19], "where": p.get("services", ""),
                            "signal": f"New problem type: '{str(p['template'])[:120]}'{more}",
                            "lead_time_s": None, "evidence": str(p.get("example", ""))[:220]})
    else:
        for ev in (summary.get("rare_events") or [])[:5]:
            signals.append({"severity": "Medium", "when": str(ev.get("first_seen", "")), "where": "rare event",
                            "signal": f"First appearance of a rare event type: '{ev['template'][:120]}'",
                            "lead_time_s": None, "evidence": ""})
    for t in ((trends or {}).get("trends") or [])[:5]:  # Trend Agent: steady rises
        signals.append({"severity": "Medium", "when": str(t["start"])[:19], "where": t["service"],
                        "signal": "Rising trend: " + t["reason"], "lead_time_s": None, "evidence": ""})
    for r in services:
        if r["trend"] == "rising":
            signals.append({"severity": "Medium", "when": "end of period", "where": r["service"],
                            "signal": f"Warning+error rate rose from {r['rate_start']:.2%} to {r['rate_end']:.2%}",
                            "lead_time_s": None, "evidence": ""})
    signals.sort(key=lambda s: (-SEV_ORDER.get(s["severity"], 0), s["when"]))

    return {"health": health, "headline": headline,
            "counts": {"lines": int(len(logs)), "errors": errors_all, "warnings": warns_all,
                       "anomalies": int(len(A)), "high": n_high, "medium": n_med, "low": n_low,
                       "services": len(services), "services_affected": len(affected)},
            "services": services, "findings": findings, "early_warnings": signals[:30],
            "method": asum.get("method", "")}


def to_markdown(rep: dict, name: str = "") -> str:
    out = [f"# Log Analysis Report{(' – ' + name) if name else ''}", "",
           f"**Health: {rep['health']}** – {rep['headline']}", "", "## Key findings"]
    out += [f"- {f}" for f in rep["findings"]]
    out += ["", "## Service health", "", "| Service | Status | Lines | Warn+error share | Anomalies | Peak severity | Trend |",
            "|---|---|---|---|---|---|---|"]
    out += [f"| {r['service']} | {r['status']} | {r['lines']:,} | {r['warn_error_share']:.2%} | {r['anomalies']} | "
            f"{r['peak_severity']} | {r['trend']} |" for r in rep["services"]]
    out += ["", "## Early warning signals"]
    for s in rep["early_warnings"][:15]:
        out.append(f"- **{s['severity']}** · {s['when']} · {s['where']}: {s['signal']}")
        if s["evidence"]:
            out.append(f"  - evidence: `{s['evidence'][:200]}`")
    return "\n".join(out) + "\n"


def run(state: dict | None = None) -> dict:
    state = dict(state or {})
    logs = load_df(PATHS["logs"])
    windows = load_df(PATHS["windows"])
    if not pd.api.types.is_datetime64_any_dtype(windows["window_start"]):
        windows["window_start"] = pd.to_datetime(windows["window_start"])
    summary = json.loads(Path(PATHS["summary"]).read_text(encoding="utf-8")) if Path(PATHS["summary"]).exists() else {}
    ap = PROCESSED / "anomalies.json"
    anomalies = json.loads(ap.read_text(encoding="utf-8")) if ap.exists() else None
    def _opt(name):
        p = PROCESSED / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    rep = build_report(logs, windows, summary, anomalies, _opt("findings.json"), _opt("patterns.json"), _opt("trends.json"))
    OUT_JSON.write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    OUT_MD.write_text(to_markdown(rep), encoding="utf-8")
    print(rep["headline"])
    state["log_report_path"] = str(OUT_JSON)
    state["log_report_headline"] = rep["headline"]
    return state


if __name__ == "__main__":
    run({})
