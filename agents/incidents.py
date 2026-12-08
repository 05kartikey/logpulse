"""Incident Agent: turns every anomaly into an evidence-backed finding an engineer can act on.

Adapted from the incident-intelligence agent of the team's second prototype (fact sheet, explainable severity,
status rules, confidence, action playbook), rebuilt for this pipeline's anomalies and for OpenStack.

For every anomaly episode it builds a FACT SHEET containing only values the detectors produced, then:
  detectors     independent signals that agree: Isolation Forest, slow-operation rule, z-score per metric,
                rare event, a rising trend (Trend Agent) or a new problem type (Pattern Agent) in the window
  severity      0-100, every point listed in score_breakdown:
                  anomaly strength      40 x anomaly score (0-1)
                  independent detectors 15 each (max 3)
                  deviation size        5 / 10 / 15 if a value is >= 1.5x / 2x / 5x its normal level
                  error lines           15 if ERROR/CRITICAL lines are in scope
                  warning/error volume  1 per problem line in scope (max 10)
                  persistence           5 if it lasted >= 3 windows / the entity lived >= 10 minutes
                  early warning         5 if a trend, a new problem type or a warning line came before it
                High >= 65, Medium >= 40, else Low
  benign noise  a time-window spike of log volume only, with no error / failure lines and no rare event:
                a busy period, not an incident. It drops one severity band.
  status        confirmed incident    High severity, >= 2 detectors AND error/failure lines in scope
                detected anomaly      statistically unusual, not corroborated enough to call an incident
                insufficient evidence no log lines could be attached
  confidence    0.3 + 0.1 per detector (max 3) + 0.2 if failure lines + 0.15 x severity/100 (max 0.95)
  action        from the playbook below (OpenStack-aware, generic fallback), with concrete checks, plus the
                next best action (a direct fix: restart, clean up, scale, reset) and a typical recovery time; a
                next best action that changes a running system always requires human approval (agents/actions.py)
The explanation is written only from the fact sheet, so the Evidence Verification Agent can check it.
Labels are never used.

Reads   anomalies.json, logs.parquet, trends.json (optional), patterns.json (optional)
Writes  data/processed/findings.json
Run alone:  python -m agents.incidents
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from agents.actions import safety
from agents.io_utils import PATHS, load_df

PROC = Path(PATHS["logs"]).parent
OUT = PROC / "findings.json"
ERROR_LEVELS = {"ERROR", "CRITICAL", "FATAL", "SEVERE"}
WARN_LEVELS = {"WARNING", "WARN"}
FAILURE_RX = r"error|fail|exception|refused|timeout|timed out|invalid|denied|unable|cannot|traceback"
HIGH, MEDIUM = 65, 40

# (category, pattern matched against reason + evidence, recommended action, checks)
PLAYBOOK = [
    ("Identity / token validation failure", r"validating token|keystone|identity response|unauthori[sz]ed|\b401\b",
     "Check the identity service (Keystone) and its endpoint as seen from nova-api: is it up, are tokens and "
     "certificates valid, did its configuration change? Retry the failed requests once it answers normally.",
     ["Is Keystone reachable from the API node?", "Did token validation return errors in this window?",
      "Any certificate, configuration or deployment change at this time?"]),
    ("Disk / image cache problem", r"qemu-img|disk info|backing file|InvalidDiskInfo|unknown base file|image cache",
     "Check the compute node's instance and image cache disk (/var/lib/nova/instances/_base): free space, "
     "corrupted or orphaned base files. Verify qemu-img can read the instance disks and run the image cache cleanup.",
     ["Free space on the instances / _base volume", "Which instance disk failed the qemu-img check?",
      "Did the image cache manager pass fail more than once?"]),
    ("Scheduling failure", r"no valid host|novalidhost|scheduler.*fail",
     "Check capacity and filters in nova-scheduler: free RAM, disk and vCPUs per host, and disabled or down "
     "compute services.", ["Available capacity per compute host", "Compute services up and enabled?"]),
    ("Connection / timeout problem", r"timed out|timeout|connection refused|connection reset|unreachable",
     "Check the dependency the timeouts point to (database, message queue, network path) and its latency in the "
     "same window.", ["Which dependency timed out?", "Did its latency or error rate rise at the same time?"]),
]
BY_KIND = {
    "stuck": ("Stuck or very long VM lifecycle",
              "Inspect the VM's state in nova (vm_state / task_state) and the hypervisor on its compute node, and look "
              "for messages repeated for this instance. Reset or delete the stuck instance and check the node for "
              "resource exhaustion.",
              ["Current vm_state / task_state of the instance", "Repeated messages for this instance in the evidence",
               "Disk, memory and CPU of its compute node"]),
    "slow": ("Slow VM operation (spawn / delete)",
             "Compare hypervisor load, image download time and disk I/O on that compute node, and check whether other "
             "operations on the same host were slow at the same time.",
             ["Other slow spawns on the same host?", "Image size and download time", "Disk I/O on the compute node"]),
    "vm_errors": ("Errors during the VM lifecycle",
                  "Open the instance's ERROR lines (evidence), follow the matching request through nova-api and the "
                  "compute log, then retry or rebuild the instance.",
                  ["Which step of the lifecycle raised the error?", "Same error on other instances?"]),
    "vm": ("Unusual VM behaviour",
           "Compare this instance's event sequence with a normal one (evidence lines) to find the step that differs, "
           "then check that step on its compute node.",
           ["Which events are missing or repeated compared with a normal VM?"]),
    "response time (p95)": ("API latency increase",
                            "Check nova-api worker saturation, database and message-queue latency, and the slowest "
                            "endpoints in this window.", ["Slowest endpoints in the window", "DB / MQ latency"]),
    "HTTP 5xx": ("API errors (5xx)", "Check nova-api errors in the window and the backend each failing request depends on.",
                 ["Which endpoints returned 5xx?", "Backend errors at the same time?"]),
    "error rate": ("Error spike", "Open the evidence lines, group them by event type and host, and check whether one "
                                  "host or one event type explains most of them before treating it as service-wide.",
                   ["Top error event type in the window", "One host or many?"]),
    "warning rate": ("Warning spike", "Check which warning event type increased and whether it precedes errors on the "
                                      "same service.", ["Top warning event type", "Were errors seen afterwards?"]),
    "log volume": ("Log volume change", "Confirm the service is running and reporting. A jump can mean a retry loop or a "
                                        "burst of requests; a drop can mean an outage or a broken log shipper.",
                   ["Request rate in the same window", "Service health / restarts"]),
    "operation duration": ("Slow operations", "Check the hosts that ran the slow operations and their load at that time.",
                           ["Which hosts ran the slow operations?"]),
}
DEFAULT = ("Anomaly", "Review the evidence lines and the metric change before deciding whether to escalate.",
           ["What changed in this window compared with normal?"])

# Next best action (a direct fix to apply once the checks confirm the cause) and a TYPICAL recovery time in minutes.
# These are playbook values, not measured: the Advisor prefers the durations of similar incidents in the data.
IMMEDIATE = {
    "Identity / token validation failure": ("Restart or fail over the identity service (Keystone), then retry the "
                                            "failed requests.", 15),
    "Disk / image cache problem": ("Free disk space on the compute node: remove unused base images with the image "
                                   "cache cleanup, then restart nova-compute.", 30),
    "Scheduling failure": ("Add capacity: bring a disabled compute host back or scale out with a new one.", 30),
    "Connection / timeout problem": ("Restart the failing dependency or its connection pool, or fail over to a "
                                     "replica.", 15),
    "Stuck or very long VM lifecycle": ("Reset the VM's state and reboot it; rebuild it if it does not recover.", 10),
    "Slow VM operation (spawn / delete)": ("Steer new VMs away from the slow host (disable it in the scheduler) "
                                           "until its load drops.", 20),
    "Errors during the VM lifecycle": ("Rebuild or recreate the VM.", 10),
    "Unusual VM behaviour": ("Rebuild the VM if it keeps misbehaving.", 10),
    "API latency increase": ("Scale out nova-api workers or restart nova-api; clear a backed-up message queue.", 10),
    "API errors (5xx)": ("Restart the failing backend, then nova-api.", 15),
    "Error spike": ("Restart the affected service if the errors keep rising after the top error is checked.", 10),
    "Warning spike": ("No direct fix yet: watch whether errors follow.", None),
    "Log volume change": ("Throttle the noisy client or restart the process stuck in a retry loop.", 10),
    "Slow operations": ("Move load off the slow host.", 20),
}


def _load_json(name: str):
    p = PROC / name
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    except Exception:
        return None


def _kind(ep: dict) -> str:
    r = ep.get("reason", "")
    if ep["type"] == "entity":
        m = re.search(r"lifecycle took ([\d.]+) s \(normal ≈ ([\d.]+) s\)", r)
        if m and float(m.group(1)) > 10 * max(float(m.group(2)), 1):
            return "stuck"
        if "very slow operation" in r or "max op seconds" in r:
            return "slow"
        if "n errors" in r:
            return "vm_errors"
        return "vm"
    sig = (ep.get("signals") or [""])[0]
    return next((k for k in BY_KIND if k in sig), sig)


def classify(ep: dict) -> tuple[str, str, list[str]]:
    text = ep.get("reason", "") + " " + " ".join(ep.get("evidence") or [])
    for cat, rx, action, checks in PLAYBOOK:
        if re.search(rx, text, re.I):
            return cat, action, checks
    return BY_KIND.get(_kind(ep), DEFAULT)


def _scope(ep: dict, logs: pd.DataFrame, by_vm: dict | None = None,
           by_ss: dict | None = None, by_svc: dict | None = None) -> pd.DataFrame:
    if ep["type"] == "entity" and ep.get("entity_id"):
        if by_vm is not None:
            return by_vm.get(str(ep["entity_id"]), logs.iloc[0:0])
        return logs[logs["instance_id"].astype(str) == str(ep["entity_id"])]
    start, end = pd.Timestamp(ep["start"]), pd.Timestamp(ep["end"])
    if by_ss is not None and ep.get("source"):
        sub = by_ss.get((str(ep["service"]), str(ep["source"])), logs.iloc[0:0])
        return sub[(sub["timestamp"] >= start) & (sub["timestamp"] < end)] if len(sub) else sub
    if by_svc is not None and not ep.get("source"):
        sub = by_svc.get(str(ep["service"]), logs.iloc[0:0])
        return sub[(sub["timestamp"] >= start) & (sub["timestamp"] < end)] if len(sub) else sub
    m = (logs["service"].astype(str) == str(ep["service"])) & (logs["timestamp"] >= start) & (logs["timestamp"] < end)
    if ep.get("source"):
        m &= logs["source"].astype(str) == str(ep["source"])
    return logs[m]


def _early(ep: dict, trends: list, problems: list) -> tuple[list[str], dict | None]:
    """Detectors from other agents that overlap the episode, and the earliest warning before it."""
    start, end = pd.Timestamp(ep["start"]), pd.Timestamp(ep["end"])
    svcs = set(str(ep["service"]).split(", "))
    extra, first = [], None
    win_lo = start - pd.Timedelta(hours=1)
    for t in trends:
        ts, te = t.get("_ts") or pd.Timestamp(t["start"]), t.get("_te") or pd.Timestamp(t["end"])
        if t["service"] in svcs and ts <= end and te >= win_lo:
            extra.append(f"rising trend: {t['label']}")
            if ts < start and (first is None or ts < pd.Timestamp(first["time"])):
                first = {"time": str(ts), "what": t["reason"]}
    for p in problems:
        fs = p.get("_fs") or pd.Timestamp(p["first_seen"])
        if any(s in str(p.get("services", "")) for s in svcs) and win_lo <= fs <= end:
            extra.append("new problem type")
            if fs < start and (first is None or fs < pd.Timestamp(first["time"])):
                first = {"time": str(fs), "what": f"new problem type: {p['template'][:120]}"}
    if ep.get("first_warning"):
        fw = pd.Timestamp(ep["first_warning"])
        if first is None or fw < pd.Timestamp(first["time"]):
            first = {"time": str(fw), "what": "first warning line of this anomaly"}
    return sorted(set(extra)), first


def deviation_ratio(reason: str) -> float:
    """Largest 'value (normal ≈ x)' ratio in the anomaly's reason (normal floored at 1 for counts)."""
    best = 1.0
    for v, n in re.findall(r"([\d.]+)(?: s)? \(normal ≈ ([\d.]+)", reason):
        try:
            best = max(best, float(v) / max(float(n), 1.0))
        except ValueError:
            pass
    return best


def severity(ep: dict, n_det: int, n_err: int, n_problem: int, has_failure: bool, early: bool) -> tuple[int, dict]:
    ratio = deviation_ratio(ep.get("reason", ""))
    persistent = (ep["type"] == "time_window" and int(ep.get("minutes", 1)) >= 3) or (
        ep["type"] == "entity" and (pd.Timestamp(ep["end"]) - pd.Timestamp(ep["start"])).total_seconds() >= 600)
    b = {"anomaly strength": round(40 * float(ep.get("score", 0))),
         "independent detectors": 15 * min(n_det, 3),
         "deviation size": 15 if ratio >= 5 else 10 if ratio >= 2 else 5 if ratio >= 1.5 else 0,
         "error lines": 15 if n_err else 0,
         "warning/error volume": min(10, n_problem),
         "persistence": 5 if persistent else 0,
         "early warning": 5 if early else 0}
    b = {k: v for k, v in b.items() if v}
    return min(100, sum(b.values())), b


def band(score: int) -> str:
    return "High" if score >= HIGH else "Medium" if score >= MEDIUM else "Low"


def run(state: dict | None = None) -> dict:
    state = dict(state or {})
    anomalies = _load_json("anomalies.json")
    if anomalies is None:
        raise FileNotFoundError("anomalies.json not found – run the Anomaly Agent first.")
    episodes = anomalies.get("episodes", []) if isinstance(anomalies, dict) else anomalies
    logs = load_df(state.get("logs_path", PATHS["logs"]))
    if not pd.api.types.is_datetime64_any_dtype(logs["timestamp"]):
        logs["timestamp"] = pd.to_datetime(logs["timestamp"], format="mixed", errors="coerce")
    trends = (_load_json("trends.json") or {}).get("trends", [])
    problems = (_load_json("patterns.json") or {}).get("new_problem_types", [])
    for t in trends:
        t["_ts"], t["_te"] = pd.Timestamp(t["start"]), pd.Timestamp(t["end"])
    for p in problems:
        p["_fs"] = pd.Timestamp(p["first_seen"])

    if len(episodes) > 3:
        need_vm = any(ep["type"] == "entity" and ep.get("entity_id") for ep in episodes)
        need_win = any(not (ep["type"] == "entity" and ep.get("entity_id")) for ep in episodes)
        vm_mask = logs["instance_id"].notna() if (need_vm and "instance_id" in logs) else pd.Series(False, index=logs.index)
        by_vm = {k: g for k, g in logs[vm_mask].groupby(logs.loc[vm_mask, "instance_id"].astype(str), sort=False)} if vm_mask.any() else ({} if need_vm else None)
        if need_win:
            svc_s, src_s = logs["service"].astype(str), logs["source"].astype(str)
            by_ss = {k: g for k, g in logs.groupby([svc_s, src_s], sort=False)}
            by_svc = {k: g for k, g in logs.groupby(svc_s, sort=False)}
        else:
            by_ss = by_svc = None
    else:
        by_vm = by_ss = by_svc = None

    findings = []
    for n, ep in enumerate(episodes, 1):
        scope = _scope(ep, logs, by_vm=by_vm, by_ss=by_ss, by_svc=by_svc)
        lv = scope["level"].astype(str).str.upper()
        n_err, n_warn = int(lv.isin(ERROR_LEVELS).sum()), int(lv.isin(WARN_LEVELS).sum())
        n_fail = int(scope["message"].astype(str).str.contains(FAILURE_RX, case=False, regex=True).sum())
        rare = "rare event" in ep.get("reason", "")
        if ep["type"] == "entity":
            detectors = ["Isolation Forest (lifecycle)"] + (["slow-operation rule"] if "very slow operation" in ep["reason"] else [])
        else:
            detectors = [f"z-score: {s}" for s in ep.get("signals", [])]
        if rare:
            detectors.append("rare event")
        extra, early = _early(ep, trends, problems)
        detectors += extra
        came_first = early is not None and pd.Timestamp(early["time"]) < pd.Timestamp(ep["start"])
        score, breakdown = severity(ep, len(detectors), n_err, n_err + n_warn, bool(n_err or n_fail), came_first)
        sev = band(score)
        benign = (ep["type"] == "time_window" and set(ep.get("signals", [])) <= {"log volume"}
                  and not n_err and not n_fail and not rare)
        if benign:
            sev = {"High": "Medium", "Medium": "Low"}.get(sev, "Low")
        evidence = ep.get("evidence") or []
        if not evidence:
            status = "insufficient evidence"
        elif sev == "High" and len(detectors) >= 2 and (n_err or n_fail):
            status = "confirmed incident"
        else:
            status = "detected anomaly"
        conf = 0.2 if status == "insufficient evidence" else round(min(
            0.95, 0.3 + 0.1 * min(len(detectors), 3) + (0.2 if (n_err or n_fail) else 0) + 0.15 * score / 100), 2)
        if benign:
            conf = round(conf * 0.6, 2)
        category, action, checks = classify(ep)
        who = f"VM {ep['entity_id']}" if ep.get("entity_id") else ep["service"]
        expl = (f"{category} on {who} ({ep['service']}) from {str(ep['start'])[:19]} to {str(ep['end'])[:19]}. "
                f"Why it was flagged: {ep['reason']}. "
                f"Detectors that agree: {', '.join(detectors)}. "
                f"In scope: {n_err} error and {n_warn} warning lines, {n_fail} lines with failure words. "
                f"Severity {score}/100 ({sev}); status: {status}.")
        if benign:
            expl += " Marked as benign noise: a busy period without error or failure lines."
        if early:
            expl += f" Earliest warning: {early['what']} at {early['time'][:19]}."
        facts = {"service": ep["service"], "entity_id": ep.get("entity_id"), "start": ep["start"], "end": ep["end"],
                 "reason": ep["reason"], "detectors": detectors, "error_lines": n_err, "warning_lines": n_warn,
                 "failure_lines": n_fail, "severity_score": score, "score_breakdown": breakdown, "severity": sev,
                 "status": status, "confidence": conf, "early_warning": early, "evidence": evidence[:5]}
        lead = None
        if early:
            lead = round((pd.Timestamp(ep["start"]) - pd.Timestamp(early["time"])).total_seconds(), 1)
        findings.append({
            "finding_id": f"F-{n:02d}", "episode_id": ep.get("episode_id", n), "type": ep["type"],
            "title": f"{category} – {who}", "category": category, "service": ep["service"],
            "entity_id": ep.get("entity_id"), "window_start": ep["start"], "window_end": ep["end"],
            "severity": sev, "severity_score": score, "score_breakdown": breakdown, "detectors": detectors,
            "status": status, "confidence": conf, "is_benign_noise": benign,
            "error_lines": n_err, "warning_lines": n_warn, "failure_lines": n_fail,
            "early_warning": early, "lead_time_s": lead if lead and lead > 0 else None,
            "explanation": expl, "recommended_action": action, "checks": checks,
            "immediate_action": IMMEDIATE.get(category, (None, None))[0],
            "typical_recovery_min": IMMEDIATE.get(category, (None, None))[1],
            "immediate_action_safety": safety(IMMEDIATE.get(category, (None, None))[0], category),
            "evidence": evidence[:5], "facts": facts, "wording_source": "deterministic"})

    order = {"confirmed incident": 0, "detected anomaly": 1, "insufficient evidence": 2}
    findings.sort(key=lambda f: (f["is_benign_noise"], order[f["status"]], -f["severity_score"]))
    summary = {"findings": len(findings),
               "confirmed": sum(f["status"] == "confirmed incident" for f in findings),
               "detected": sum(f["status"] == "detected anomaly" for f in findings),
               "insufficient": sum(f["status"] == "insufficient evidence" for f in findings),
               "benign": sum(f["is_benign_noise"] for f in findings),
               "high": sum(f["severity"] == "High" for f in findings),
               "medium": sum(f["severity"] == "Medium" for f in findings),
               "low": sum(f["severity"] == "Low" for f in findings),
               "categories": pd.Series([f["category"] for f in findings], dtype=object).value_counts().to_dict()}
    OUT.write_text(json.dumps({"summary": summary, "rules": {"high": HIGH, "medium": MEDIUM},
                               "findings": findings}, indent=2, default=str), encoding="utf-8")
    state["findings_path"] = str(OUT)
    state["findings_summary"] = summary
    print(f"  {summary}")
    return state


if __name__ == "__main__":
    run({})
