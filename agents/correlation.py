"""Correlation Agent: links related events across services into incidents with a timeline and a likely origin.

How it works (labels are never used):
  1. Findings (from the Incident Agent, benign noise excluded) that start within GROUP_GAP_MIN minutes of each other
     (a finding counts as active for at most ACTIVE_MAX_MIN minutes) are grouped into one INCIDENT, even when they
     are on different services.
  2. For each incident the related events are collected across services:
       - for an entity (VM) finding: every line of that VM, plus every line of the requests that touched it
         (request IDs link nova-api -> nova-scheduler -> nova-compute; shared background-task requests are skipped)
       - for a time-window finding: the warning / error lines of that service in the window
  3. The events are put in one timeline (time order). The earliest warning/error line is the ROOT-CAUSE CANDIDATE
     and its service the ORIGIN service; the chain of services shows how the problem travelled.
  4. Each incident keeps the strongest finding's severity, status and recommended action.

Reads   logs.parquet, findings.json
Writes  data/processed/correlation.json
Run alone:  python -m agents.correlation
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from agents.io_utils import PATHS, load_df

PROC = Path(PATHS["logs"]).parent
OUT = PROC / "correlation.json"
GROUP_GAP_MIN = 10
ACTIVE_MAX_MIN = 30
TIMELINE_MAX = 40
REQ_VMS: dict = {}
PROBLEM = {"WARNING", "WARN", "ERROR", "CRITICAL", "FATAL"}
INFORMATIVE = r"error|fail|invalid|exception|refused|denied|timeout|unable|cannot|bad |could not"
SEV = {"High": 3, "Medium": 2, "Low": 1}


def group_findings(findings: list[dict]) -> list[list[dict]]:
    fs = sorted(findings, key=lambda f: pd.Timestamp(f["window_start"]))
    groups, end = [], None
    for f in fs:
        s, e = pd.Timestamp(f["window_start"]), pd.Timestamp(f["window_end"])
        e = min(e, s + pd.Timedelta(minutes=ACTIVE_MAX_MIN))  # a long-lived VM must not swallow later findings
        if groups and s <= end + pd.Timedelta(minutes=GROUP_GAP_MIN):
            groups[-1].append(f)
            end = max(end, e)
        else:
            groups.append([f])
            end = e
    return groups


def related_events(group: list[dict], logs: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for f in group:
        if f.get("entity_id"):
            vm = logs[logs["instance_id"].astype(str) == str(f["entity_id"])]
            reqs = [r for r in vm["request_id"].dropna().unique() if REQ_VMS.get(r, 0) <= 1]  # skip shared background tasks
            via = logs[logs["request_id"].isin(reqs)] if len(reqs) else vm.iloc[0:0]
            parts += [vm.assign(link_type="same VM"), via.assign(link_type="same request")]
        else:
            s, e = pd.Timestamp(f["window_start"]), pd.Timestamp(f["window_end"])
            m = (logs["timestamp"] >= s) & (logs["timestamp"] < e) & \
                logs["level"].astype(str).str.upper().isin(PROBLEM)
            svcs = set(str(f["service"]).split(", "))
            hit = logs[m & logs["service"].astype(str).isin(svcs)]
            if hit.empty and "response_time" in logs:  # e.g. a latency spike: show the slowest requests instead
                w = logs[(logs["timestamp"] >= s) & (logs["timestamp"] < e) & logs["service"].astype(str).isin(svcs)]
                hit = w.nlargest(10, "response_time") if w["response_time"].notna().any() else w.head(0)
            parts.append(hit.assign(link_type="same window"))
    if not parts:
        return logs.iloc[0:0]
    ev = pd.concat(parts)
    ev = ev[~ev.index.duplicated()].sort_values("timestamp")
    return ev


def timeline(ev: pd.DataFrame) -> list[dict]:
    if ev.empty:
        return []
    lv = ev["level"].astype(str).str.upper()
    prob = ev[lv.isin(PROBLEM)]
    # keep: first lines, every problem line (up to the limit), last lines; first line of each new service
    first_svc = ev.drop_duplicates("service")
    pick = pd.concat([ev.head(5), first_svc, prob.head(TIMELINE_MAX - 15), ev.tail(5)])
    pick = pick[~pick.index.duplicated()].sort_values("timestamp").head(TIMELINE_MAX)
    return [{"time": str(r.timestamp)[:23], "service": str(r.service), "level": str(r.level),
             "event": str(r.template)[:160], "message": str(r.message)[:220],
             "request_id": None if pd.isna(r.request_id) else str(r.request_id),
             "vm": None if pd.isna(r.instance_id) else str(r.instance_id), "link": r.link_type}
            for r in pick.itertuples()]


def run(state: dict | None = None) -> dict:
    state = dict(state or {})
    fp = PROC / "findings.json"
    if not fp.exists():
        raise FileNotFoundError("findings.json not found – run the Incident Agent first.")
    findings = [f for f in json.loads(fp.read_text()).get("findings", []) if not f.get("is_benign_noise")]
    logs = load_df(state.get("logs_path", PATHS["logs"]))
    logs["timestamp"] = pd.to_datetime(logs["timestamp"], format="mixed", errors="coerce")
    for c in ("request_id", "instance_id"):
        if c not in logs:
            logs[c] = None

    global REQ_VMS
    REQ_VMS = logs.dropna(subset=["request_id"]).groupby("request_id")["instance_id"].nunique().to_dict()
    incidents = []
    for n, g in enumerate(group_findings(findings), 1):
        ev = related_events(g, logs)
        lv = ev["level"].astype(str).str.upper() if len(ev) else pd.Series(dtype=str)
        prob = ev[lv.isin(PROBLEM)] if len(ev) else ev
        root = None
        if len(prob):  # earliest problem; among lines of the same second prefer the readable error message
            same = prob[prob["timestamp"] <= prob["timestamp"].iloc[0] + pd.Timedelta(seconds=1)]
            good = same[same["template"].astype(str).str.contains(INFORMATIVE, case=False, regex=True)
                        & ~same["template"].astype(str).str.match(r"^\s*(<PATH>|File |u[\"']|raise )")]
            root = (good if len(good) else same).iloc[0]
        elif len(ev):
            root = ev.iloc[0]
        chain = list(dict.fromkeys(ev["service"].astype(str))) if len(ev) else []
        lead = max(g, key=lambda f: (SEV.get(f["severity"], 0), f["severity_score"]))
        services = sorted({s for f in g for s in str(f["service"]).split(", ")} | set(chain))
        incidents.append({
            "incident_id": f"INC-{n:02d}", "title": lead["title"],
            "start": str(min(pd.Timestamp(f["window_start"]) for f in g)),
            "end": str(max(pd.Timestamp(f["window_end"]) for f in g)),
            "findings": [f["finding_id"] for f in g], "services": services,
            "vms": sorted({f["entity_id"] for f in g if f.get("entity_id")}),
            "requests_linked": int(ev["request_id"].nunique()) if len(ev) else 0,
            "events_linked": int(len(ev)), "service_chain": chain,
            "origin_service": None if root is None else str(root.service),
            "root_is_problem_line": bool(len(prob)),
            "root_cause_candidate": None if root is None else {
                "time": str(root.timestamp)[:23], "service": str(root.service), "level": str(root.level),
                "event": str(root.template)[:200], "message": str(root.message)[:300]},
            "severity": lead["severity"], "severity_score": lead["severity_score"], "status": lead["status"],
            "recommended_action": lead["recommended_action"], "cross_service": len(services) > 1,
            "timeline": timeline(ev)})
    incidents.sort(key=lambda i: (-SEV.get(i["severity"], 0), -i["severity_score"]))
    summary = {"incidents": len(incidents), "cross_service": sum(i["cross_service"] for i in incidents),
               "findings_grouped": len(findings), "events_linked": sum(i["events_linked"] for i in incidents)}
    OUT.write_text(json.dumps({"summary": summary, "rules": {"group_gap_minutes": GROUP_GAP_MIN},
                               "incidents": incidents}, indent=2, default=str))
    state["correlation_path"] = str(OUT)
    state["correlation_summary"] = summary
    print(f"  {summary}")
    return state


if __name__ == "__main__":
    run({})
