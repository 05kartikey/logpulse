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
  4. Each incident keeps the strongest finding's severity, status and recommended action, its ERROR CODES
     (HTTP 4xx/5xx, exception names, errno), the ORDER of its findings with the lag between them, and the order in
     which each service first appears.
  5. Incidents with the same SIGNATURE (root-cause event type, else error codes, else kind) are one RECURRING
     PROBLEM, e.g. the same disk error on 7 different VMs.
  6. ENRICHMENT: each incident gets its context - the role of every service involved and what it depends on
     (known roles for OpenStack services), the calls actually observed between services (learned from request
     IDs), the hosts (named in its lines, else from the same service's resource reports), IP addresses, and
     environment / version when the logs carry them ("not in logs" otherwise - never guessed).
  7. PAIRWISE SCORE (teammate's method): every pair of findings is scored from temporal proximity (30%), shared
     services (20%), shared event types (25%), shared error codes (15%) and shared request IDs / same VM (10%);
     "related" at >= 0.60 with supporting evidence, "recurrence" when the event types match far apart in time.
  correlate(episodes) does steps 1, 4 and 5 on plain episode dicts without logs (mock data, tests).

Reads   logs.parquet, findings.json
Writes  data/processed/correlation.json
Run alone:  python -m agents.correlation
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from agents.io_utils import PATHS, load_df

PROC = Path(PATHS["logs"]).parent
OUT = PROC / "correlation.json"
GROUP_GAP_MIN = 10
ACTIVE_MAX_MIN = 30
TIMELINE_MAX = 40
REQ_VMS: dict = {}
# error codes: HTTP 4xx/5xx, exception / error class names, errno, codes after "validating token:"
ERROR_CODE_RX = re.compile(r"status: ([45]\d\d)|\b([A-Z][A-Za-z]+(?:Error|Exception|Fault))\b|\b(Errno \d+)"
                           r"|validating token: (\d{3})|\bcode[=: ]+(\d{3,})|exception\.([A-Z]\w+)")
PROBLEM = {"WARNING", "WARN", "ERROR", "CRITICAL", "FATAL"}
INFORMATIVE = r"error|fail|invalid|exception|refused|denied|timeout|unable|cannot|bad |could not"
SEV = {"High": 3, "Medium": 2, "Low": 1}


# What each known service does and what it depends on (OpenStack); other services get the data-driven view only.
SERVICE_ROLES = {
    "nova-api": ("REST API: receives user requests (create, list, delete VMs)",
                 ["keystone (identity / tokens)", "nova-scheduler", "nova-conductor", "database", "message queue"]),
    "nova-scheduler": ("chooses the compute host for each new VM", ["database", "message queue"]),
    "nova-compute": ("runs the VMs on its host through the hypervisor",
                     ["hypervisor (libvirt / QEMU)", "image service (glance) and local image cache",
                      "network (neutron)", "message queue"]),
    "nova-conductor": ("database access for the compute nodes", ["database", "message queue"]),
    "keystone": ("identity: users and tokens", ["database"]),
    "glance": ("image service: VM disk images", ["image store", "database"]),
    "neutron": ("networking for the VMs", ["database", "message queue"]),
}
HOST_RX = re.compile(r"\bname=([A-Za-z][\w.-]+)|\bhost[=: ]+([A-Za-z][\w.-]+)")
IP_RX = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


def observed_dependencies(logs: pd.DataFrame) -> list[dict]:
    """Which service hands a request to which, learned from request IDs (first appearance order per request)."""
    r = logs.dropna(subset=["request_id"])
    if r.empty:
        return []
    first = r.groupby(["request_id", r["service"].astype(str)])["timestamp"].min().reset_index()
    first = first.sort_values(["request_id", "timestamp"])
    first["next"] = first.groupby("request_id")["service"].shift(-1)
    edges = first.dropna(subset=["next"]).groupby(["service", "next"]).size().reset_index(name="requests")
    return [{"from": a, "to": b, "requests": int(n)} for a, b, n in edges.sort_values("requests", ascending=False).itertuples(index=False)]


def known_hosts(logs: pd.DataFrame) -> dict:
    """Hosts named in resource reports, per (source, service)."""
    m = logs["message"].astype(str).str.extract(HOST_RX)
    h = m[0].fillna(m[1])
    x = logs.assign(_host=h).dropna(subset=["_host"])
    return {(str(s), str(v)): sorted(g["_host"].unique().tolist())[:5]
            for (s, v), g in x.groupby([x["source"].astype(str), x["service"].astype(str)])}


def enrich(ev: pd.DataFrame, services: list[str], logs: pd.DataFrame, hosts_by: dict, deps: list[dict]) -> dict:
    """Context of one incident: role and dependencies of each service, hosts, IPs, environment, version."""
    msgs = ev["message"].astype(str) if len(ev) else pd.Series(dtype=str)
    found = msgs.str.extract(HOST_RX) if len(msgs) else pd.DataFrame()
    hosts = sorted(set(found[0].dropna()) | set(found[1].dropna())) if len(found) else []
    basis = "named in the incident's log lines"
    if not hosts and len(ev):
        srcs = set(ev["source"].astype(str))
        hosts = sorted({h for (src, svc), hs in hosts_by.items() if src in srcs and svc in services for h in hs})
        basis = "from the resource reports of the same service and run" if hosts else "not in logs"
    ips = sorted(set(IP_RX.findall(" ".join(msgs.head(200))))) if len(msgs) else []
    ctx = {"services": {}, "hosts": hosts or ["not in logs"], "hosts_basis": basis, "ips": ips[:5]}
    for svc in services:
        role, deps_known = SERVICE_ROLES.get(svc, ("not described for this system", []))
        ctx["services"][svc] = {"role": role, "depends_on": deps_known,
                                "observed_calls": [f"{d['from']} -> {d['to']}" for d in deps
                                                   if svc in (d["from"], d["to"])][:3]}
    for key, cols in (("environment", ["env", "environment"]), ("version", ["version", "app_version"])):
        col = next((c for c in cols if c in logs.columns), None)
        vals = sorted(ev[col].dropna().astype(str).unique().tolist())[:3] if (col and len(ev)) else []
        ctx[key] = vals or ["not in logs"]
    return ctx


def impact(group: list[dict], ev: pd.DataFrame) -> dict:
    """What the incident touched, measured from the data."""
    s = min(pd.Timestamp(f["window_start"]) for f in group)
    e = max(pd.Timestamp(f["window_end"]) for f in group)
    lv = ev["level"].astype(str).str.upper() if len(ev) else pd.Series(dtype=str)
    return {"vms_affected": int(ev["instance_id"].nunique()) if len(ev) else 0,
            "requests_affected": int(ev["request_id"].nunique()) if len(ev) else 0,
            "services_affected": sorted(set(ev["service"].astype(str))) if len(ev) else [],
            "duration_s": round((e - s).total_seconds(), 1),
            "error_lines": int(lv.isin(["ERROR", "CRITICAL", "FATAL"]).sum()),
            "warning_lines": int(lv.isin(["WARNING", "WARN"]).sum())}


# ------------------------------------------------------------------ pairwise correlation score
# Contributed by a teammate (pairwise approach, branch correlation-pairwise) and merged here: every pair of findings
# gets a score from weighted, explainable factors; a pair is RELATED when the score passes the threshold, they come
# from the same run, overlap in time and share supporting evidence; a RECURRENCE when they share the event types but
# are far apart in time.
PAIR_TIME_WINDOW_S = 300
PAIR_THRESHOLD = 0.60
PAIR_WEIGHTS = {"temporal": 0.30, "service": 0.20, "templates": 0.25, "error_codes": 0.15, "evidence": 0.10}


def _jaccard(a, b) -> float:
    a, b = set(a or []), set(b or [])
    return len(a & b) / len(a | b) if a and b else 0.0


def temporal_score(a: dict, b: dict) -> float:
    sa, ea, sb, eb = (pd.Timestamp(x) for x in (a["start"], a["end"], b["start"], b["end"]))
    gap = max(0.0, (sb - ea).total_seconds(), (sa - eb).total_seconds())
    proximity = max(0.0, 1 - gap / PAIR_TIME_WINDOW_S)
    longest = max(1.0, (ea - sa).total_seconds(), (eb - sb).total_seconds())
    return proximity * min(1.0, PAIR_TIME_WINDOW_S / longest)  # very long episodes overlap everything: penalise


def correlate_pair(a: dict, b: dict) -> dict:
    """a, b: dicts with id, start, end, service, source, template_ids, error_codes, request_ids, entity_id."""
    t = temporal_score(a, b)
    factors, weights, reasons = {"temporal": t}, {"temporal": PAIR_WEIGHTS["temporal"]}, []
    if t > 0:
        reasons.append("close in time")
    for name, la, lb, why in (("service", set(str(a.get("service", "")).split(", ")), set(str(b.get("service", "")).split(", ")),
                               "overlapping services"),
                              ("templates", a.get("template_ids"), b.get("template_ids"), "shared event types"),
                              ("error_codes", a.get("error_codes"), b.get("error_codes"), "shared error codes")):
        if la and lb:
            factors[name], weights[name] = _jaccard(la, lb), PAIR_WEIGHTS[name]
            if factors[name] > 0:
                reasons.append(why)
    ev = []
    if a.get("request_ids") and b.get("request_ids"):
        ev.append(_jaccard(a["request_ids"], b["request_ids"]))
        if ev[-1] > 0:
            reasons.append("shared request IDs")
    if a.get("entity_id") and b.get("entity_id"):
        ev.append(float(a["entity_id"] == b["entity_id"]))
        if ev[-1] > 0:
            reasons.append("same VM")
    if ev:
        factors["evidence"], weights["evidence"] = max(ev), PAIR_WEIGHTS["evidence"]
    coverage = sum(weights.values())
    score = sum(factors[k] * weights[k] for k in factors) / coverage
    same_source = a.get("source") == b.get("source")
    support = any(factors.get(k, 0) > 0 for k in ("templates", "error_codes", "evidence"))
    related = same_source and t > 0 and support and coverage >= 0.40 and score >= PAIR_THRESHOLD
    recurring = same_source and t == 0 and factors.get("service", 0) > 0 and factors.get("templates", 0) >= 0.80
    return {"from": a["id"], "to": b["id"], "score": round(score, 4), "related": related, "recurring": recurring,
            "relationship": "incident" if related else "recurrence" if recurring else "unrelated",
            "factors": {k: round(v, 4) for k, v in factors.items()}, "reasons": reasons}


def pair_features(f: dict, logs: pd.DataFrame, idx: dict | None = None) -> dict:
    ev = related_events([f], logs, idx=idx)
    lv = ev["level"].astype(str).str.upper() if len(ev) else pd.Series(dtype=str)
    prob = ev[lv.isin(PROBLEM)] if len(ev) else ev
    return {"id": f["finding_id"], "start": f["window_start"], "end": f["window_end"], "service": f["service"],
            "source": str(ev["source"].mode().iloc[0]) if len(ev) else None,
            "template_ids": sorted(set((prob if len(prob) else ev)["template_id"].astype(str))) if len(ev) else [],
            "error_codes": error_codes(prob["message"].tolist()) if len(prob) else [],
            "request_ids": sorted(set(ev["request_id"].dropna().astype(str))) if len(ev) else [],
            "entity_id": f.get("entity_id")}


def pairwise(findings: list[dict], logs: pd.DataFrame, idx: dict | None = None) -> list[dict]:
    feats = [pair_features(f, logs, idx=idx) for f in findings]
    out = []
    for i in range(len(feats)):
        for j in range(i + 1, len(feats)):
            r = correlate_pair(feats[i], feats[j])
            if r["relationship"] != "unrelated":
                out.append(r)
    return sorted(out, key=lambda r: -r["score"])


def error_codes(texts) -> list[str]:
    out = set()
    for t in texts:
        for m in ERROR_CODE_RX.findall(str(t)):
            out.update(x if not x.isdigit() else f"HTTP {x}" if len(x) == 3 else f"code {x}" for x in m if x)
    return sorted(out)


def normalize(ep: dict) -> dict:
    """Accept a finding, an anomaly episode or a mock dict (id, service, start, end, severity, score, ...)."""
    return {"id": ep.get("finding_id") or ep.get("id") or ep.get("episode_id"),
            "service": str(ep.get("service", "")),
            "window_start": ep.get("window_start") or ep.get("start"),
            "window_end": ep.get("window_end") or ep.get("end") or ep.get("window_start") or ep.get("start"),
            "severity": ep.get("severity", "Medium"),
            "severity_score": ep.get("severity_score", ep.get("score", 0)),
            "template": ep.get("template") or ep.get("category"),
            "error_codes": list(ep.get("error_codes") or []),
            "entity_id": ep.get("entity_id"), "evidence_log_ids": ep.get("evidence_log_ids", [])}


def sequence(group: list[dict]) -> list[dict]:
    """Findings of one incident in time order, with the lag to the previous one (the ordering / chain)."""
    out, prev = [], None
    for f in sorted(group, key=lambda f: pd.Timestamp(f["window_start"])):
        t = pd.Timestamp(f["window_start"])
        out.append({"id": f.get("finding_id") or f.get("id"), "service": f["service"], "start": str(t),
                    "lag_s": None if prev is None else round((t - prev).total_seconds(), 1)})
        prev = t
    return out


def signature(template: str | None, codes: list[str], fallback: str) -> str:
    """What makes two incidents 'the same problem': the root-cause event type, else its error codes, else its kind."""
    if template:
        return "event: " + str(template)[:120]
    if codes:
        return "codes: " + ", ".join(codes)
    return "kind: " + fallback


def recurring(items: list[dict]) -> list[dict]:
    """Incidents (or groups) that share a signature = one recurring problem."""
    by: dict = {}
    for it in items:
        by.setdefault(it["signature"], []).append(it)
    out = []
    for sig, g in by.items():
        if len(g) < 2:
            continue
        starts = sorted(pd.Timestamp(i["start"]) for i in g)
        out.append({"signature": sig, "occurrences": len(g), "incidents": [i["incident_id"] for i in g],
                    "first_seen": str(starts[0]), "last_seen": str(starts[-1]),
                    "services": sorted({s for i in g for s in i["services"]}),
                    "origin_services": sorted({i["origin_service"] for i in g if i.get("origin_service")}),
                    "error_codes": sorted({c for i in g for c in i.get("error_codes", [])}),
                    "worst_severity": max((i["severity"] for i in g), key=lambda x: SEV.get(x, 0))})
    return sorted(out, key=lambda r: -r["occurrences"])


def correlate(episodes: list[dict], gap_min: int = GROUP_GAP_MIN) -> dict:
    """Log-free correlation of plain episode dicts (used by the tests and usable with mock data):
    groups by time, orders each group, and finds recurring problems by template / error code."""
    eps = [normalize(e) for e in episodes]
    groups = group_findings(eps, gap_min)
    incidents = []
    for n, g in enumerate(groups, 1):
        lead = max(g, key=lambda f: (SEV.get(f["severity"], 0), f["severity_score"]))
        codes = sorted({c for f in g for c in f["error_codes"]})
        incidents.append({"incident_id": f"INC-{n:02d}", "start": str(pd.Timestamp(g[0]["window_start"])),
                          "members": [f["id"] for f in g], "services": sorted({f["service"] for f in g}),
                          "sequence": sequence(g), "service_chain": list(dict.fromkeys(
                              f["service"] for f in sorted(g, key=lambda f: pd.Timestamp(f["window_start"])))),
                          "severity": lead["severity"], "error_codes": codes,
                          "signature": signature(lead["template"], codes, lead["service"])})
    return {"incidents": incidents, "recurring": recurring(incidents)}


def group_findings(findings: list[dict], gap_min: int = GROUP_GAP_MIN) -> list[list[dict]]:
    fs = sorted(findings, key=lambda f: pd.Timestamp(f["window_start"]))
    groups, end = [], None
    for f in fs:
        s, e = pd.Timestamp(f["window_start"]), pd.Timestamp(f["window_end"])
        e = min(e, s + pd.Timedelta(minutes=ACTIVE_MAX_MIN))  # a long-lived VM must not swallow later findings
        if groups and s <= end + pd.Timedelta(minutes=gap_min):
            groups[-1].append(f)
            end = max(end, e)
        else:
            groups.append([f])
            end = e
    return groups


def _build_log_index(logs: pd.DataFrame, need_vm: bool = True, need_svc: bool = True) -> dict:
    vm_m = logs["instance_id"].notna() if need_vm else pd.Series(False, index=logs.index)
    req_m = logs["request_id"].notna() if need_vm else pd.Series(False, index=logs.index)
    svc_s = logs["service"].astype(str) if need_svc else pd.Series(dtype=str)
    prob_m = logs["level"].astype(str).str.upper().isin(PROBLEM) if need_svc else pd.Series(False, index=logs.index)
    return {
        "by_vm": {k: g for k, g in logs[vm_m].groupby(logs.loc[vm_m, "instance_id"].astype(str), sort=False)} if need_vm and vm_m.any() else {},
        "by_req": {k: g for k, g in logs[req_m].groupby(logs.loc[req_m, "request_id"].astype(str), sort=False)} if need_vm and req_m.any() else {},
        "by_svc": {k: g for k, g in logs.groupby(svc_s, sort=False)} if need_svc else {},
        "by_svc_prob": {k: g for k, g in logs[prob_m].groupby(svc_s[prob_m], sort=False)} if need_svc and prob_m.any() else {},
    }


def related_events(group: list[dict], logs: pd.DataFrame, idx: dict | None = None) -> pd.DataFrame:
    parts = []
    empty = logs.iloc[0:0]
    for f in group:
        if f.get("entity_id"):
            eid = str(f["entity_id"])
            vm = idx["by_vm"].get(eid, empty) if idx is not None else logs[logs["instance_id"].astype(str) == eid]
            reqs = [r for r in vm["request_id"].dropna().unique() if REQ_VMS.get(r, 0) <= 1]  # skip shared background tasks
            if len(reqs):
                if idx is not None:
                    req_parts = [idx["by_req"][str(r)] for r in reqs if str(r) in idx["by_req"]]
                    via = pd.concat(req_parts) if req_parts else vm.iloc[0:0]
                else:
                    via = logs[logs["request_id"].isin(reqs)]
            else:
                via = vm.iloc[0:0]
            parts += [vm.assign(link_type="same VM"), via.assign(link_type="same request")]
        else:
            s, e = pd.Timestamp(f["window_start"]), pd.Timestamp(f["window_end"])
            svcs = set(str(f["service"]).split(", "))
            if idx is not None:
                p_parts = [idx["by_svc_prob"][sv] for sv in svcs if sv in idx["by_svc_prob"]]
                cand = pd.concat(p_parts) if p_parts else empty
                hit = cand[(cand["timestamp"] >= s) & (cand["timestamp"] < e)] if len(cand) else empty
                if hit.empty and "response_time" in logs:
                    w_parts = [idx["by_svc"][sv] for sv in svcs if sv in idx["by_svc"]]
                    wcand = pd.concat(w_parts) if w_parts else empty
                    w = wcand[(wcand["timestamp"] >= s) & (wcand["timestamp"] < e)] if len(wcand) else empty
                    hit = w.nlargest(10, "response_time") if len(w) and w["response_time"].notna().any() else w.head(0)
            else:
                m = (logs["timestamp"] >= s) & (logs["timestamp"] < e) & \
                    logs["level"].astype(str).str.upper().isin(PROBLEM)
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
    findings = [f for f in json.loads(fp.read_text(encoding="utf-8")).get("findings", []) if not f.get("is_benign_noise")]
    logs = load_df(state.get("logs_path", PATHS["logs"]))
    if not pd.api.types.is_datetime64_any_dtype(logs["timestamp"]):
        logs["timestamp"] = pd.to_datetime(logs["timestamp"], format="mixed", errors="coerce")
    for c in ("request_id", "instance_id"):
        if c not in logs:
            logs[c] = None

    global REQ_VMS
    REQ_VMS = logs.dropna(subset=["request_id"]).groupby("request_id")["instance_id"].nunique().to_dict()
    idx = _build_log_index(
        logs,
        need_vm=any(f.get("entity_id") for f in findings),
        need_svc=any(not f.get("entity_id") for f in findings),
    ) if len(findings) > 3 else None
    deps = observed_dependencies(logs)
    hosts_by = known_hosts(logs)
    incidents = []
    for n, g in enumerate(group_findings(findings), 1):
        ev = related_events(g, logs, idx=idx)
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
        codes = error_codes(prob["message"].tolist()) if len(prob) else []
        sig = signature(str(root.template) if (root is not None and len(prob)) else None, codes, lead["category"])
        first_by_service = (ev.groupby(ev["service"].astype(str))["timestamp"].min().sort_values()
                            if len(ev) else pd.Series(dtype="datetime64[ns]"))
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
            "category": lead["category"], "error_codes": codes, "signature": sig, "sequence": sequence(g),
            "immediate_action": lead.get("immediate_action"), "typical_recovery_min": lead.get("typical_recovery_min"),
            "immediate_action_safety": lead.get("immediate_action_safety"),
            "service_order": [{"service": k, "first_seen": str(v)[:23]} for k, v in first_by_service.items()],
            "context": enrich(ev, services, logs, hosts_by, deps),
            "impact": impact(g, ev),
            "timeline": timeline(ev)})
    incidents.sort(key=lambda i: (-SEV.get(i["severity"], 0), -i["severity_score"]))
    pairs = pairwise(findings, logs, idx=idx) if len(findings) <= 150 else []
    for inc in incidents:
        members = set(inc["findings"])
        inc["pair_scores"] = [p for p in pairs if p["from"] in members and p["to"] in members][:10]
    rec = recurring(incidents)
    for r in rec:
        r["label"] = r["signature"].split(": ", 1)[-1]
        r["recommended_action"] = next(i["recommended_action"] for i in incidents if i["incident_id"] in r["incidents"])
    summary = {"incidents": len(incidents), "cross_service": sum(i["cross_service"] for i in incidents),
               "findings_grouped": len(findings), "events_linked": sum(i["events_linked"] for i in incidents),
               "recurring_problems": len(rec),
               "error_codes": sorted({c for i in incidents for c in i["error_codes"]}),
               "observed_dependencies": deps[:10],
               "related_pairs": sum(p["related"] for p in pairs), "recurrence_pairs": sum(p["recurring"] for p in pairs)}
    OUT.write_text(json.dumps({"summary": summary, "rules": {"group_gap_minutes": GROUP_GAP_MIN,
                                                             "active_max_minutes": ACTIVE_MAX_MIN},
                               "pair_rules": {"weights": PAIR_WEIGHTS, "threshold": PAIR_THRESHOLD,
                                              "time_window_s": PAIR_TIME_WINDOW_S},
                               "pairs": pairs[:100], "recurring": rec, "incidents": incidents},
                              indent=2, default=str), encoding="utf-8")
    state["correlation_path"] = str(OUT)
    state["correlation_summary"] = summary
    print(f"  {summary}")
    return state


if __name__ == "__main__":
    run({})
