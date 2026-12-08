"""Advisor Agent: concrete recommended actions and clear "why" answers, grounded in evidence and verified.

Three parts:
  1. In the pipeline (run): a PRIORITISED ACTION LIST built only from the other agents' results:
       P1  recurring problems (Correlation Agent) and confirmed incidents (Incident Agent)
       P2  services predicted High risk (Prediction Agent) and High-severity findings
       P3  VMs whose early events predict a failure (Prediction Agent)
     Every recommendation has: the action, concrete checks, the NEXT BEST ACTION (a direct fix), WHY (facts with
     numbers and times), IMPACT (VMs, requests, services, error lines - measured), EXPECTED RECOVERY (median duration
     of similar incidents in the data, else the playbook's typical time, labelled as an estimate), evidence log
     lines, the ids it is based on, a confidence, and the result of the evidence check.
  2. On demand (answer): answers an engineer's question - "why did VM 544fd51c fail?", "what should I do about
     INC-05?", "which service is at risk?", "what keeps happening?", "how healthy is the system?".
       a. finds what the question is about (VM id, incident id, finding id, service name) and what is asked
          (why / what to do / risk / recurring / health)
       b. collects the matching facts from findings, correlation, predictions and the log report
       c. writes a grounded answer from those facts only (always available, works offline)
       d. optionally asks the LLM (Groq, then Gemini) to word it more naturally - every sentence of the LLM answer
          is checked by the Evidence Verification Agent; failing sentences are removed, and if too little is left
          the grounded answer is used.
  3. Agentic mode (agent_answer): the LLM itself decides which tools to call - get_overview, get_recommendations,
     get_vm, get_incident, get_service, get_recurring, get_risk, get_metric - over several steps if needed (e.g. look
     up a VM, then its incident). Its final answer is checked sentence by sentence against everything the tools
     returned; if too much is unsupported, the grounded answer is used. Without a tool-capable LLM it falls back to 2.
Labels are never used.

Reads   findings.json, correlation.json, predictions.json, log_analysis_report.json, validation.json
Writes  data/processed/advisor.json
Run alone:  python -m agents.advisor            (recommendations)
            python -m agents.advisor "why did VM 544fd51c fail?"
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

from agents.actions import safety
from agents.io_utils import PATHS, ROOT

PROC = Path(PATHS["logs"]).parent
OUT = PROC / "advisor.json"
PRIORITY = {"P1": "act now", "P2": "act today", "P3": "watch"}
SAMPLE_QUESTIONS = ["What should I fix first?", "Which service is at risk?", "What keeps happening?"]


def _j(name: str):
    p = PROC / name
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    except Exception:
        return None


def load_facts() -> dict:
    return {"findings": (_j("findings.json") or {}).get("findings", []),
            "correlation": _j("correlation.json") or {}, "predictions": _j("predictions.json") or {},
            "report": _j("log_analysis_report.json") or {}, "validation": _j("validation.json") or {}}


# ------------------------------------------------------------------ impact and expected recovery
def expected_recovery(category: str | None, incidents: list[dict], findings: dict, typical: int | None) -> dict:
    """Prefer the data: how long similar SERVICE-level incidents stayed abnormal before the metric was back to normal
    (a VM incident's duration is its lifecycle, not a recovery time, so it is not used); else the playbook's
    typical time, labelled as an estimate."""
    durs = [i["impact"]["duration_s"] for i in incidents
            if i.get("impact") and i.get("category") == category and not i.get("vms")
            and 0 < i["impact"]["duration_s"] < 6 * 3600]
    if len(durs) >= 2:
        med = sorted(durs)[len(durs) // 2]
        return {"minutes": round(med / 60, 1),
                "basis": f"median time {len(durs)} similar service incidents in this data stayed abnormal"}
    if typical:
        return {"minutes": typical, "basis": "typical time from the playbook (estimate, not measured)"}
    return {"minutes": None, "basis": "no estimate"}


def _impact_text(imp: dict | None) -> str:
    if not imp:
        return ""
    return (f"Impact: {imp['vms_affected']} VM(s), {imp['requests_affected']} request(s), services "
            f"{', '.join(imp['services_affected']) or '–'}, {imp['error_lines']} error and {imp['warning_lines']} "
            f"warning lines, lasted {imp['duration_s']} s.")


def structured(observed=None, correlated=None, possible=None, predicted=None) -> dict:
    """Keep what was SEEN, what was LINKED, what MIGHT explain it and what is FORECAST apart (Person 3's rule)."""
    corr = list(correlated or [])
    if corr:
        corr.append("Correlation does not prove causation.")
    return {"observed": list(observed or []), "correlated": corr, "possible_explanations": list(possible or []),
            "predicted": list(predicted or [])}


# ------------------------------------------------------------------ 1. prioritised recommendations
def recommendations(F: dict, limit: int = 12) -> list[dict]:
    recs: list[dict] = []
    findings = {f["finding_id"]: f for f in F["findings"]}
    incidents = {i["incident_id"]: i for i in F["correlation"].get("incidents", [])}
    used_findings: set = set()

    for r in F["correlation"].get("recurring", []):
        incs = [incidents[i] for i in r["incidents"] if i in incidents]
        fids = [f for i in incs for f in i["findings"]]
        used_findings.update(fids)
        lead = next((findings[f] for f in fids if f in findings), {})
        ev = [i["root_cause_candidate"]["message"] for i in incs if i.get("root_cause_candidate")][:3]
        recs.append({
            "priority": "P1" if r["worst_severity"] == "High" else "P2",
            "title": f"Recurring problem ({r['occurrences']}x): {r.get('label', r['signature'])[:90]}",
            "action": r.get("recommended_action") or lead.get("recommended_action", ""),
            "checks": lead.get("checks", []),
            "why": (f"The same problem was found in {r['occurrences']} incidents ({', '.join(r['incidents'])}) "
                    f"between {r['first_seen'][:19]} and {r['last_seen'][:19]}, starting in "
                    f"{', '.join(r.get('origin_services') or r['services'])}"
                    + (f", error codes {', '.join(r['error_codes'])}" if r.get("error_codes") else "") + "."),
            "immediate_action": lead.get("immediate_action"),
            "impact": {"incidents": len(incs), "vms_affected": sum(i.get("impact", {}).get("vms_affected", 0) for i in incs),
                       "requests_affected": sum(i.get("impact", {}).get("requests_affected", 0) for i in incs),
                       "error_lines": sum(i.get("impact", {}).get("error_lines", 0) for i in incs)},
            "expected_recovery": expected_recovery(lead.get("category"), list(incidents.values()), findings,
                                                   lead.get("typical_recovery_min")),
            "explanation": structured(
                observed=[f"The same problem was found in {r['occurrences']} incidents between {r['first_seen'][:19]} and "
                          f"{r['last_seen'][:19]}."] + ([f"Error codes: {', '.join(r['error_codes'])}."] if r.get("error_codes") else []),
                correlated=[f"All start in {', '.join(r.get('origin_services') or r['services'])}."],
                possible=[f"Possible explanation (not confirmed): the pattern matches '{lead.get('category')}' in the playbook."]
                if lead.get("category") else []),
            "evidence": ev, "based_on": r["incidents"] + fids[:6], "confidence": max(
                (findings[f]["confidence"] for f in fids if f in findings), default=0.5),
            "facts": {"recurring": r, "incidents": [{k: i.get(k) for k in ("incident_id", "start", "origin_service")}
                                                    for i in incs]}})

    for f in F["findings"]:
        if f["finding_id"] in used_findings or f.get("is_benign_noise"):
            continue
        if f["status"] == "confirmed incident" or f["severity"] == "High":
            inc = next((i for i in incidents.values() if f["finding_id"] in i["findings"]), None)
            why = f"{f['explanation']}"
            if inc and inc.get("service_chain"):
                why += f" Correlated as {inc['incident_id']}: {' -> '.join(inc['service_chain'])}, origin {inc['origin_service']}."
            recs.append({"priority": "P1" if f["status"] == "confirmed incident" else "P2",
                         "title": f["title"], "action": f["recommended_action"], "checks": f.get("checks", []),
                         "immediate_action": f.get("immediate_action"),
                         "impact": (inc or {}).get("impact"),
                         "expected_recovery": expected_recovery(f.get("category"), list(incidents.values()), findings,
                                                                f.get("typical_recovery_min")),
                         "explanation": structured(
                             observed=[f"{f['facts'].get('reason', '')}." if f.get("facts") else f["explanation"]],
                             correlated=[f"Correlated as {inc['incident_id']}: {' -> '.join(inc['service_chain'])}, origin "
                                         f"{inc['origin_service']}."] if inc and inc.get("service_chain") else [],
                             possible=([f"Root-cause candidate (not proven): {inc['root_cause_candidate']['message'][:160]}"]
                                       if inc and inc.get("root_cause_candidate") and inc.get("root_is_problem_line") else [])
                             + [f"Possible explanation (not confirmed): the pattern matches '{f.get('category')}' in the playbook."],
                             predicted=[f"{p['risk']} failure risk from its early events ({p['risk_pct']}/100) – an estimate, "
                                        f"not a certain failure."
                                        for p in F["predictions"].get("entities", []) if p["entity_id"] == f.get("entity_id")][:1]),
                         "why": why, "evidence": f.get("evidence", [])[:3],
                         "based_on": [f["finding_id"]] + ([inc["incident_id"]] if inc else []),
                         "confidence": f["confidence"], "facts": f.get("facts", {}) | (
                             {"incident": {k: inc.get(k) for k in ("incident_id", "service_chain", "origin_service")}}
                             if inc else {})})

    for s in F["predictions"].get("service_risk", []):
        if s["risk"] == "High":
            recs.append({"priority": "P2", "title": f"{s['service']} is at high risk for the next period",
                         "action": f"Prioritise {s['service']}: work through its open findings and watch the signals "
                                   f"listed under 'why' until they return to normal.",
                         "checks": s["why"], "why": f"Risk points {s['points']}/100: " + "; ".join(s["why"]) + ".",
                         "explanation": structured(
                             observed=[w for w in s["why"] if not w.startswith("forecast")],
                             predicted=[f"{s['risk']} risk for the next period ({s['points']}/100 points) – an estimate."]
                             + [w + " (forecast)" for w in s["why"] if w.startswith("forecast")]),
                         "immediate_action": None, "impact": None,
                         "expected_recovery": {"minutes": None, "basis": "depends on the findings above"},
                         "evidence": [], "based_on": [s["service"]], "confidence": round(min(0.9, 0.4 + s["points"] / 200), 2),
                         "facts": s})

    for e in [e for e in F["predictions"].get("entities", []) if e["risk"] == "High" and not e.get("in_training")][:5]:
        recs.append({"priority": "P3", "title": f"VM {e['entity_id']} is likely to fail",
                     "action": "Inspect this VM now: compare its first events with a normal VM, check the hypervisor and "
                               "image download on its compute node, and be ready to rebuild it.",
                     "checks": ["vm_state / task_state of the VM", "load and disk I/O of its compute node"],
                     "explanation": structured(
                         observed=[f"Its first {e['early_events']} events: {e['reason']}."],
                         predicted=[f"High failure risk ({e['risk_pct']}/100) at {e['predicted_at'][:19]} – an estimate, not "
                                    f"a certain failure."]),
                     "immediate_action": "Rebuild the VM or move it to another host before it fails.",
                     "impact": {"vms_affected": 1}, "expected_recovery": {"minutes": 10, "basis":
                                                                         "typical time from the playbook (estimate, not measured)"},
                     "why": (f"Predicted High risk ({e['risk_pct']}/100) at {e['predicted_at'][:19]} from its first "
                             f"{e['early_events']} events, {e['lead_time_s']} s before its last event: {e['reason']}."),
                     "evidence": [], "based_on": [e["entity_id"]], "confidence": round(min(0.9, 0.5 + e["risk_pct"] / 250), 2),
                     "facts": e})

    for r in recs:  # approval, caution and expected benefit of the next best action (agents/actions.py)
        cat = (r.get("facts") or {}).get("category") if isinstance(r.get("facts"), dict) else None
        cat = cat or next((f.get("category") for f in F["findings"] if f.get("finding_id") in r.get("based_on", [])), None)
        r.update(safety(r.get("immediate_action"), cat))
    order = {"P1": 0, "P2": 1, "P3": 2}
    recs.sort(key=lambda r: (order[r["priority"]], -r["confidence"]))
    for n, r in enumerate(recs[:limit], 1):
        r["id"] = f"R-{n:02d}"
        r["urgency"] = PRIORITY[r["priority"]]
    return recs[:limit]


# ------------------------------------------------------------------ 2. question answering
INTENTS = [("why", r"\bwhy\b|cause|root|reason|explain|what happened|fail"),
           ("action", r"what (should|to|can)|\bdo\b|fix|recommend|action|next step|resolve|first"),
           ("risk", r"risk|predict|likely|will .*fail|next|forecast|at risk"),
           ("recurring", r"recurr|again|repeat|keeps|same problem|pattern"),
           ("health", r"health|status|overview|summary|how (is|are)|overall"),
           ("hosts", r"\bhosts?\b|\bnodes?\b|machine|server|where"),
           ("evidence", r"evidence|support|proof|prove|based on|why do you think")]
# a metric word anywhere ("why is CPU high?") adds the "metric" intent, see understand()


# metric words in a question -> (resource metric in predictions.resources, words to match forecasts / findings)
METRIC_WORDS = {
    "cpu": (r"\bcpu|vcpu|processor", "vcpu_used_pct", ["vCPU"]),
    "memory": (r"memory|\bram\b|\boom\b", "memory_used_pct", ["memory"]),
    "disk": (r"\bdisk|storage|space", "disk_used_pct", ["disk"]),
    "latency": (r"latency|response time|slow|p95", None, ["response time", "operation duration"]),
    "errors": (r"\berror", None, ["error", "warning + error"]),
    "warnings": (r"warning", None, ["warning"]),
    "volume": (r"volume|traffic|load|requests", None, ["log volume"]),
}


def understand(q: str, F: dict) -> dict:
    ql = q.lower()
    intents = [n for n, rx in INTENTS if re.search(rx, ql)] or ["health"]
    inc = re.findall(r"inc-?\s?0*(\d+)", ql)
    fid = re.findall(r"\bf-?\s?0*(\d+)\b", ql)
    ids = {e["entity_id"] for e in F["predictions"].get("entities", [])} | \
          {f["entity_id"] for f in F["findings"] if f.get("entity_id")}
    vm = [i for tok in re.findall(r"[0-9a-f]{6,}(?:-[0-9a-f-]+)?", ql) for i in ids if i.startswith(tok)]
    services = {s["service"] for s in F["predictions"].get("service_risk", [])} | \
               {s for f in F["findings"] for s in str(f["service"]).split(", ")}
    svc = [s for s in services if s.lower() in ql]
    metrics = [m for m, (rx, _, _) in METRIC_WORDS.items() if re.search(rx, ql)]
    if metrics and "health" in intents and len(intents) == 1:
        intents = ["metric"]
    elif metrics:
        intents.append("metric")
    return {"intents": intents, "incidents": [f"INC-{int(n):02d}" for n in inc], "findings": [f"F-{int(n):02d}" for n in fid],
            "vms": sorted(set(vm)), "services": sorted(svc), "metrics": metrics}


def metric_facts(name: str, F: dict, service: str | None = None) -> dict:
    """Everything the agents know about one metric: resource level, forecast, baseline, related findings."""
    if name not in METRIC_WORDS:
        return {"metric": name, "note": "unknown metric; try cpu, memory, disk, latency, errors, warnings or volume"}
    _, res_key, words = METRIC_WORDS[name]
    pr = F["predictions"]
    out = {"metric": name}
    if res_key:
        out["resources"] = [r for r in pr.get("resources", []) if r.get("metric") == res_key
                            and (not service or r.get("service") == service)]
    out["forecasts"] = [f for f in pr.get("forecasts", []) if any(w.lower() in f.get("label", "").lower() for w in words)
                        and (not service or f.get("service") == service)][:6]
    out["findings"] = [{k: f.get(k) for k in ("finding_id", "title", "severity", "status", "window_start", "recommended_action")}
                       for f in F["findings"] if any(w.lower() in (f.get("explanation", "") + " ".join(f.get("detectors", []))).lower()
                                                     for w in words) and not f.get("is_benign_noise")][:4]
    base = (F["report"].get("baseline") or {})
    if name == "latency" and F.get("summary_baseline"):
        out["normal_baseline"] = F["summary_baseline"]
    if not out.get("resources") and not out["forecasts"] and not out["findings"]:
        out["note"] = f"No {name} data or {name}-related finding in these logs."
    return out


def hosts_facts(F: dict) -> list[dict]:
    """Which hosts are affected: from the incidents' context and the hosts' resource reports."""
    by: dict = {}
    for i in F["correlation"].get("incidents", []):
        ctx = i.get("context") or {}
        for h in ctx.get("hosts", []):
            if h == "not in logs":
                continue
            d = by.setdefault(h, {"host": h, "incidents": [], "basis": ctx.get("hosts_basis", ""), "resources": []})
            d["incidents"].append(i["incident_id"])
    for r in F["predictions"].get("resources", []):
        if r.get("host"):
            d = by.setdefault(r["host"], {"host": r["host"], "incidents": [], "basis": "resource reports", "resources": []})
            d["resources"].append(f"{r['label']} {r['latest_pct']}% ({r['status']}, {r['source']} run)")
    return list(by.values()) or [{"host": "not in logs", "incidents": [], "basis": "no host names in these logs",
                                  "resources": []}]


def evidence_facts(scope: dict, F: dict) -> list[dict]:
    """What supports a prediction: the early-event features, the finding's evidence lines, the incident timeline."""
    vms = scope["vms"] or [e["entity_id"] for e in F["predictions"].get("entities", [])
                           if e["risk"] == "High" and not e.get("in_training")][:1]
    out = []
    for vm in vms:
        p = next((e for e in F["predictions"].get("entities", []) if e["entity_id"] == vm), None)
        f = next((x for x in F["findings"] if x.get("entity_id") == vm), None)
        i = next((x for x in F["correlation"].get("incidents", []) if vm in x.get("vms", [])), None)
        out.append({"vm": vm, "prediction": p and {k: p[k] for k in ("risk", "risk_pct", "reason", "predicted_at",
                                                                       "early_events", "lead_time_s")},
                    "finding_evidence": (f or {}).get("evidence", [])[:3],
                    "timeline": [f"{t['time'][:19]} {t['service']} {t['level']}: {t['message'][:140]}"
                                 for t in (i or {}).get("timeline", [])[:5]]})
    for svc in scope["services"]:
        r = next((x for x in F["predictions"].get("service_risk", []) if x["service"] == svc), None)
        if r:
            out.append({"service": svc, "risk": r["risk"], "points": r["points"], "signals": r["why"]})
    return out


def gather(scope: dict, F: dict) -> dict:
    facts: dict = {}
    incidents = F["correlation"].get("incidents", [])
    for vm in scope["vms"]:
        facts.setdefault("vms", []).append({
            "vm": vm,
            "finding": next(({k: f.get(k) for k in ("finding_id", "title", "severity", "severity_score", "status",
                                                    "confidence", "explanation", "recommended_action", "checks", "evidence",
                                                    "immediate_action", "typical_recovery_min")}
                             for f in F["findings"] if f.get("entity_id") == vm), None),
            "prediction": next((e for e in F["predictions"].get("entities", []) if e["entity_id"] == vm), None),
            "incident": next(({k: i.get(k) for k in ("incident_id", "service_chain", "origin_service",
                                                     "root_cause_candidate", "root_is_problem_line", "recommended_action",
                                                     "impact")}
                              for i in incidents if vm in i.get("vms", [])), None)})
    for iid in scope["incidents"]:
        i = next((x for x in incidents if x["incident_id"] == iid), None)
        if i:
            facts.setdefault("incidents", []).append({k: v for k, v in i.items() if k != "timeline"} |
                                                     {"timeline": i.get("timeline", [])[:8]})
    for fid in scope["findings"]:
        f = next((x for x in F["findings"] if x["finding_id"] == fid), None)
        if f:
            facts.setdefault("findings", []).append({k: v for k, v in f.items() if k != "facts"})
    for s in scope["services"]:
        facts.setdefault("services", []).append({
            "risk": next((r for r in F["predictions"].get("service_risk", []) if r["service"] == s), None),
            "status": next((r for r in F["report"].get("services", []) if r["service"] == s), None),
            "top_findings": [{k: f.get(k) for k in ("finding_id", "title", "severity", "status", "recommended_action")}
                             for f in F["findings"] if s in str(f["service"]) and not f.get("is_benign_noise")][:3]})
    if "hosts" in scope["intents"]:
        facts["hosts"] = hosts_facts(F)
    if "evidence" in scope["intents"]:
        facts["evidence_for"] = evidence_facts(scope, F)
    for m in scope.get("metrics", []):
        facts.setdefault("metrics", []).append(metric_facts(m, F, scope["services"][0] if scope["services"] else None))
    if not any(scope[k] for k in ("vms", "incidents", "findings", "services", "metrics")) and \
            not {"hosts", "evidence"} & set(scope["intents"]):
        if "risk" in scope["intents"]:
            facts["service_risk"] = F["predictions"].get("service_risk", [])
            facts["high_risk_vms"] = [e for e in F["predictions"].get("entities", []) if e["risk"] == "High"
                                      and not e.get("in_training")][:5]
        if "recurring" in scope["intents"]:
            facts["recurring"] = F["correlation"].get("recurring", [])
        if "action" in scope["intents"] or "why" in scope["intents"]:
            facts["recommendations"] = [{k: r.get(k) for k in ("id", "priority", "title", "action", "why",
                                                               "immediate_action", "expected_recovery")}
                                        for r in recommendations(F, 5)]
        if "health" in scope["intents"] or not facts:
            facts["health"] = {k: F["report"].get(k) for k in ("health", "headline", "findings")}
            v = (F["validation"] or {}).get("entity_level")
            if v:
                facts["validation"] = {k: v.get(k) for k in ("true_positives", "labelled_failures", "false_positives",
                                                             "precision", "recall", "f1")}
    return facts


def grounded_answer(scope: dict, facts: dict) -> str:
    """Answer written only from the facts (no LLM)."""
    out = []
    for v in facts.get("vms", []):
        out.append(f"**VM {v['vm']}**")
        f, p, i = v["finding"], v["prediction"], v["incident"]
        if f:
            out.append(f"- **Observed:** {f['explanation']}")
        if p:
            out.append(f"- **Predicted (estimate, not certain):** {p['risk']} risk ({p['risk_pct']}/100) from its first "
                       f"{p['early_events']} events at {p['predicted_at'][:19]}, {p['lead_time_s']} s before its last event – "
                       f"{p['reason']}.")
        if i:
            rc = i.get("root_cause_candidate") or {}
            first = "root-cause candidate (not proven)" if i.get("root_is_problem_line") else \
                "first related event (no warning or error line)"
            out.append(f"- **Correlated (does not prove cause):** {i['incident_id']}: {' -> '.join(i['service_chain'])}; "
                       f"origin {i['origin_service']}"
                       + (f"; {first} at {rc.get('time', '')[:19]}: {rc.get('message', '')[:160]}" if rc else "") + ".")
        if f and f.get("title"):
            cat = f["title"].split(" – ")[0]
            out.append(f"- **Possible explanation (not confirmed):** the pattern matches '{cat}' in the playbook.")
        act = (f or {}).get("recommended_action") or (i or {}).get("recommended_action")
        if act:
            out.append(f"- What to do: {act}")
        if (f or {}).get("immediate_action"):
            sf = safety(f["immediate_action"])
            out.append(f"- Next best action{' ⚠ needs human approval' if sf['requires_human_approval'] else ''}: "
                       f"{f['immediate_action']}" + (f" Caution: {sf['caution']}" if sf["caution"] else ""))
        if (i or {}).get("impact"):
            out.append(f"- {_impact_text(i['impact'])}")
        if f and f.get("checks"):
            out.append("- Check: " + "; ".join(f["checks"]))
        if not (f or p or i):
            out.append("- No finding, prediction or incident mentions this VM.")
    for i in facts.get("incidents", []):
        rc = i.get("root_cause_candidate") or {}
        rc_label = "Root-cause candidate" if i.get("root_is_problem_line", True) else "First related event (no warning or error line)"
        out += [f"**{i['incident_id']} – {i['title']}** ({i['severity']}, {i['status']})",
                f"- Chain: {' -> '.join(i['service_chain'])}; origin {i['origin_service']}; "
                f"{i['requests_linked']} requests and {i['events_linked']} events linked.",
                f"- {rc_label}{' (not proven)' if i.get('root_is_problem_line', True) else ''} at {rc.get('time', '')[:19]} "
                f"on {rc.get('service', '')}: {rc.get('message', '')[:200]}",
                "- Correlation does not prove causation.",
                f"- What to do: {i['recommended_action']}"]
        if i.get("immediate_action"):
            sf = safety(i["immediate_action"])
            out.append(f"- Next best action{' ⚠ needs human approval' if sf['requires_human_approval'] else ''}: "
                       f"{i['immediate_action']}" + (f" Caution: {sf['caution']}" if sf["caution"] else "")
                       + (f" (typically about {i['typical_recovery_min']} min – playbook estimate)"
                          if i.get("typical_recovery_min") else ""))
        if i.get("impact"):
            out.append(f"- {_impact_text(i['impact'])}")
        ctx = i.get("context") or {}
        if ctx.get("hosts"):
            out.append(f"- Context: hosts {', '.join(ctx['hosts'])} ({ctx.get('hosts_basis', '')}); environment "
                       f"{', '.join(ctx.get('environment', []))}; version {', '.join(ctx.get('version', []))}.")
    for f in facts.get("findings", []):
        out += [f"**{f['finding_id']} – {f['title']}**", f"- Why: {f['explanation']}",
                f"- What to do: {f['recommended_action']}"]
    for s in facts.get("services", []):
        r, st = s["risk"] or {}, s["status"] or {}
        out.append(f"**{(r or st).get('service', '')}**: status {st.get('status', '?')}, predicted risk {r.get('risk', '?')}"
                   + (f" ({r.get('points')}/100) – " + "; ".join(r.get("why", [])) if r else "") + ".")
        for f in s["top_findings"]:
            out.append(f"- {f['finding_id']} {f['title']} ({f['severity']}, {f['status']}): {f['recommended_action']}")
    for h in facts.get("hosts", []):
        out.append(f"- **Host {h['host']}** ({h['basis']})"
                   + (f": incidents {', '.join(h['incidents'][:8])}" if h["incidents"] else "")
                   + (f"; {'; '.join(h['resources'][:3])}" if h["resources"] else "") + ".")
    for e in facts.get("evidence_for", []):
        if e.get("vm"):
            p = e.get("prediction") or {}
            out.append(f"**Evidence for VM {e['vm']}**")
            if p:
                out.append(f"- **Predicted (estimate):** {p['risk']} risk ({p['risk_pct']}/100) at {str(p['predicted_at'])[:19]}, "
                           f"from its first {p['early_events']} events.")
                out.append(f"- **Observed in those events:** {p['reason']}.")
            out += [f"- Log line: `{x[:180]}`" for x in e.get("finding_evidence", [])]
            out += [f"- Timeline: `{x}`" for x in e.get("timeline", [])[:3]]
        elif e.get("service"):
            out.append(f"- **{e['service']}**: {e['risk']} risk ({e['points']}/100) because " + "; ".join(e["signals"]) + ".")
    for m in facts.get("metrics", []):
        out.append(f"**{m['metric'].capitalize()}**")
        for r in m.get("resources", []):
            out.append(f"- {r['label']} on {r['host']} ({r['source']} run): {r['latest_pct']}% now, peak {r['peak_pct']}% – {r['status']}.")
        for f in m.get("forecasts", []):
            if f.get("status") in ("above threshold now", "will cross within horizon", "rising, not within horizon"):
                eta = f" (about {f['eta_hours']} h)" if f.get("eta_hours") else ""
                out.append(f"- {f['service']} {f['label']} ({f['source']} run): {f['current']} vs threshold {f['threshold']} – {f['status']}{eta}.")
        for f in m.get("findings", []):
            out.append(f"- Related finding {f['finding_id']} ({f['severity']}, {f['status']}) at {str(f['window_start'])[:19]}: "
                       f"{f['title']}. {f['recommended_action']}")
        if m.get("note"):
            out.append(f"- {m['note']}")
        bad_res = [r for r in m.get("resources", []) if r.get("status") != "ok"]
        bad_fc = [f for f in m.get("forecasts", []) if f.get("status") in ("above threshold now", "will cross within horizon")]
        if not m.get("note") and not bad_res and not bad_fc and not m.get("findings"):
            out.append(f"- Conclusion: {m['metric']} is not high in these logs – it is within its normal range.")
        elif bad_res or bad_fc:
            out.append(f"- Conclusion: {m['metric']} is above its threshold in {len(bad_res) + len(bad_fc)} place(s) listed above.")
    for r in facts.get("service_risk", []):
        out.append(f"- **{r['service']}**: {r['risk']} risk ({r['points']}/100) – " + "; ".join(r["why"]) + ".")
    for e in facts.get("high_risk_vms", []):
        out.append(f"- VM {e['entity_id']}: High risk ({e['risk_pct']}/100) – {e['reason']}.")
    for r in facts.get("recurring", []):
        out.append(f"- **{r['occurrences']}x** {r.get('label', r['signature'])[:120]} – incidents {', '.join(r['incidents'])}, "
                   f"{r['first_seen'][:19]} to {r['last_seen'][:19]}, origin {', '.join(r.get('origin_services') or r['services'])}.")
    for r in facts.get("recommendations", []):
        er = r.get("expected_recovery") or {}
        sf = safety(r.get("immediate_action"))
        out.append(f"- **{r['id']} ({r['priority']})** {r['title']}: {r['action']}"
                   + (f" Next best action{' (⚠ needs human approval)' if sf['requires_human_approval'] else ''}: "
                      f"{r['immediate_action']}" if r.get("immediate_action") else "")
                   + f" Why: {r['why']}"
                   + (f" Expected recovery: about {er['minutes']} min ({er['basis']})." if er.get("minutes") else ""))
    if facts.get("health"):
        h = facts["health"]
        out.append(f"**System health: {h.get('health')}** – {h.get('headline')}")
        out += [f"- {x}" for x in (h.get("findings") or [])[:4]]
    if facts.get("validation"):
        v = facts["validation"]
        out.append(f"- Detection check: {v['true_positives']} of {v['labelled_failures']} labelled failures caught, "
                   f"{v['false_positives']} false alarm(s), precision {v['precision']}, recall {v['recall']}, F1 {v['f1']}.")
    return "\n".join(out) or "I found no results for this question. Try a VM id, an incident id (INC-05), a service name, or ask what to fix first."


ADVISOR_PROMPT = """You are an SRE advisor. Answer the engineer's question in at most 120 words, in Markdown bullets,
using ONLY the facts below. Give the reason (why) and the concrete next action. Keep every number, id and timestamp
exactly as written in the facts; do not add any number, time, service or claim that is not in the facts. If the facts
do not answer the question, say so.

Question: {q}

Facts (JSON):
{facts}

A correct answer written only from the facts (you may reword and shorten it):
{draft}
"""


def _llm(prompt: str) -> tuple[str | None, str | None, list[str]]:
    errors = []
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    from agents.insights import _gemini, _groq
    for name, fn in [("groq", _groq), ("gemini", _gemini)]:
        try:
            return fn(prompt), name, errors
        except Exception as e:  # noqa: BLE001
            errors.append(f"{name}: {type(e).__name__}: {str(e)[:100]}")
    return None, None, errors


def answer(question: str, use_llm: bool = True, F: dict | None = None, llm=None) -> dict:
    """Answer one question. `llm` can be injected (tests); it must return text for a prompt."""
    F = F or load_facts()
    scope = understand(question, F)
    facts = gather(scope, F)
    draft = grounded_answer(scope, facts)
    result = {"question": question, "scope": scope, "answer": draft, "engine": "grounded (no LLM)",
              "removed": [], "llm_errors": [], "facts": facts}
    if not use_llm or not facts:
        return result
    prompt = ADVISOR_PROMPT.format(q=question, facts=json.dumps(facts, default=str)[:9000], draft=draft)
    if llm is not None:
        text, engine, errors = llm(prompt), "test-llm", []
    else:
        text, engine, errors = _llm(prompt)
    result["llm_errors"] = errors
    if not text:
        return result
    from agents.verify import filter_text
    clean, removed = filter_text(text, facts)
    kept = len(re.findall(r"[.!?](\s|$)", clean))
    if removed and kept < max(1, len(removed)):  # too much was invented: keep the grounded answer
        result.update(engine=f"grounded ({engine} answer rejected by the evidence check)", removed=removed)
        return result
    result.update(answer=clean, engine=f"{engine} (verified)", removed=removed)
    return result


# ------------------------------------------------------------------ 3. agentic mode: the LLM chooses the tools
def _tool_overview(F, **_):
    return gather({"intents": ["health"], "incidents": [], "findings": [], "vms": [], "services": [], "metrics": []}, F)


def _tool_recommendations(F, limit: int = 5, **_):
    return {"recommendations": [{k: r.get(k) for k in ("id", "priority", "title", "action", "immediate_action", "why",
                                                       "impact", "expected_recovery", "confidence")}
                                for r in recommendations(F, int(limit or 5))]}


def _tool_vm(F, vm_id: str = "", **_):
    scope = understand(str(vm_id), F)
    return gather({**scope, "intents": ["why"]}, F) if scope["vms"] else {"note": f"No VM matching '{vm_id}'."}


def _tool_incident(F, incident_id: str = "", **_):
    n = re.findall(r"\d+", str(incident_id))
    iid = f"INC-{int(n[0]):02d}" if n else str(incident_id)
    f = gather({"intents": ["why"], "incidents": [iid], "findings": [], "vms": [], "services": [], "metrics": []}, F)
    return f or {"note": f"No incident {iid}."}


def _tool_service(F, service: str = "", **_):
    return gather({"intents": ["risk"], "incidents": [], "findings": [], "vms": [], "services": [str(service)], "metrics": []}, F)


def _tool_recurring(F, **_):
    return {"recurring": F["correlation"].get("recurring", [])}


def _tool_risk(F, **_):
    return {"service_risk": F["predictions"].get("service_risk", []),
            "high_risk_vms": [e for e in F["predictions"].get("entities", []) if e["risk"] == "High"
                              and not e.get("in_training")][:5],
            "prediction_check": F["predictions"].get("validation")}


def _tool_metric(F, metric: str = "", service: str = "", **_):
    m = next((k for k, (rx, _, _) in METRIC_WORDS.items() if re.search(rx, str(metric).lower()) or k == str(metric).lower()),
             str(metric).lower())
    return metric_facts(m, F, service or None)


def _tool_hosts(F, **_):
    return {"hosts": hosts_facts(F)}


def _tool_evidence(F, vm_id: str = "", service: str = "", **_):
    scope = understand(f"{vm_id} {service}", F)
    return {"evidence_for": evidence_facts(scope, F)}


TOOLS = {
    "get_hosts": (_tool_hosts, "Which hosts are affected: incidents per host and their resource use.", {}),
    "get_evidence": (_tool_evidence, "The evidence behind a prediction: early-event features, log lines, timeline.",
                     {"vm_id": {"type": "string"}, "service": {"type": "string"}}),
    "get_overview": (_tool_overview, "System health, headline, key findings and detection accuracy.", {}),
    "get_recommendations": (_tool_recommendations, "Prioritised actions (P1 act now, P2 today, P3 watch) with why, "
                            "next best action, impact and expected recovery.", {"limit": {"type": "integer"}}),
    "get_vm": (_tool_vm, "Everything about one VM: finding, early-failure prediction, correlated incident, action.",
               {"vm_id": {"type": "string", "description": "VM id or its first 6+ characters"}}),
    "get_incident": (_tool_incident, "One correlated incident: service chain, origin, root-cause line, impact, context, "
                     "action.", {"incident_id": {"type": "string", "description": "e.g. INC-05"}}),
    "get_service": (_tool_service, "Status, predicted risk and top findings of one service.",
                    {"service": {"type": "string", "description": "e.g. nova-compute"}}),
    "get_recurring": (_tool_recurring, "Problems that keep happening (same root-cause event or error codes).", {}),
    "get_risk": (_tool_risk, "Predicted risk per service and the VMs most likely to fail.", {}),
    "get_metric": (_tool_metric, "One metric: resource use, forecast vs threshold, related findings.",
                   {"metric": {"type": "string", "description": "cpu, memory, disk, latency, errors, warnings or volume"},
                    "service": {"type": "string"}}),
}
REQUIRED = {"get_vm": ["vm_id"], "get_incident": ["incident_id"], "get_service": ["service"], "get_metric": ["metric"]}
TOOL_SPECS = [{"type": "function", "function": {
    "name": n, "description": d,
    "parameters": {"type": "object", "properties": props, "required": REQUIRED.get(n, [])}}}
    for n, (_, d, props) in TOOLS.items()]

AGENT_SYSTEM = """You are LogPulse's SRE advisor. Use the tools to look up facts about the system before answering;
keep what was observed, what is correlated (correlation does not prove cause), possible explanations (not confirmed)
and predictions (estimates) clearly apart; say when an action needs human approval;
call as many tools as you need (for example get_vm and then get_incident). Answer in at most 150 words, as Markdown
bullets: what happened / why, and the concrete next action. Use ONLY facts returned by the tools; copy numbers, ids and
timestamps exactly. If the tools do not answer the question, say so."""


def _groq_client():
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    from groq import Groq
    return Groq(api_key=os.environ["GROQ_API_KEY"])


def agent_answer(question: str, F: dict | None = None, client=None, max_steps: int = 5) -> dict:
    """Agentic answer: the LLM decides which tools to call (several steps if needed); the final text is checked
    sentence by sentence against everything the tools returned. Falls back to answer() if no tool-capable LLM."""
    F = F or load_facts()
    try:
        client = client or _groq_client()
    except Exception as e:  # noqa: BLE001  no key / no package / offline
        r = answer(question, F=F)
        r["llm_errors"] = [f"agent mode unavailable: {type(e).__name__}: {str(e)[:100]}"] + r.get("llm_errors", [])
        return r
    from agents.insights import GROQ_MODEL
    from agents.verify import filter_text

    messages = [{"role": "system", "content": AGENT_SYSTEM}, {"role": "user", "content": question}]
    facts: dict = {}
    calls: list = []
    text = None
    try:
        for _ in range(max_steps):
            resp = client.chat.completions.create(model=GROQ_MODEL, messages=messages, tools=TOOL_SPECS,
                                                  tool_choice="auto", temperature=0.1)
            msg = resp.choices[0].message
            tcs = getattr(msg, "tool_calls", None) or []
            if not tcs:
                text = msg.content
                break
            messages.append({"role": "assistant", "content": msg.content or "",
                             "tool_calls": [{"id": t.id, "type": "function",
                                             "function": {"name": t.function.name, "arguments": t.function.arguments or "{}"}}
                                            for t in tcs]})
            for t in tcs:
                name = t.function.name
                try:
                    args = json.loads(t.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                fn = TOOLS.get(name, (None,))[0]
                result = fn(F, **args) if fn else {"error": f"unknown tool {name}"}
                facts[f"{name}({json.dumps(args, sort_keys=True)})"] = result
                calls.append({"tool": name, "args": args, "returned": list(result.keys())[:6] if isinstance(result, dict) else []})
                messages.append({"role": "tool", "tool_call_id": t.id, "content": json.dumps(result, default=str)[:7000]})
    except Exception as e:  # noqa: BLE001  API error mid-way: fall back
        r = answer(question, F=F)
        r["llm_errors"] = [f"agent mode failed: {type(e).__name__}: {str(e)[:100]}"] + r.get("llm_errors", [])
        r["tool_calls"] = calls
        return r
    if not text or not facts:
        r = answer(question, use_llm=False, F=F)
        r.update(engine="grounded (the agent called no tools)" if not facts else "grounded (the agent gave no answer)",
                 tool_calls=calls)
        return r
    clean, removed = filter_text(text, facts)
    kept = len(re.findall(r"[.!?](\s|$)", clean))
    if removed and kept < max(1, len(removed)):
        r = answer(question, use_llm=False, F=F)
        r.update(engine="grounded (agent answer rejected by the evidence check)", removed=removed, tool_calls=calls)
        return r
    return {"question": question, "answer": clean, "engine": f"agent: LLM chose {len(calls)} tool call(s), verified",
            "removed": removed, "tool_calls": calls, "facts": facts, "llm_errors": [], "scope": {}}


# ------------------------------------------------------------------ pipeline node
def run(state: dict | None = None) -> dict:
    state = dict(state or {})
    if not (PROC / "findings.json").exists():
        raise FileNotFoundError("findings.json not found – run the Incident Agent first.")
    F = load_facts()
    recs = recommendations(F)
    samples = [{"question": q, "answer": answer(q, use_llm=False, F=F)["answer"]} for q in SAMPLE_QUESTIONS]
    out = {"recommendations": recs, "sample_answers": samples,
           "summary": {"recommendations": len(recs), "p1": sum(r["priority"] == "P1" for r in recs),
                       "p2": sum(r["priority"] == "P2" for r in recs), "p3": sum(r["priority"] == "P3" for r in recs)}}
    OUT.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    state["advisor_path"] = str(OUT)
    state["advisor_summary"] = out["summary"]
    print(f"  {out['summary']}")
    return state


if __name__ == "__main__":
    if len(sys.argv) > 1:
        q = " ".join(sys.argv[1:])
        mode = os.environ.get("ADVISOR_MODE", "agent")
        r = agent_answer(q) if mode == "agent" and os.environ.get("ADVISOR_LLM", "on") != "off" else \
            answer(q, use_llm=os.environ.get("ADVISOR_LLM", "on") != "off")
        print(f"[{r['engine']}]\n{r['answer']}")
        for c in r.get("tool_calls", []):
            print(f"  tool: {c['tool']}({c['args']})")
        if r["removed"]:
            print(f"\n(evidence check removed {len(r['removed'])} sentence(s))")
    else:
        run({})
