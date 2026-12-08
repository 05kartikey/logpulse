"""Advisor Agent: concrete recommended actions and clear "why" answers, grounded in evidence and verified.

Two parts:
  1. In the pipeline (run): a PRIORITISED ACTION LIST built only from the other agents' results:
       P1  recurring problems (Correlation Agent) and confirmed incidents (Incident Agent)
       P2  services predicted High risk (Prediction Agent) and High-severity findings
       P3  VMs whose early events predict a failure (Prediction Agent)
     Every recommendation has: the action, concrete checks, WHY (facts with numbers and times), evidence log lines,
     the ids it is based on, a confidence, and the result of the evidence check.
  2. On demand (answer): answers an engineer's question - "why did VM 544fd51c fail?", "what should I do about
     INC-05?", "which service is at risk?", "what keeps happening?", "how healthy is the system?".
       a. finds what the question is about (VM id, incident id, finding id, service name) and what is asked
          (why / what to do / risk / recurring / health)
       b. collects the matching facts from findings, correlation, predictions and the log report
       c. writes a grounded answer from those facts only (always available, works offline)
       d. optionally asks the LLM (Groq, then Gemini) to word it more naturally - every sentence of the LLM answer
          is checked by the Evidence Verification Agent; failing sentences are removed, and if too little is left
          the grounded answer is used.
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

from agents.io_utils import PATHS, ROOT

PROC = Path(PATHS["logs"]).parent
OUT = PROC / "advisor.json"
PRIORITY = {"P1": "act now", "P2": "act today", "P3": "watch"}
SAMPLE_QUESTIONS = ["What should I fix first?", "Which service is at risk?", "What keeps happening?"]


def _j(name: str):
    p = PROC / name
    try:
        return json.loads(p.read_text()) if p.exists() else None
    except Exception:
        return None


def load_facts() -> dict:
    return {"findings": (_j("findings.json") or {}).get("findings", []),
            "correlation": _j("correlation.json") or {}, "predictions": _j("predictions.json") or {},
            "report": _j("log_analysis_report.json") or {}, "validation": _j("validation.json") or {}}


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
                         "evidence": [], "based_on": [s["service"]], "confidence": round(min(0.9, 0.4 + s["points"] / 200), 2),
                         "facts": s})

    for e in [e for e in F["predictions"].get("entities", []) if e["risk"] == "High" and not e.get("in_training")][:5]:
        recs.append({"priority": "P3", "title": f"VM {e['entity_id']} is likely to fail",
                     "action": "Inspect this VM now: compare its first events with a normal VM, check the hypervisor and "
                               "image download on its compute node, and be ready to rebuild it.",
                     "checks": ["vm_state / task_state of the VM", "load and disk I/O of its compute node"],
                     "why": (f"Predicted High risk ({e['risk_pct']}/100) at {e['predicted_at'][:19]} from its first "
                             f"{e['early_events']} events, {e['lead_time_s']} s before its last event: {e['reason']}."),
                     "evidence": [], "based_on": [e["entity_id"]], "confidence": round(min(0.9, 0.5 + e["risk_pct"] / 250), 2),
                     "facts": e})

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
           ("health", r"health|status|overview|summary|how (is|are)|overall")]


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
    return {"intents": intents, "incidents": [f"INC-{int(n):02d}" for n in inc], "findings": [f"F-{int(n):02d}" for n in fid],
            "vms": sorted(set(vm)), "services": sorted(svc)}


def gather(scope: dict, F: dict) -> dict:
    facts: dict = {}
    incidents = F["correlation"].get("incidents", [])
    for vm in scope["vms"]:
        facts.setdefault("vms", []).append({
            "vm": vm,
            "finding": next(({k: f.get(k) for k in ("finding_id", "title", "severity", "severity_score", "status",
                                                    "confidence", "explanation", "recommended_action", "checks", "evidence")}
                             for f in F["findings"] if f.get("entity_id") == vm), None),
            "prediction": next((e for e in F["predictions"].get("entities", []) if e["entity_id"] == vm), None),
            "incident": next(({k: i.get(k) for k in ("incident_id", "service_chain", "origin_service",
                                                     "root_cause_candidate", "root_is_problem_line", "recommended_action")}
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
    if not any(scope[k] for k in ("vms", "incidents", "findings", "services")):
        if "risk" in scope["intents"]:
            facts["service_risk"] = F["predictions"].get("service_risk", [])
            facts["high_risk_vms"] = [e for e in F["predictions"].get("entities", []) if e["risk"] == "High"
                                      and not e.get("in_training")][:5]
        if "recurring" in scope["intents"]:
            facts["recurring"] = F["correlation"].get("recurring", [])
        if "action" in scope["intents"] or "why" in scope["intents"]:
            facts["recommendations"] = [{k: r[k] for k in ("id", "priority", "title", "action", "why")}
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
            out.append(f"- Why: {f['explanation']}")
        if p:
            out.append(f"- Prediction: {p['risk']} risk ({p['risk_pct']}/100) from its first {p['early_events']} events at "
                       f"{p['predicted_at'][:19]}, {p['lead_time_s']} s before its last event – {p['reason']}.")
        if i:
            rc = i.get("root_cause_candidate") or {}
            first = "first problem line" if i.get("root_is_problem_line") else "first related event (no warning or error line)"
            out.append(f"- Correlated as {i['incident_id']}: {' -> '.join(i['service_chain'])}; origin {i['origin_service']}"
                       + (f"; {first} at {rc.get('time', '')[:19]}: {rc.get('message', '')[:160]}" if rc else "") + ".")
        act = (f or {}).get("recommended_action") or (i or {}).get("recommended_action")
        if act:
            out.append(f"- What to do: {act}")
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
                f"- {rc_label} at {rc.get('time', '')[:19]} on {rc.get('service', '')}: {rc.get('message', '')[:200]}",
                f"- What to do: {i['recommended_action']}"]
    for f in facts.get("findings", []):
        out += [f"**{f['finding_id']} – {f['title']}**", f"- Why: {f['explanation']}",
                f"- What to do: {f['recommended_action']}"]
    for s in facts.get("services", []):
        r, st = s["risk"] or {}, s["status"] or {}
        out.append(f"**{(r or st).get('service', '')}**: status {st.get('status', '?')}, predicted risk {r.get('risk', '?')}"
                   + (f" ({r.get('points')}/100) – " + "; ".join(r.get("why", [])) if r else "") + ".")
        for f in s["top_findings"]:
            out.append(f"- {f['finding_id']} {f['title']} ({f['severity']}, {f['status']}): {f['recommended_action']}")
    for r in facts.get("service_risk", []):
        out.append(f"- **{r['service']}**: {r['risk']} risk ({r['points']}/100) – " + "; ".join(r["why"]) + ".")
    for e in facts.get("high_risk_vms", []):
        out.append(f"- VM {e['entity_id']}: High risk ({e['risk_pct']}/100) – {e['reason']}.")
    for r in facts.get("recurring", []):
        out.append(f"- **{r['occurrences']}x** {r.get('label', r['signature'])[:120]} – incidents {', '.join(r['incidents'])}, "
                   f"{r['first_seen'][:19]} to {r['last_seen'][:19]}, origin {', '.join(r.get('origin_services') or r['services'])}.")
    for r in facts.get("recommendations", []):
        out.append(f"- **{r['id']} ({r['priority']})** {r['title']}: {r['action']} Why: {r['why']}")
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
    OUT.write_text(json.dumps(out, indent=2, default=str))
    state["advisor_path"] = str(OUT)
    state["advisor_summary"] = out["summary"]
    print(f"  {out['summary']}")
    return state


if __name__ == "__main__":
    if len(sys.argv) > 1:
        r = answer(" ".join(sys.argv[1:]), use_llm=os.environ.get("ADVISOR_LLM", "on") != "off")
        print(f"[{r['engine']}]\n{r['answer']}")
        if r["removed"]:
            print(f"\n(evidence check removed {len(r['removed'])} sentence(s))")
    else:
        run({})
