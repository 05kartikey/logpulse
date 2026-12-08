"""Insights Agent (P5): plain-English summary of the findings for engineers and the checkpoint.

Sends ONLY the summary, top anomaly episodes (reason + a few evidence lines) and validation numbers to an LLM
(never the raw logs). Order: Groq -> Gemini -> a rule-based summary that works offline.

Every LLM answer goes through the Evidence Verification Agent (agents/verify.py): sentences with numbers,
timestamps, quotes or claims that are not in the facts are removed and listed in verification.json.

Keys come from .env:  GROQ_API_KEY, GEMINI_API_KEY
Run alone:  python -m agents.insights
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from agents.io_utils import PATHS, ROOT

PROC = Path(PATHS["logs"]).parent
GROQ_MODEL = "openai/gpt-oss-20b"
GEMINI_MODEL = "gemini-3.5-flash-lite"


def _load(name):
    p = PROC / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def build_context(top_n: int = 10) -> dict:
    anomalies = _load("anomalies.json") or {"episodes": [], "summary": {}}
    eps = anomalies.get("episodes", [])[:top_n]
    return {
        "dataset": (_load("summary.json") or {}).get("dataset", {}),
        "baseline_normal": (_load("summary.json") or {}).get("baseline_normal", {}),
        "detector": anomalies.get("summary", {}),
        "top_anomalies": [{k: e.get(k) for k in ["type", "service", "entity_id", "start", "end", "score",
                                                  "reason", "first_warning", "lead_time_s"]}
                          | {"evidence": (e.get("evidence") or [])[:3]} for e in eps],
        "validation": {k: v for k, v in (_load("validation.json") or {}).items() if k != "failures"},
        "findings": [{k: f.get(k) for k in ["title", "severity", "severity_score", "status", "confidence",
                                             "window_start", "recommended_action", "early_warning"]}
                     for f in ((_load("findings.json") or {}).get("findings") or [])
                     if not f.get("is_benign_noise")][:8],
        "new_problem_types": [{k: p.get(k) for k in ["first_seen", "services", "template", "count"]}
                              for p in ((_load("patterns.json") or {}).get("new_problem_types") or [])[:5]],
        "rising_trends": [t.get("reason") for t in ((_load("trends.json") or {}).get("trends") or [])[:5]],
    }


PROMPT = """You are a site-reliability engineer. Using ONLY the JSON below (findings from a log-analysis
pipeline), write a short report in Markdown with exactly these sections:
1. **Summary** – 2-3 sentences on system health.
2. **Affected services / components** – bullet list.
3. **Early warning signals** – up to 5 bullets, each with its timestamp and the log evidence that supports it.
4. **Validation** – one sentence with the numbers, if present.
5. **Recommended next checks** – up to 3 bullets.
Do not invent facts, numbers or timestamps that are not in the JSON.

JSON:
"""


def _groq(prompt: str) -> str:
    from groq import Groq
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    r = client.chat.completions.create(model=GROQ_MODEL, messages=[{"role": "user", "content": prompt}],
                                       temperature=0.2)
    return r.choices[0].message.content


def _gemini(prompt: str) -> str:
    key = os.environ["GEMINI_API_KEY"]
    try:
        from google import genai
        return genai.Client(api_key=key).models.generate_content(model=GEMINI_MODEL, contents=prompt).text
    except ImportError:
        import google.generativeai as old
        old.configure(api_key=key)
        return old.GenerativeModel(GEMINI_MODEL).generate_content(prompt).text


def _offline(ctx: dict) -> str:
    d, top, val = ctx["dataset"], ctx["top_anomalies"], ctx["validation"]
    lines = ["**Summary** (offline rule-based summary – no LLM reachable)",
             f"{d.get('lines', '?')} log lines from {len(d.get('services', {}))} services; "
             f"{ctx['detector'].get('window_episodes', 0)} time-window anomalies and "
             f"{ctx['detector'].get('entity_anomalies', 0)} unusual entities detected.", "",
             "**Affected services / components**"]
    lines += [f"- {s}" for s in sorted({a['service'] for a in top if a.get('service')})][:8]
    lines += ["", "**Early warning signals**"]
    lines += [f"- {a.get('first_warning') or a['start']}: {a['reason']}" for a in top[:5]]
    if ctx.get("findings"):
        lines += ["", "**Top findings and recommended actions**"]
        lines += [f"- {f['severity']} ({f['severity_score']}/100), {f['status']}: {f['title']}. {f['recommended_action']}"
                  for f in ctx["findings"][:3]]
    ent = val.get("entity_level") if isinstance(val, dict) else None
    if ent:
        lines += ["", "**Validation**", f"Caught {ent['true_positives']} of {ent['labelled_failures']} labelled failures "
                  f"(precision {ent['precision']}, recall {ent['recall']}, median lead time {ent['median_lead_time_s']} s)."]
    return "\n".join(lines)


def run(state: dict | None = None) -> dict:
    state = dict(state or {})
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    ctx = build_context()
    prompt = PROMPT + json.dumps(ctx, indent=1, default=str)[:12000]
    text, engine = None, None
    for name, fn in [("groq", _groq), ("gemini", _gemini)]:
        try:
            text, engine = fn(prompt), name
            break
        except Exception as e:  # noqa: BLE001  (missing key, network, quota...)
            state.setdefault("insights_errors", []).append(f"{name}: {type(e).__name__}: {str(e)[:120]}")
    if not text:
        text, engine = _offline(ctx), "offline"
    # Evidence Verification: drop any LLM sentence with a number, timestamp, quote or claim not in the facts
    try:
        from agents.verify import filter_text, record_insights
        if engine != "offline":
            text, removed = filter_text(text, ctx)
            if removed:
                text += (f"\n\n_Evidence check: {len(removed)} sentence(s) removed because they contained facts "
                         f"that are not in the analysis results._")
        else:
            removed = []
        state["insights_verification"] = record_insights(engine, removed, len(text))
    except Exception as e:  # verification must never block the summary
        state.setdefault("insights_errors", []).append(f"verification: {type(e).__name__}: {e}")
    (PROC / "insights.md").write_text(text, encoding="utf-8")
    state.update({"insights_text": text, "insights_engine": engine})
    return state


if __name__ == "__main__":
    s = run()
    print(f"[engine: {s['insights_engine']}]\n")
    print(s["insights_text"])
