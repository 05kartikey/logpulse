"""Evidence Verification Agent: no generated statement may contain a fact the detectors did not produce.

Rules ported from the verification module of the team's second prototype. A statement passes only if:
  1. every number in it appears in the facts (also as a percentage or rounded to 0-2 decimals),
  2. every date / time in it is (a prefix of) a timestamp in the facts,
  3. it does not call something a "confirmed incident / outage / failure" unless a finding has that status,
  4. any quoted log text ("...") is part of a real evidence line,
  4b. a precision / recall / F1 figure must equal the validation result (not just any number in the facts),
  5. (per finding) it names no service other than the finding's own.
Language-model text is checked SENTENCE BY SENTENCE: failing sentences are removed and reported, the rest is kept.
The agent in the pipeline also re-checks every deterministic finding explanation (a self-test that must pass) and
the saved LLM insights, and writes the result to data/processed/verification.json.

Use from other agents (Insights now, Advisor on Day 2):
    from agents.verify import filter_text
    clean_text, removed = filter_text(llm_text, facts_dict)

Run alone:  python -m agents.verify
"""
from __future__ import annotations

from bisect import bisect_left
import json
import re
from pathlib import Path

from agents.io_utils import PATHS

PROC = Path(PATHS["logs"]).parent
OUT = PROC / "verification.json"

TS_RX = re.compile(r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?|(?<![\d:])\d{2}:\d{2}(?::\d{2})?(?![\d:])")
NUM_RX = re.compile(r"(?<![\w.<])[-+]?\d[\d,]*(?:\.\d+)?%?")
QUOTE_RX = re.compile(r"[\"“`]([^\"”`]{12,})[\"”`]")
CONFIRMED_RX = re.compile(r"\bconfirmed (?:incident|outage|failure)s?\b", re.I)
NEGATED_RX = re.compile(r"\bnot (?:a |yet )?confirmed\b|\bno confirmed\b|\bunconfirmed\b", re.I)
LIST_MARK = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
# numbers that are part of the wording, not facts ("top 3", "1-2 sentences", section numbers)
SMALL_OK = {0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 100.0}


def _to_float(tok: str):
    try:
        return float(tok.rstrip("%").replace(",", ""))
    except ValueError:
        return None


def _timestamps(text: str) -> list[str]:
    return [t.replace("T", " ") for t in TS_RX.findall(text)]


def allowed_numbers(facts) -> set:
    out = set(SMALL_OK)
    blob = json.dumps(facts, default=str, ensure_ascii=False)
    for tok in NUM_RX.findall(TS_RX.sub(" ", blob)):
        v = _to_float(tok)
        if v is None:
            continue
        for x in (v, v * 100 if abs(v) <= 1 else v, v / 60, v / 3600):
            for d in (0, 1, 2):
                out.add(round(x, d))
    return out


def _is_close(v: float, sorted_allowed: list[float]) -> bool:
    if not sorted_allowed:
        return False
    pos = bisect_left(sorted_allowed, v)
    # Check nearest neighbors and a tiny surrounding window for relative tolerance edge cases
    lo = max(0, pos - 2)
    hi = min(len(sorted_allowed), pos + 3)
    for a in sorted_allowed[lo:hi]:
        if abs(v - a) <= max(0.051, abs(a) * 0.005):
            return True
    return False


def unknown_numbers(text: str, allowed) -> list[str]:
    bad = []
    sorted_allowed = allowed if isinstance(allowed, list) else sorted(allowed)
    for tok in NUM_RX.findall(TS_RX.sub(" ", text)):
        v = _to_float(tok)
        if v is None:
            continue
        if not _is_close(v, sorted_allowed):
            bad.append(tok)
    return bad


def unknown_timestamps(text: str, known: list[str]) -> list[str]:
    return [t for t in _timestamps(text) if not any((k.startswith(t) if "-" in t else t in k) for k in known)]


METRIC_RX = re.compile(r"\b(precision|recall|f1(?:[- ]score)?)\b\D{0,25}?(\d+(?:\.\d+)?)\s*(%?)", re.I)


def metric_values(facts) -> dict:
    """precision / recall / f1 values found anywhere in the facts (validation results)."""
    vals: dict = {}

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                kl = str(k).lower()
                if kl in ("precision", "recall", "f1", "episode_precision") and isinstance(v, (int, float)):
                    vals.setdefault("f1" if kl == "f1" else "recall" if kl == "recall" else "precision", set()).add(float(v))
                walk(v)
        elif isinstance(o, list):
            for x in o:
                walk(x)
    walk(facts)
    return vals


class Checker:
    """Pre-computes the allowed numbers / timestamps of a fact set, then checks many sentences fast."""

    def __init__(self, facts, evidence: list[str] | None = None, confirmed_allowed: bool | None = None,
                 own_service: str | None = None, known_services: set | None = None):
        blob = json.dumps(facts, default=str, ensure_ascii=False)
        self.numbers = allowed_numbers(facts)
        self.sorted_numbers = sorted(self.numbers)
        self.stamps = _timestamps(blob)
        self.evidence = evidence if evidence is not None else re.findall(r'"([^"]{12,})"', blob)
        self.blob = blob
        self.confirmed_allowed = ("confirmed incident" in blob) if confirmed_allowed is None else confirmed_allowed
        self.own, self.known = own_service, known_services or set()
        self.other_svc_rxs = [(s, re.compile(rf"\b{re.escape(s)}\b")) for s in self.known
                              if self.own and s != self.own and s not in self.own]
        self.metrics = metric_values(facts)

    def check(self, text: str) -> list[str]:
        text = LIST_MARK.sub("", text)
        problems = []
        nums = unknown_numbers(text, self.sorted_numbers)
        if nums:
            problems.append(f"numbers not in the facts: {', '.join(nums[:5])}")
        ts = unknown_timestamps(text, self.stamps)
        if ts:
            problems.append(f"timestamps not in the facts: {', '.join(ts[:3])}")
        if CONFIRMED_RX.search(text) and not NEGATED_RX.search(text) and not self.confirmed_allowed:
            problems.append("claims a confirmed incident without enough evidence")
        for q in QUOTE_RX.findall(text):
            q = q.strip().rstrip(".")
            if q not in self.blob and not any(q in m for m in self.evidence):
                problems.append("quotes log text that is not in the evidence")
                break
        for name, num, pct in METRIC_RX.findall(text):
            key = "f1" if name.lower().startswith("f1") else name.lower()
            real = self.metrics.get(key)
            v = float(num) / (100 if pct or float(num) > 1 else 1)
            if not real:
                problems.append(f"{key} {num}{pct} is not in the facts")
            elif not any(abs(v - r) <= 0.006 for r in real):
                problems.append(f"{key} {num}{pct} does not match the validation result")
        if self.own:
            others = [s for s, rx in self.other_svc_rxs if rx.search(text)]
            if others:
                problems.append(f"mentions other services: {', '.join(sorted(others))}")
        return problems


def check_text(text: str, facts, **kw) -> list[str]:
    return Checker(facts, **kw).check(text)


def filter_text(text: str, facts, **kw) -> tuple[str, list[dict]]:
    """Check generated Markdown sentence by sentence. Returns (text without failing sentences, removed list)."""
    chk = Checker(facts, **kw)
    kept_lines, removed = [], []
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#") or re.fullmatch(r"\s*\*\*[^*]+\*\*\s*:?\s*", line):
            kept_lines.append(line)  # blank lines and headings
            continue
        prefix = LIST_MARK.match(line)
        body = line[prefix.end():] if prefix else line
        heading = re.match(r"^\s*\*\*[^*]{1,60}\*\*\s*[–:-]?\s*", body)  # "**Summary** – ..." keeps its label
        label = heading.group(0) if heading else ""
        body = body[len(label):]
        keep = []
        for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z(\"*])", body):
            if not sent.strip():
                continue
            p = chk.check(sent)
            if p:
                removed.append({"sentence": sent.strip()[:300], "problems": p})
            else:
                keep.append(sent)
        if keep:
            kept_lines.append((prefix.group(0) if prefix else "") + label + " ".join(keep))
        elif label.strip():
            kept_lines.append((prefix.group(0) if prefix else "") + label.rstrip(" –:-"))
    return "\n".join(kept_lines), removed


def verify_findings(findings: list[dict]) -> list[dict]:
    services = {str(f["service"]) for f in findings}
    items = []
    for f in findings:
        facts = f.get("facts") or {}
        chk = Checker(facts, evidence=facts.get("evidence", []),
                      confirmed_allowed=f.get("status") == "confirmed incident",
                      own_service=str(f["service"]), known_services=services)
        problems = chk.check(f.get("explanation", ""))
        items.append({"id": f["finding_id"], "kind": "finding explanation", "wording": f.get("wording_source"),
                      "passed": not problems, "problems": problems})
    return items


def run(state: dict | None = None) -> dict:
    state = dict(state or {})
    items = []
    fp = PROC / "findings.json"
    if fp.exists():
        items += verify_findings(json.loads(fp.read_text(encoding="utf-8")).get("findings", []))
    ap = PROC / "advisor.json"
    if ap.exists():  # every recommendation's "why" must come from its own facts
        for r in json.loads(ap.read_text(encoding="utf-8")).get("recommendations", []):
            chk = Checker(r.get("facts", {}), evidence=r.get("evidence", []) + [r.get("why", "")[:0]])
            p = chk.check(r.get("why", ""))
            items.append({"id": r.get("id"), "kind": "advisor recommendation", "wording": "deterministic",
                          "passed": not p, "problems": p})
    ins = state.get("insights_verification") or (json.loads(OUT.read_text(encoding="utf-8")).get("insights") if OUT.exists() else None)
    out = {"checked": len(items), "passed": sum(i["passed"] for i in items),
           "failed": [i for i in items if not i["passed"]], "items": items,
           "rules": ["numbers come from the facts", "timestamps come from the facts",
                     "no 'confirmed incident' without that status", "quotes come from evidence lines",
                     "a finding names only its own service"],
           "insights": ins}
    OUT.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    state["verification_path"] = str(OUT)
    state["verification_summary"] = {"checked": out["checked"], "passed": out["passed"]}
    print(f"  {out['passed']}/{out['checked']} statements passed (findings and recommendations)")
    return state


def record_insights(engine: str, removed: list[dict], kept_chars: int) -> dict:
    """Store the result of checking LLM insights (called by the Insights Agent) in verification.json."""
    info = {"engine": engine, "sentences_removed": len(removed), "removed": removed, "kept_chars": kept_chars}
    try:
        cur = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    except Exception:
        cur = {}
    cur["insights"] = info
    OUT.write_text(json.dumps(cur, indent=2, default=str), encoding="utf-8")
    return info


if __name__ == "__main__":
    run({})
