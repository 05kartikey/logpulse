"""Readiness check (Day 1 + Day 2 agents): runs the pipeline and tests everything Day 2 depends on. Prints PASS / FAIL per item.

    python check_day1.py              # run all agents on data/raw/openstack, then check
    python check_day1.py --no-run     # only check the outputs already in data/processed
    python check_day1.py <file|folder>  # run and check another dataset (OpenStack-only checks are skipped)

Exit code 0 = everything passed.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from agents.io_utils import PATHS, PROCESSED, load_df  # noqa: E402

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, bool(ok), detail))


def j(name: str):
    p = PROCESSED / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main() -> int:
    args = [a for a in sys.argv[1:] if a != "--no-run"]
    openstack = not args
    if "--no-run" not in sys.argv:
        print("Running the pipeline ...")
        r = subprocess.run([sys.executable, str(ROOT / "run_pipeline.py"), *args], cwd=ROOT,
                           capture_output=True, text=True)
        check("pipeline runs without crashing", r.returncode == 0, (r.stderr or "")[-300:])

    # 1. every agent ran
    trace = j("trace.json") or []
    bad = [f"{t['agent']}: {t.get('error')}" for t in trace if t.get("status") != "ok"]
    check("all agents ran (trace.json)", trace and not bad, "; ".join(bad) or f"{len(trace)} agents ok")

    # 2. Day 2 inputs: events with IDs
    try:
        logs = load_df(PATHS["logs"])
        need = ["timestamp", "source", "service", "level", "template_id", "template", "message", "instance_id", "request_id"]
        miss = [c for c in need if c not in logs]
        check("logs: columns needed by Correlation / Prediction", not miss, f"missing {miss}" if miss else f"{len(logs):,} rows")
        if openstack:
            check("OpenStack: all 207,820 lines parsed", len(logs) == 207820, f"{len(logs):,}")
            req = logs.dropna(subset=["request_id"]).groupby("request_id")["service"].nunique()
            vm = logs.dropna(subset=["instance_id"]).groupby("instance_id")["service"].nunique()
            check("Correlation input: requests traced across services", (req >= 2).sum() > 1000,
                  f"{int((req >= 2).sum()):,} requests, {int((vm >= 2).sum()):,} VMs span 2+ services")
    except Exception as e:
        check("logs readable", False, str(e))

    # 3. metric and entity tables
    try:
        w = load_df(PATHS["windows"])
        check("windows: per-minute metrics with baselines / z-scores", {"log_count_z", "error_rate_z"} <= set(w.columns),
              f"{len(w):,} windows")
    except Exception as e:
        check("windows readable", False, str(e))
    if openstack:
        try:
            inst = load_df(PATHS["instances"])
            check("Prediction input: one profile per VM", len(inst) > 1000 and "n_events" in inst, f"{len(inst):,} VMs")
        except Exception as e:
            check("instance_features readable", False, str(e))

    # 4. detection + validation (unchanged Day 1 results)
    a = j("anomalies.json") or {}
    check("anomalies.json with evidence", bool(a.get("episodes")) and all(e.get("evidence") is not None for e in a["episodes"]),
          f"{len(a.get('episodes', []))} anomalies")
    if openstack:
        e = (j("validation.json") or {}).get("entity_level") or {}
        check("validation unchanged: 4/4 failures, 1 false alarm, F1 0.889",
              e.get("true_positives") == 4 and e.get("labelled_failures") == 4 and e.get("false_positives") == 1
              and abs((e.get("f1") or 0) - 0.889) < 0.001,
              f"TP {e.get('true_positives')}/{e.get('labelled_failures')}, FP {e.get('false_positives')}, F1 {e.get('f1')}")

    # 5. new Day 1 agents
    f = j("findings.json") or {}
    F = f.get("findings", [])
    check("Incident Agent: findings with severity, status and action",
          F and all(x.get("recommended_action") and x.get("score_breakdown") and x.get("status") for x in F),
          f"{len(F)} findings, {f.get('summary', {}).get('confirmed', 0)} confirmed")
    v = j("verification.json") or {}
    check("Evidence Verification: every finding and recommendation passes", v.get("checked") and v.get("passed") == v.get("checked"),
          f"{v.get('passed')}/{v.get('checked')}")
    p = j("patterns.json")
    check("Pattern Agent output", p is not None and "new_problem_types" in p,
          f"{len((p or {}).get('new_problem_types', []))} new problem types")
    t = j("trends.json")
    check("Trend Agent output", t is not None and "trends" in t, f"{len((t or {}).get('trends', []))} rising trends")
    c = j("correlation.json") or {}
    check("Correlation Agent: incidents with timeline and origin",
          bool(c.get("incidents")) and all("timeline" in i for i in c["incidents"]),
          f"{c.get('summary', {}).get('incidents', 0)} incidents, {c.get('summary', {}).get('cross_service', 0)} across services")
    pr = j("predictions.json") or {}
    check("Prediction Agent: risk per service" + (" and per VM" if openstack else ""),
          bool(pr.get("service_risk")) and (bool(pr.get("entities")) or not openstack),
          f"{pr.get('counts', {}).get('High', 0)} high-risk entities")
    if openstack:
        pv = pr.get("validation") or {}
        check("Prediction: 4/4 failures predicted High from early events",
              pv.get("failures_predicted_high") == 4 and pv.get("labelled_failures") == 4,
              f"{pv.get('failures_predicted_high')}/{pv.get('labelled_failures')}, median lead {pv.get('median_lead_time_s')} s")
    if openstack:
        rs = [r for r in pr.get("resources", []) if "metric" in r]
        check("Prediction: resource saturation from host reports", bool(rs),
              ", ".join(f"{r['metric']} {r['latest_pct']}%" for r in rs[:3]))
        inc0 = (c.get("incidents") or [{}])[0]
        check("Correlation: incidents enriched with context and impact", bool(inc0.get("context") and inc0.get("impact")),
              f"hosts {', '.join((inc0.get('context') or {}).get('hosts', [])[:1])}")
    ad = j("advisor.json") or {}
    recs = ad.get("recommendations", [])
    check("Advisor Agent: prioritised recommendations with action and why",
          bool(recs) and all(r.get("action") and r.get("why") for r in recs) if a.get("episodes") else True,
          f"{len(recs)} recommendations")
    try:
        from agents.advisor import answer
        res = answer("what should I fix first?", use_llm=False)
        check("Advisor answers a question from the facts", len(res["answer"]) > 20, res["engine"])
        res = answer("why is CPU high?", use_llm=False)
        check("Advisor answers a metric question", "metric" in res["scope"]["intents"], res["answer"][:60])
        check("Risky actions need human approval; explanations keep observed / correlated / possible / predicted apart",
              any(r.get("requires_human_approval") for r in recs) and all("explanation" in r for r in recs)
              and all(not r.get("requires_human_approval") or r.get("caution") for r in recs),
              f"{sum(bool(r.get('requires_human_approval')) for r in recs)} actions need approval")
        check("Recommendations have next best action, impact and expected recovery",
              all("expected_recovery" in r for r in recs) and any(r.get("immediate_action") for r in recs))
    except Exception as e:
        check("Advisor answers a question", False, str(e))
    try:
        r2 = subprocess.run([sys.executable, str(ROOT / "tests" / "run_tests.py")], cwd=ROOT, capture_output=True, text=True)
        check("Mock-fixture tests (tests/run_tests.py)", r2.returncode == 0, (r2.stdout.strip().splitlines() or [""])[-1])
    except Exception as e:
        check("Mock-fixture tests", False, str(e))
    r = j("log_analysis_report.json") or {}
    check("Log Analysis report", bool(r.get("headline")), r.get("headline", ""))

    # 6. self-tests of the safety pieces (no data needed)
    try:
        from agents.trends import find_trends
        idx = pd.date_range("2026-01-01", periods=60, freq="5min")
        ramp = np.r_[np.full(40, 10.0), np.linspace(10, 40, 20)]
        s = pd.DataFrame({"problem_lines": ramp, "log_count": 500.0}, index=idx)
        check("Trend detector self-test (injected ramp is found)", len(find_trends(s, "test", 5)) >= 1)
    except Exception as e:
        check("Trend detector self-test", False, str(e))
    try:
        from agents.verify import filter_text
        facts = {"validation": {"precision": 0.8, "recall": 1.0}, "lines": 207820}
        txt = "We parsed 207820 lines. Precision was 0.8. There were 37 outages. Precision was 0.75."
        clean, removed = filter_text(txt, facts)
        check("Verification self-test (invented facts are removed)", len(removed) == 2 and "207820" in clean,
              f"removed {len(removed)} of 4 sentences")
    except Exception as e:
        check("Verification self-test", False, str(e))

    print()
    for name, ok, detail in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    failed = [n for n, ok, _ in results if not ok]
    print(f"\n{'LOGPULSE READY – all ' + str(len(results)) + ' checks passed' if not failed else str(len(failed)) + ' check(s) FAILED'}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
