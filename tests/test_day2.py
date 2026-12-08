"""Tests for the Day 2 agents on mock fixtures (no pipeline run needed).

    python -m pytest tests            (if pytest is installed)
    python tests/run_tests.py         (no extra package)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FIX = ROOT / "tests" / "fixtures"


def fixture(name):
    return json.loads((FIX / name).read_text())


# ---------------------------------------------------------------- Person 1: Correlation
def test_correlation_groups_by_time_and_orders_chain():
    from agents.correlation import correlate
    out = correlate(fixture("episodes.json"))
    first = out["incidents"][0]
    assert first["members"] == ["E1", "E2"], first            # 10:00 and 10:03 belong together
    assert first["service_chain"] == ["nova-api", "nova-compute"]
    assert first["sequence"][1]["lag_s"] == 180.0             # E2 started 3 minutes after E1
    assert len(out["incidents"]) == 4                         # E3, E4, E5 are separate in time


def test_correlation_finds_recurring_problem_by_template():
    from agents.correlation import correlate
    rec = correlate(fixture("episodes.json"))["recurring"]
    assert len(rec) == 1 and rec[0]["occurrences"] == 2      # E3 and E4: same qemu-img disk error
    assert "InvalidDiskInfo" in rec[0]["error_codes"]


def test_error_codes_extracted():
    from agents.correlation import error_codes
    codes = error_codes(["Bad response code while validating token: 503", "raise exception.InvalidDiskInfo(reason=msg)",
                         '"GET /v2/servers HTTP/1.1" status: 500 len: 10'])
    assert {"HTTP 503", "InvalidDiskInfo", "HTTP 500"} <= set(codes)


# ---------------------------------------------------------------- Person 2: Prediction
def test_forecast_rising_series_crosses_threshold():
    from agents.prediction import forecast_series
    idx = pd.date_range("2026-01-01", periods=12, freq="15min")
    fc = forecast_series(pd.Series(np.arange(12) + 10.0, index=idx), threshold=30, minutes=15)
    assert fc["status"] == "will cross within horizon" and abs(fc["eta_hours"] - 2.25) < 0.01


def test_forecast_flat_series_is_stable():
    from agents.prediction import forecast_series
    idx = pd.date_range("2026-01-01", periods=12, freq="15min")
    assert forecast_series(pd.Series(np.full(12, 5.0), index=idx), 30, 15)["status"] == "stable or falling"


def test_service_risk_uses_forecast_and_recurring():
    from agents.prediction import service_risk
    logs = pd.DataFrame({"service": ["a", "b"], "timestamp": pd.to_datetime(["2026-01-01", "2026-01-01"])})
    fc = [{"service": "a", "status": "will cross within horizon", "label": "errors", "threshold": 5, "eta_hours": 1.5}]
    rec = [{"signature": "event: x", "label": "x", "occurrences": 3, "services": ["a"], "origin_services": ["a"]}]
    risk = {r["service"]: r for r in service_risk(logs, [], [], [], fc, {}, rec)}
    assert risk["a"]["points"] == 45 and risk["a"]["risk"] == "Medium" and risk["b"]["risk"] == "Low"


# ---------------------------------------------------------------- Person 3: Advisor
def test_advisor_grounded_answer_uses_only_facts():
    from agents.advisor import answer
    from agents.verify import filter_text
    F = fixture("advisor_facts.json")
    r = answer("why did VM abc12345 fail?", use_llm=False, F=F)
    assert r["scope"]["vms"] == ["abc12345-0000"]
    assert "image cache cleanup" in r["answer"] and "29.5 s" in r["answer"]
    _, removed = filter_text(r["answer"], r["facts"])
    assert removed == [], removed                              # the grounded answer passes its own check


def test_advisor_removes_invented_llm_facts():
    from agents.advisor import answer
    F = fixture("advisor_facts.json")
    fake = lambda prompt: ("- INC-01 started on nova-compute at 2026-01-01 14:00:05.\n- It affected 42 VMs.\n"
                           "- Precision was 0.95.\n- Run the image cache cleanup.")
    r = answer("what should I do about INC-01?", F=F, llm=fake)
    assert len(r["removed"]) == 2 and "42" not in r["answer"] and "0.95" not in r["answer"]


def test_advisor_recommendations_are_prioritised():
    from agents.advisor import recommendations
    recs = recommendations(fixture("advisor_facts.json"))
    assert recs[0]["priority"] == "P1" and recs[0]["action"] and recs[0]["why"]
    assert [r["priority"] for r in recs] == sorted(r["priority"] for r in recs)


# ---------------------------------------------------------------- Person 4: orchestration
def test_every_agent_in_supervisor_has_a_contract():
    from agents.schema import CONTRACT
    from agents.supervisor import AGENTS
    missing = [n for n, _, _ in AGENTS if n not in CONTRACT]
    assert not missing, missing


def test_optional_agent_failure_does_not_stop_pipeline():
    from agents import supervisor
    supervisor.AGENTS.append(("does_not_exist", "test", False))
    real_write = supervisor.write_trace
    supervisor.write_trace = lambda trace: None   # never overwrite the real data/processed/trace.json
    try:
        trace = []
        state = supervisor.run_agent("does_not_exist", {"x": 1}, trace)
        assert state == {"x": 1} and trace[0]["status"] == "failed"
    finally:
        supervisor.AGENTS.pop()
        supervisor.write_trace = real_write
