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
    return json.loads((FIX / name).read_text(encoding="utf-8"))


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


# ---------------------------------------------------------------- Person 3: agentic Advisor (fake tool-calling LLM)
class FakeToolLLM:
    """Behaves like the Groq / OpenAI chat API with tool calling: replays a script of tool calls, then an answer."""

    def __init__(self, script):
        from types import SimpleNamespace as NS
        self.NS, self.script, self.seen = NS, list(script), []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kw):
        self.seen.append(kw)
        step = self.script.pop(0)
        NS = self.NS
        if isinstance(step, list):  # tool calls
            calls = [NS(id=f"c{i}", function=NS(name=n, arguments=json.dumps(a))) for i, (n, a) in enumerate(step)]
            return NS(choices=[NS(message=NS(content="", tool_calls=calls))])
        return NS(choices=[NS(message=NS(content=step, tool_calls=None))])


def test_agent_chooses_tools_over_several_steps_and_answer_is_verified():
    from agents.advisor import agent_answer
    F = fixture("advisor_facts.json")
    llm = FakeToolLLM([[("get_vm", {"vm_id": "abc12345"})], [("get_incident", {"incident_id": "INC-01"})],
                       "- VM abc12345-0000 was predicted High risk (84/100) 29.5 s before its last event.\n"
                       "- INC-01 started on nova-compute.\n- It affected 42 VMs.\n"
                       "- Check the image cache disk and run the image cache cleanup."])
    r = agent_answer("why did VM abc12345 fail?", F=F, client=llm)
    assert [c["tool"] for c in r["tool_calls"]] == ["get_vm", "get_incident"]
    assert r["engine"].startswith("agent") and "42" not in r["answer"] and "84/100" in r["answer"]
    assert len(r["removed"]) == 1
    assert llm.seen[0]["tools"] and llm.seen[0]["tool_choice"] == "auto"   # tools were offered to the LLM


def test_agent_falls_back_when_the_answer_is_invented():
    from agents.advisor import agent_answer
    F = fixture("advisor_facts.json")
    llm = FakeToolLLM([[("get_risk", {})], "- The database crashed at 2026-03-03 10:00.\n- 99 VMs were lost."])
    r = agent_answer("which service is at risk?", F=F, client=llm)
    assert r["engine"].startswith("grounded") and "99" not in r["answer"] and "nova-compute" in r["answer"]


def test_metric_question_answers_from_resources():
    from agents.advisor import answer
    F = fixture("advisor_facts.json")
    F["predictions"]["resources"] = [{"source": "normal", "host": "h1", "service": "nova-compute", "metric": "vcpu_used_pct",
                                      "label": "vCPUs used (% of total)", "latest_pct": 6.2, "peak_pct": 6.2, "status": "ok"}]
    r = answer("why is CPU high?", use_llm=False, F=F)
    assert "metric" in r["scope"]["intents"] and "6.2%" in r["answer"] and "not high" in r["answer"]


def test_pairwise_score_related_and_recurrence():
    from agents.correlation import correlate_pair
    a = {"id": "A", "start": "2026-01-01 10:00:00", "end": "2026-01-01 10:01:00", "service": "nova-compute",
         "source": "x", "template_ids": ["E1", "E2"], "error_codes": ["HTTP 503"], "request_ids": ["r1"], "entity_id": None}
    b = dict(a, id="B", start="2026-01-01 10:01:30", end="2026-01-01 10:02:00")
    c = dict(a, id="C", start="2026-01-02 10:00:00", end="2026-01-02 10:01:00", request_ids=["r9"])
    assert correlate_pair(a, b)["relationship"] == "incident" and correlate_pair(a, b)["score"] >= 0.6
    assert correlate_pair(a, c)["relationship"] == "recurrence"          # same event types, a day apart


# ---------------------------------------------------------------- merged from Person 3's Advisor package
def test_risky_actions_need_human_approval_read_only_do_not():
    from agents.actions import safety
    assert safety("Restart or fail over the identity service")["requires_human_approval"] is True
    assert safety("Free disk space: remove unused base images, then restart nova-compute")["caution"].count(".") >= 2
    assert safety("Check the identity service endpoint")["requires_human_approval"] is False
    assert safety("Rebuild the VM", "Unusual VM behaviour")["expected_benefit"]


def test_recommendations_keep_observed_correlated_possible_predicted_apart():
    from agents.advisor import recommendations
    r = recommendations(fixture("advisor_facts.json"))[0]
    ex = r["explanation"]
    assert set(ex) == {"observed", "correlated", "possible_explanations", "predicted"}
    assert all("not confirmed" in p or "not proven" in p for p in ex["possible_explanations"])
    assert not ex["correlated"] or ex["correlated"][-1] == "Correlation does not prove causation."
    assert "requires_human_approval" in r and "expected_benefit" in r


def test_hosts_and_evidence_questions():
    from agents.advisor import answer
    F = fixture("advisor_facts.json")
    F["correlation"]["incidents"][0]["context"] = {"hosts": ["node-7"], "hosts_basis": "named in the incident's log lines"}
    assert "node-7" in answer("which hosts are affected?", use_llm=False, F=F)["answer"]
    r = answer("what evidence supports the prediction for VM abc12345?", use_llm=False, F=F)
    assert "Predicted (estimate" in r["answer"] and "34.6" in r["answer"]


# ---------------------------------------------------------------- Person 4: fixtures, runner, pipeline & schema
def test_prediction_fixture_drives_forecast_and_service_risk():
    from agents.prediction import forecast_series, service_risk

    data = fixture("prediction_inputs.json")
    s = data["series"]["nova-compute:problem_lines"]
    idx = pd.date_range("2026-01-01 12:00:00", periods=len(s["values"]), freq=f"{data['bucket_minutes']}min")
    fc = forecast_series(pd.Series(s["values"], index=idx, dtype=float), s["threshold"], data["bucket_minutes"],
                         horizon_h=data["horizon_h"])
    assert fc["status"] == "will cross within horizon" and fc["eta_hours"] is not None

    logs = pd.DataFrame({
        "service": data["services"],
        "timestamp": pd.to_datetime(["2026-01-01 14:45:00"] * len(data["services"])),
    })
    fc_row = {"service": "nova-compute", "label": "warning + error lines", **fc}
    risk = {r["service"]: r for r in service_risk(
        logs, [], data["trends"], data["new_problem_types"], [fc_row],
        data["pre_alert_windows"], data["correlation_recurring"],
    )}
    assert risk["nova-compute"]["risk"] == "High" and risk["nova-compute"]["points"] >= 50
    assert risk["nova-api"]["risk"] == "Low"


def test_run_pipeline_graph_matches_supervisor_agents():
    import run_pipeline
    from agents.supervisor import AGENTS

    assert run_pipeline.NODES == [n for n, _, _ in AGENTS]
    graph = run_pipeline.build_graph([])
    assert graph is not None


def test_schema_status_and_day2_outputs_fixture():
    from agents.schema import CONTRACT, FIELDS, status

    st = status()
    assert set(st) == set(CONTRACT)
    bundle = fixture("day2_outputs.json")
    for fname in ("correlation.json", "predictions.json", "advisor.json"):
        key = fname.replace(".json", "")
        assert key in bundle and FIELDS[fname]
    assert bundle["correlation"]["incidents"][0]["incident_id"] == "INC-01"
    assert bundle["predictions"]["service_risk"][0]["service"] == "nova-compute"
    assert bundle["advisor"]["recommendations"][0]["id"] == "R-01"
    assert bundle["advisor"]["recommendations"][0]["requires_human_approval"] is True


def test_runner_activate_restores_and_cleans_day2_outputs():
    import shutil
    import tempfile
    from agents import runner

    tmp = Path(tempfile.mkdtemp())
    orig_cache, orig_proc, orig_cur = runner.CACHE, runner.PROCESSED, runner.CURRENT
    try:
        runner.CACHE = tmp / "cache"
        runner.PROCESSED = tmp / "processed"
        runner.CURRENT = runner.PROCESSED / "current.json"
        runner.PROCESSED.mkdir(parents=True)

        ds1 = {"id": "ds_one", "name": "Dataset One"}
        ds2 = {"id": "ds_two", "name": "Dataset Two"}
        (runner.CACHE / ds1["id"]).mkdir(parents=True)
        (runner.CACHE / ds2["id"]).mkdir(parents=True)
        (runner.CACHE / ds1["id"] / "run.json").write_text(json.dumps({"name": ds1["name"], "seconds": 1.0}), encoding="utf-8")
        (runner.CACHE / ds2["id"] / "run.json").write_text(json.dumps({"name": ds2["name"], "seconds": 1.0}), encoding="utf-8")
        for fname in ("correlation.json", "predictions.json", "advisor.json"):
            (runner.CACHE / ds1["id"] / fname).write_text(json.dumps({"from": "ds1"}), encoding="utf-8")

        runner.activate(ds1)
        assert json.loads((runner.PROCESSED / "correlation.json").read_text(encoding="utf-8")) == {"from": "ds1"}
        assert json.loads(runner.CURRENT.read_text(encoding="utf-8"))["id"] == "ds_one"

        runner.activate(ds2)
        assert not (runner.PROCESSED / "correlation.json").exists()
        assert not (runner.PROCESSED / "predictions.json").exists()
        assert not (runner.PROCESSED / "advisor.json").exists()
        assert json.loads(runner.CURRENT.read_text(encoding="utf-8"))["id"] == "ds_two"
    finally:
        runner.CACHE, runner.PROCESSED, runner.CURRENT = orig_cache, orig_proc, orig_cur
        shutil.rmtree(tmp, ignore_errors=True)
