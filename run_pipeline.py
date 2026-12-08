"""Supervisor entry point: runs every LogPulse agent in order over one shared state.

Uses LangGraph when installed (one graph node per agent), otherwise runs the same agents in sequence.
The agent list and the fail-safe rules live in agents/supervisor.py: only the Parser and Metrics agents may stop
a run; any other agent that fails is recorded in data/processed/trace.json and the pipeline continues.

Run:  python run_pipeline.py                      (default: data/raw/openstack/)
      python run_pipeline.py <log file or folder>  (any other dataset)
"""
import json
import sys

from agents.io_utils import PROCESSED, clear_cache
from agents.supervisor import AGENTS, OUTPUT_FILES, run_agent, write_trace

NODES = [n for n, _, _ in AGENTS]


def build_graph(trace: list):
    """One LangGraph node per agent. The whole shared state travels under one key,
    so agents can add any outputs without changing the graph schema."""
    from typing import TypedDict

    from langgraph.graph import END, StateGraph

    class Shared(TypedDict):
        state: dict

    def wrap(name):
        return lambda s: {"state": run_agent(name, s["state"], trace)}

    g = StateGraph(Shared)
    for n in NODES:
        g.add_node(n, wrap(n))
    g.set_entry_point(NODES[0])
    for a, b in zip(NODES, NODES[1:]):
        g.add_edge(a, b)
    g.add_edge(NODES[-1], END)
    return g.compile()


def main():
    clear_cache()
    for stale in OUTPUT_FILES:
        (PROCESSED / stale).unlink(missing_ok=True)
    start = {"input": sys.argv[1]} if len(sys.argv) > 1 else {}
    trace: list = []
    try:
        graph = build_graph(trace)
        orchestrator = "LangGraph"
    except ImportError:
        graph, orchestrator = None, "sequential"
    if graph:
        state = graph.invoke({"state": dict(start)})["state"]
    else:
        state = dict(start)
        for n in NODES:
            state = run_agent(n, state, trace)
    write_trace(trace)

    print(f"\nPipeline finished ({orchestrator}).")
    print(json.dumps(state.get("parser_stats", {}), indent=2, default=str))
    if state.get("anomaly_summary"):
        print("\nAnomalies:", json.dumps(state["anomaly_summary"], indent=2, default=str))
    for label, key in [("Correlation", "correlation_summary"), ("Prediction", "prediction_summary"),
                       ("Advisor", "advisor_summary"), ("Verification", "verification_summary")]:
        if state.get(key):
            print(f"\n{label}:", json.dumps(state[key], indent=2, default=str))
    v = state.get("validation") or {}
    if v.get("entity_level"):
        print("\nValidation:", json.dumps({k: x for k, x in v["entity_level"].items() if k != "failures"}, indent=2))
    elif v.get("window_level"):
        print("\nValidation:", json.dumps(v["window_level"], indent=2))
    print("\nAgents:")
    for t in trace:
        mark = {"ok": "✓", "skipped": "–", "failed": "✗"}.get(t["status"], "?")
        print(f"  {mark} {t['agent']:<11} {t['seconds']:>6.2f}s  {t.get('note') or t.get('error', '')}")
    failed = [t["agent"] for t in trace if t["status"] == "failed"]
    if failed:
        print(f"\nWARNING: these agents failed and were skipped: {', '.join(failed)} (details in data/processed/trace.json)")


if __name__ == "__main__":
    main()
