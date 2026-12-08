"""Supervisor (P1): runs the LogPulse agents in order over one shared state.

Uses LangGraph when installed, otherwise runs the same nodes in sequence.
Add Day 1 / Day 2 agents to NODES as they are ready (e.g. "anomaly", "validate", "insights").

Run:  python run_pipeline.py                      (default: data/raw/openstack/)
      python run_pipeline.py <log file or folder>  (any other dataset)
"""
import importlib
import json
import sys

NODES = ["parser", "metrics", "anomaly", "validate", "log_report"]  # Day 2: "correlation", "prediction", "advisor"


def node(name):
    mod = importlib.import_module(f"agents.{name}")

    def _run(state: dict) -> dict:
        print(f"→ {name} agent")
        return mod.run(state)

    return _run


def build_graph():
    """One LangGraph node per agent. The whole shared state travels under one key,
    so agents can add any outputs without changing the graph schema."""
    from typing import TypedDict

    from langgraph.graph import END, StateGraph

    class Shared(TypedDict):
        state: dict

    def wrap(name):
        fn = node(name)
        return lambda s: {"state": fn(s["state"])}

    g = StateGraph(Shared)
    for n in NODES:
        g.add_node(n, wrap(n))
    g.set_entry_point(NODES[0])
    for a, b in zip(NODES, NODES[1:]):
        g.add_edge(a, b)
    g.add_edge(NODES[-1], END)
    return g.compile()


def main():
    start = {"input": sys.argv[1]} if len(sys.argv) > 1 else {}
    try:
        graph = build_graph()
    except ImportError:
        graph = None
    if graph:
        state = graph.invoke({"state": dict(start)})["state"]
    else:
        state = dict(start)
        for n in NODES:
            state = node(n)(state)
    print("\nPipeline finished.")
    print(json.dumps(state.get("parser_stats", {}), indent=2, default=str))
    if state.get("anomaly_summary"):
        print("\nAnomalies:", json.dumps(state["anomaly_summary"], indent=2, default=str))
    v = state.get("validation") or {}
    if v.get("entity_level"):
        print("\nValidation:", json.dumps({k: x for k, x in v["entity_level"].items() if k != "failures"}, indent=2))
    elif v.get("window_level"):
        print("\nValidation:", json.dumps(v["window_level"], indent=2))


if __name__ == "__main__":
    main()
