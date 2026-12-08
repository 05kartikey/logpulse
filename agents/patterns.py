"""Pattern Agent: what the event types (log templates) say about the system.

Adapted from the PatternAnalysisAgent in the team's second prototype, generalised to any dataset.
For every template it finds:
  - frequent   the most common event types
  - rare       seen at most RARE_MAX_COUNT times
  - new        first seen after the first NEW_AFTER_FRACTION of the time span
  - unseen in normal   when the data has a "normal" source (e.g. openstack_normal*.log): event types that occur
               only outside it. These are strong early-warning signals.
  - bursts     hours in which a template occurs >= BURST_FACTOR x its usual (median) hourly count
  - new problem types   warning/error templates that are new, rare or unseen in normal: the early-warning list
Labels are never used.

Reads   data/processed/logs.parquet
Writes  data/processed/patterns.json
Run alone:  python -m agents.patterns
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from agents.io_utils import PATHS, load_df

OUT = Path(PATHS["logs"]).parent / "patterns.json"
RARE_MAX_COUNT = 2
NEW_AFTER_FRACTION = 0.2
BURST_FACTOR = 5
BURST_MIN_COUNT = 10
PROBLEM = {"WARNING", "WARN", "ERROR", "CRITICAL", "FATAL", "SEVERE"}
INFORMATIVE = r"error|fail|invalid|exception|refused|denied|timeout|timed out|unable|cannot|bad "
CODE_LINE = r"^\s*(File \"|Traceback|raise |return |[\w.]+\s*=|[\w.]+\(|u''|<NUM>$)"


def template_statistics(logs: pd.DataFrame) -> pd.DataFrame:
    lv = logs["level"].astype(str).str.upper()
    df = logs.assign(_problem=lv.isin(PROBLEM), _src=logs["source"].astype(str))
    has_normal = df["_src"].str.contains("normal", case=False).any() and \
        (~df["_src"].str.contains("normal", case=False) | df["_src"].str.contains("abnormal", case=False)).any()
    is_normal = df["_src"].str.contains("normal", case=False) & ~df["_src"].str.contains("abnormal", case=False)
    df["_in_normal"] = is_normal
    g = df.groupby("template_id", dropna=False)
    stats = g.agg(template=("template", "first"), count=("template", "size"),
                  services=("service", lambda s: ", ".join(sorted(s.astype(str).unique())[:5])),
                  problem_share=("_problem", "mean"), first_seen=("timestamp", "min"), last_seen=("timestamp", "max"),
                  in_normal=("_in_normal", "sum"), example=("message", "first")).reset_index()
    stats["share"] = stats["count"] / max(len(df), 1)
    t0, t1 = df["timestamp"].min(), df["timestamp"].max()
    stats["is_rare"] = stats["count"] <= RARE_MAX_COUNT
    stats["is_new"] = stats["first_seen"] > t0 + (t1 - t0) * NEW_AFTER_FRACTION
    stats["unseen_in_normal"] = (stats["in_normal"] == 0) if has_normal else False
    stats["is_problem"] = stats["problem_share"] >= 0.5
    return stats.sort_values("count", ascending=False).reset_index(drop=True), bool(has_normal)


def template_bursts(logs: pd.DataFrame) -> pd.DataFrame:
    hourly = (logs.assign(hour=logs["timestamp"].dt.floor("h")).groupby(["template_id", "hour"]).size()
              .rename("count").reset_index())
    med = hourly.groupby("template_id")["count"].transform("median")
    b = hourly[(hourly["count"] >= BURST_FACTOR * med) & (hourly["count"] >= BURST_MIN_COUNT)].copy()
    b["typical_per_hour"] = med[b.index]
    return b.sort_values("count", ascending=False).reset_index(drop=True)


def _records(df: pd.DataFrame, cols: list[str], n: int) -> list[dict]:
    out = df[cols].head(n).copy()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].astype(str)
    if "example" in out:
        out["example"] = out["example"].astype(str).str.slice(0, 200)
    if "problem_share" in out:
        out["problem_share"] = out["problem_share"].round(3)
    return out.to_dict("records")


def run(state: dict | None = None) -> dict:
    state = dict(state or {})
    logs = load_df(state.get("logs_path", PATHS["logs"]))
    if not pd.api.types.is_datetime64_any_dtype(logs["timestamp"]):
        logs["timestamp"] = pd.to_datetime(logs["timestamp"], format="mixed", errors="coerce")
    logs = logs.dropna(subset=["timestamp"])
    stats, has_normal = template_statistics(logs)
    bursts = template_bursts(logs)
    tmpl = stats.set_index("template_id")["template"]
    bursts["template"] = bursts["template_id"].map(tmpl)

    cols = ["template_id", "template", "count", "services", "problem_share", "first_seen", "example"]
    problem_new = stats[stats["is_problem"] & (stats["is_new"] | stats["is_rare"] | stats["unseen_in_normal"])]
    problem_new = problem_new.sort_values(["first_seen", "count"], ascending=[True, False])
    if len(problem_new):
        # lines of one multi-line error (e.g. a stack trace) start in the same second: keep one entry per event
        key = problem_new["first_seen"].dt.floor("s").astype(str) + "|" + problem_new["services"]
        related = key.map(key.value_counts()).astype(int)
        # show the most telling line of each event (an error message, not a code line of the trace)
        telling = problem_new["template"].astype(str).str.contains(INFORMATIVE, case=False, regex=True).astype(int)
        code = problem_new["template"].astype(str).str.match(CODE_LINE).astype(int)
        problem_new = problem_new.assign(related_types=related.values - 1, _rank=telling - code)
        problem_new = (problem_new.assign(_key=key.values).sort_values(["_key", "_rank"], ascending=[True, False])
                       .drop_duplicates("_key").sort_values("first_seen"))
    else:
        problem_new = problem_new.assign(related_types=pd.Series(dtype="int64"))
    out = {
        "templates": int(len(stats)),
        "has_normal_source": has_normal,
        "rules": {"rare_max_count": RARE_MAX_COUNT, "new_after_fraction": NEW_AFTER_FRACTION,
                  "burst_factor": BURST_FACTOR, "burst_min_count": BURST_MIN_COUNT},
        "frequent": _records(stats, cols, 15),
        "rare": _records(stats[stats["is_rare"]], cols, 30),
        "new": _records(stats[stats["is_new"]].sort_values("first_seen"), cols, 30),
        "unseen_in_normal": _records(stats[stats["unseen_in_normal"]].sort_values("first_seen"), cols, 30),
        "bursts": _records(bursts, ["template_id", "template", "hour", "count", "typical_per_hour"], 30),
        "new_problem_types": _records(problem_new, cols + ["related_types"], 30),
    }
    OUT.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    state["patterns_path"] = str(OUT)
    state["patterns_summary"] = {"templates": out["templates"], "rare": int(stats["is_rare"].sum()),
                                 "new": int(stats["is_new"].sum()), "unseen_in_normal": int(stats["unseen_in_normal"].sum()),
                                 "bursts": int(len(bursts)), "new_problem": int(len(problem_new))}
    print(f"  {state['patterns_summary']}")
    return state


if __name__ == "__main__":
    run({})
