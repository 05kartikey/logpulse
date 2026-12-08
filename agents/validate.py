"""Validation Agent (P4): scores the Anomaly Agent against ground-truth labels, when a dataset has them.

Labels are used ONLY here, never by the detectors.
- Entity labels (e.g. OpenStack anomaly_labels.txt): was each failed entity flagged? how early? false alarms?
- Line labels (e.g. BGL): do flagged time windows contain labelled abnormal lines?

Reads   logs.parquet, instance_features.parquet, anomalies.json
Writes  data/processed/validation.json
Run alone:  python -m agents.validate
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from agents.io_utils import PATHS, load_df

OUT = Path(PATHS["logs"]).parent / "validation.json"
ANOM = Path(PATHS["logs"]).parent / "anomalies.json"


def _prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"true_positives": tp, "false_positives": fp, "missed": fn,
            "precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3)}


def run(state: dict | None = None) -> dict:
    state = dict(state or {})
    logs = load_df(state.get("logs_path", PATHS["logs"]))
    if not pd.api.types.is_datetime64_any_dtype(logs["timestamp"]):
        logs["timestamp"] = pd.to_datetime(logs["timestamp"])
    anomalies = json.loads(ANOM.read_text(encoding="utf-8")) if ANOM.exists() else {"episodes": []}
    eps = anomalies.get("episodes", [])
    out: dict = {"labels_available": bool("label" in logs and logs["label"].sum() > 0)}

    if not out["labels_available"]:
        out["note"] = "This dataset has no ground-truth labels, so detections are reported but cannot be scored."
        OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
        state.update({"validation_path": str(OUT), "validation": out})
        return state

    # ---------- entity-level (e.g. OpenStack failed VM instances)
    ent_lab = logs[logs["instance_id"].notna()].groupby("instance_id")["label"].max()
    labelled = set(ent_lab[ent_lab == 1].index)
    if labelled:
        flagged = {e["entity_id"] for e in eps if e["type"] == "entity"}
        try:
            inst = load_df(PATHS["instances"])
            scored = set(inst.loc[inst["n_events"] >= 3, "instance_id"])
        except FileNotFoundError:
            scored = set(ent_lab.index)
        # judge on the part of the data that contains failures (e.g. the abnormal file), not on training data
        src = logs.groupby("instance_id")["source"].first()
        test = {i for i in scored if str(src.get(i, "")) != "normal"} or scored
        tp = len(flagged & labelled & test)
        fp = len((flagged & test) - labelled)
        fn = len((labelled & test) - flagged)
        ent_max_ts = logs[logs["instance_id"].notna()].groupby("instance_id")["timestamp"].max()
        rows = []
        for ent in sorted(labelled & test):
            e = next((x for x in eps if x["type"] == "entity" and x["entity_id"] == ent), None)
            rows.append({"entity_id": ent, "detected": e is not None,
                         "first_warning": e.get("first_warning") if e else None,
                         "failure_time": str(ent_max_ts.get(ent)),
                         "lead_time_s": e.get("lead_time_s") if e else None,
                         "reason": e.get("reason") if e else None})
        leads = [r["lead_time_s"] for r in rows if r["lead_time_s"] is not None]
        out["entity_level"] = {
            "evaluated_on": f"{len(test)} entities ({'non-training data' if test != scored else 'all data'})",
            "labelled_failures": len(labelled & test), **_prf(tp, fp, fn),
            "median_lead_time_s": round(float(pd.Series(leads).median()), 1) if leads else None,
            "failures": rows,
        }

    # ---------- line / window level (e.g. BGL per-line labels)
    lab_lines = logs[logs["label"] == 1]
    win_eps = [e for e in eps if e["type"] == "time_window"]
    if len(lab_lines) and not labelled:  # per-line labels (e.g. BGL), not labels inherited from entities
        bad_windows = set(zip(lab_lines["service"].astype(str), lab_lines["timestamp"].dt.floor("1min")))
        hit_eps = [e for e in win_eps if e.get("label")]
        covered = set()
        for e in win_eps:
            s, t0, t1 = e["service"], pd.Timestamp(e["start"]), pd.Timestamp(e["end"])
            covered |= {(svc, t) for svc, t in bad_windows if svc == s and t0 <= t < t1}
        out["window_level"] = {
            "episodes": len(win_eps), "episodes_with_labelled_lines": len(hit_eps),
            "episode_precision": round(len(hit_eps) / len(win_eps), 3) if win_eps else 0.0,
            "labelled_minutes": len(bad_windows), "labelled_minutes_covered": len(covered),
            "minute_recall": round(len(covered) / len(bad_windows), 3) if bad_windows else 0.0,
        }

    OUT.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    state.update({"validation_path": str(OUT), "validation": out})
    return state


if __name__ == "__main__":
    print(json.dumps(run()["validation"], indent=2, default=str))
