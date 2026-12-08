"""Prediction Agent: predicts which entities (VMs) are likely to fail, from their EARLY events only, and explains why.

How it works (labels are never used for the prediction):
  1. For every entity (e.g. an OpenStack VM) take only its first EARLY_EVENTS log events - what is known shortly after
     it starts, before its lifecycle is over.
  2. Early features: number of early events, time they took, longest gap between two events, errors, warnings,
     distinct event types.
  3. An Isolation Forest learns what a healthy early lifecycle looks like from entities of the normal runs only
     (all entities if the data has no normal source).
  4. Risk score per entity, compared with normal entities: High above the 99th percentile of normal scores,
     Medium above the 95th, else Low.
  5. Explanation = the early features furthest from normal, e.g. "first 12 events took 35.5 s (normal ≈ 13.8 s)".
  6. Prediction time = time of the last early event; lead time = how long before the entity's last event that was.
Service risk: for every service, the expected risk for the next period from its findings, early warnings and trends.
Validation (only when labels exist): how many labelled failures were predicted High, ranked, with lead time.

Reads   logs.parquet, findings.json, trends.json, patterns.json (optional)
Writes  data/processed/predictions.json
Run alone:  python -m agents.prediction
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from agents.io_utils import PATHS, load_df

PROC = Path(PATHS["logs"]).parent
OUT = PROC / "predictions.json"
EARLY_EVENTS = 12
MIN_EVENTS = 5
FEATURES = {"n_early": "early events", "early_span_s": "time for the first events (s)",
            "max_gap_s": "longest gap between two events (s)", "errors": "error lines",
            "warnings": "warning lines", "event_types": "distinct event types"}


def _load_json(name):
    p = PROC / name
    try:
        return json.loads(p.read_text()) if p.exists() else None
    except Exception:
        return None


def early_features(logs: pd.DataFrame) -> pd.DataFrame:
    v = logs.dropna(subset=["instance_id"]).sort_values("timestamp")
    v = v.assign(_rank=v.groupby("instance_id").cumcount())
    e = v[v["_rank"] < EARLY_EVENTS]
    lv = e["level"].astype(str).str.upper()
    e = e.assign(_err=lv.isin(["ERROR", "CRITICAL", "FATAL"]), _warn=lv.isin(["WARNING", "WARN"]),
                 _gap=e.groupby("instance_id")["timestamp"].diff().dt.total_seconds())
    f = e.groupby("instance_id").agg(
        n_early=("_rank", "size"),
        early_span_s=("timestamp", lambda t: (t.max() - t.min()).total_seconds()),
        max_gap_s=("_gap", "max"), errors=("_err", "sum"), warnings=("_warn", "sum"),
        event_types=("template_id", "nunique"), source=("source", "first"),
        services=("service", lambda s: ", ".join(sorted(s.astype(str).unique()))),
        first_ts=("timestamp", "min"), predicted_at=("timestamp", "max"))
    f["last_ts"] = v.groupby("instance_id")["timestamp"].max()
    f["total_events"] = v.groupby("instance_id").size()
    if "label" in v:
        f["label"] = v.groupby("instance_id")["label"].max().fillna(0).astype(int)
    return f[f["n_early"] >= MIN_EVENTS].fillna({"max_gap_s": 0.0})


def entity_risk(f: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    from sklearn.ensemble import IsolationForest

    cols = list(FEATURES)
    X = np.log1p(f[cols].astype(float).clip(lower=0))
    src = f["source"].astype(str).str.lower()
    normal = src.str.contains("normal") & ~src.str.contains("abnormal")
    train = normal if normal.sum() >= 50 and (~normal).sum() > 0 else pd.Series(True, index=f.index)
    model = IsolationForest(n_estimators=300, random_state=0).fit(X[train])
    score = -model.score_samples(X)
    hi, med = np.quantile(score[train.values], [0.99, 0.95])
    f = f.assign(risk_score=score)
    f["risk"] = np.where(score > hi, "High", np.where(score > med, "Medium", "Low"))
    # 0-100 scale for display: normal median -> 0, High line -> 70
    base = float(np.median(score[train.values]))
    f["risk_pct"] = np.clip((score - base) / max(hi - base, 1e-9) * 70, 0, 100).round(0).astype(int)
    norm = f.loc[train, cols].astype(float).median()
    reasons = []
    for _, r in f.iterrows():
        parts = []
        for c in cols:
            n, x = float(norm[c]), float(r[c])
            ratio = (x + 1) / (n + 1)
            if ratio >= 1.5 or (c in ("errors", "warnings") and x > n):
                parts.append((ratio, f"{FEATURES[c]}: {x:.3g} (normal ≈ {n:.3g})"))
        parts.sort(reverse=True)
        reasons.append("; ".join(p for _, p in parts[:3]) or "unusual combination of early events")
    f["reason"] = reasons
    info = {"trained_on": "normal runs only" if bool(train.sum() != len(f)) else "all entities (no normal source)",
            "entities_trained": int(train.sum()), "high_threshold": round(float(hi), 4),
            "medium_threshold": round(float(med), 4), "normal_medians": {c: round(float(norm[c]), 3) for c in cols}}
    f["in_training"] = train.values
    return f, info


def service_risk(logs: pd.DataFrame, findings: list, trends: list, problems: list) -> list[dict]:
    """Expected risk per service for the next period, from what the other agents found (most recent first)."""
    out = []
    end = logs["timestamp"].max()
    for svc in sorted(logs["service"].astype(str).unique()):
        fs = [f for f in findings if svc in str(f.get("service", "")) and not f.get("is_benign_noise")]
        recent = [f for f in fs if pd.Timestamp(f["window_start"]) >= end - pd.Timedelta(hours=6)]
        tr = [t for t in trends if t["service"] == svc]
        pr = [p for p in problems if svc in str(p.get("services", ""))]
        pts = 0
        why = []
        if any(f["severity"] == "High" for f in recent):
            pts += 40; why.append(f"{sum(f['severity'] == 'High' for f in recent)} high-severity finding(s) in the last 6 h")
        elif recent:
            pts += 20; why.append(f"{len(recent)} finding(s) in the last 6 h")
        if any(f["status"] == "confirmed incident" for f in fs):
            pts += 20; why.append("a confirmed incident in this period")
        if tr:
            pts += 25; why.append(f"rising trend: {tr[0]['label']}")
        if pr:
            pts += 15; why.append(f"{len(pr)} new problem type(s)")
        out.append({"service": svc, "risk": "High" if pts >= 50 else "Medium" if pts >= 20 else "Low",
                    "points": pts, "why": why or ["no recent findings, trends or new problem types"],
                    "findings": len(fs)})
    return sorted(out, key=lambda r: -r["points"])


def run(state: dict | None = None) -> dict:
    state = dict(state or {})
    logs = load_df(state.get("logs_path", PATHS["logs"]))
    logs["timestamp"] = pd.to_datetime(logs["timestamp"], format="mixed", errors="coerce")
    logs = logs.dropna(subset=["timestamp"])
    findings = (_load_json("findings.json") or {}).get("findings", [])
    trends = (_load_json("trends.json") or {}).get("trends", [])
    problems = (_load_json("patterns.json") or {}).get("new_problem_types", [])
    out = {"method": f"Isolation Forest on each entity's first {EARLY_EVENTS} events, trained on normal runs",
           "early_events": EARLY_EVENTS, "entities": [], "service_risk": service_risk(logs, findings, trends, problems)}

    f = early_features(logs) if "instance_id" in logs and logs["instance_id"].notna().any() else pd.DataFrame()
    if len(f) >= 20:
        f, info = entity_risk(f)
        out["model"] = info
        f["lead_time_s"] = (f["last_ts"] - f["predicted_at"]).dt.total_seconds().round(1)
        f = f.sort_values("risk_score", ascending=False)
        keep = f[f["risk"] != "Low"].head(200)
        out["entities"] = [{
            "entity_id": i, "risk": r["risk"], "risk_score": round(float(r["risk_score"]), 4), "risk_pct": int(r["risk_pct"]),
            "reason": r["reason"], "services": r["services"], "source": r["source"],
            "first_seen": str(r["first_ts"]), "predicted_at": str(r["predicted_at"]),
            "lead_time_s": float(r["lead_time_s"]), "early_events": int(r["n_early"]),
            "total_events": int(r["total_events"]), "in_training": bool(r["in_training"])}
            for i, r in keep.iterrows()]
        out["counts"] = f["risk"].value_counts().to_dict()
        # validation, only if labels exist: entities outside the training runs
        if "label" in f and f["label"].sum() > 0:
            test = f[~f["in_training"]] if (~f["in_training"]).any() else f
            lab = test[test["label"] == 1]
            ranks = [int(np.where(test.index == i)[0][0]) + 1 for i in lab.index]
            hi = test[test["risk"] == "High"]
            tp = int((hi["label"] == 1).sum())
            out["validation"] = {
                "evaluated_on": f"{len(test)} entities outside the training runs",
                "labelled_failures": int(len(lab)), "predicted_high": int(len(hi)),
                "failures_predicted_high": tp,
                "precision_high": round(tp / len(hi), 3) if len(hi) else None,
                "recall_high": round(tp / len(lab), 3) if len(lab) else None,
                "failure_ranks": sorted(ranks),
                "median_lead_time_s": float(lab["lead_time_s"].median()) if len(lab) else None,
                "note": "Prediction uses only each entity's first events; labels are used only for this check."}
    else:
        out["note"] = "No entity IDs with enough events in this dataset – only service-level risk is predicted."
    OUT.write_text(json.dumps(out, indent=2, default=str))
    v = out.get("validation", {})
    state["predictions_path"] = str(OUT)
    state["prediction_summary"] = {"high": out.get("counts", {}).get("High", 0), "medium": out.get("counts", {}).get("Medium", 0),
                                   "services_high": sum(s["risk"] == "High" for s in out["service_risk"]),
                                   "failures_predicted_high": v.get("failures_predicted_high"),
                                   "labelled_failures": v.get("labelled_failures")}
    print(f"  {state['prediction_summary']}")
    return state


if __name__ == "__main__":
    run({})
