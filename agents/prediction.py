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
Service forecasts: for every service and metric (warning+error share, warning+error lines, p95 response time,
operation duration) a straight line is fitted to the last FORECAST_POINTS buckets; threshold = normal level + 3
robust sigmas. It reports "above threshold now", "will cross within N hours" (within FORECAST_HORIZON_H), "rising"
or "stable", with slope per hour and R².
Resource saturation: memory / disk / vCPU use as % of capacity from the hosts' resource reports (OpenStack
"Final resource view" lines), latest level and a forecast towards 85%; over 100% = overcommitted.
Early-warning windows: minutes whose strongest signal is 2-3 sigma - unusual, but below the 3-sigma alert line.
Service risk: for every service, the expected risk for the next period from its findings, confirmed incidents,
rising trends, new problem types, forecasts, early-warning windows and recurring problems (Correlation Agent).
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
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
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
    vg = v.groupby("instance_id")
    agg_spec = {"last_ts": ("timestamp", "max"), "total_events": ("timestamp", "size")}
    if "label" in v:
        agg_spec["label"] = ("label", "max")
    v_meta = vg.agg(**agg_spec)
    if "label" in v_meta:
        v_meta["label"] = v_meta["label"].fillna(0).astype(int)
    f = f.join(v_meta)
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
    reasons = ["within normal early range"] * len(f)
    non_low = np.flatnonzero(f["risk"].to_numpy() != "Low")
    vals = f[cols].to_numpy(dtype=float)
    norm_arr = norm.to_numpy(dtype=float)
    for idx_pos in non_low:
        parts = []
        row_v = vals[idx_pos]
        for ci, c in enumerate(cols):
            n, x = float(norm_arr[ci]), float(row_v[ci])
            ratio = (x + 1) / (n + 1)
            if ratio >= 1.5 or (c in ("errors", "warnings") and x > n):
                parts.append((ratio, f"{FEATURES[c]}: {x:.3g} (normal ≈ {n:.3g})"))
        parts.sort(reverse=True)
        reasons[idx_pos] = "; ".join(p for _, p in parts[:3]) or "unusual combination of early events"
    f["reason"] = reasons
    info = {"trained_on": "normal runs only" if bool(train.sum() != len(f)) else "all entities (no normal source)",
            "entities_trained": int(train.sum()), "high_threshold": round(float(hi), 4),
            "medium_threshold": round(float(med), 4), "normal_medians": {c: round(float(norm[c]), 3) for c in cols}}
    f["in_training"] = train.values
    return f, info


# ------------------------------------------------------------------ service forecasts (metric trajectories)
FORECAST_POINTS = 12          # fit the last 12 buckets of each series
FORECAST_HORIZON_H = 6        # report a threshold crossing expected within 6 hours
PRE_ALERT_Z = (2.0, 3.0)      # "early-warning window": a signal between 2 and 3 sigma (just below the alert line)
FORECAST_METRICS = {"problem_rate": ("warning + error share", 0.01), "problem_lines": ("warning + error lines", 2.0),
                    "resp_p95": ("p95 response time (s)", 0.05), "op_seconds_mean": ("operation duration (s)", 0.5)}


def forecast_series(y: pd.Series, threshold: float, minutes: int, horizon_h: float = FORECAST_HORIZON_H) -> dict:
    """Straight-line forecast of one metric series (index = time, one value per bucket of `minutes`).
    Returns the current fitted value, slope per hour, R², the value expected in `horizon_h` hours and,
    if it is rising towards `threshold`, the estimated hours until it crosses it."""
    y = y.dropna().astype(float).tail(FORECAST_POINTS)
    if len(y) < 6:
        return {"status": "not enough data"}
    t = np.arange(len(y), dtype=float)
    slope, icpt = (float(v) for v in np.polyfit(t, y.to_numpy(), 1))
    fit = slope * t + icpt
    ss = ((y - y.mean()) ** 2).sum()
    r2 = float(1 - ((y.to_numpy() - fit) ** 2).sum() / ss) if ss > 0 else 0.0
    per_hour = slope * 60 / minutes
    now = float(fit[-1])
    out = {"current": round(float(y.iloc[-1]), 4), "fitted_now": round(now, 4), "slope_per_hour": round(per_hour, 5),
           "r2": round(r2, 3), "threshold": round(float(threshold), 4),
           "expected_in_horizon": round(now + per_hour * horizon_h, 4), "horizon_h": horizon_h, "eta_hours": None}
    if y.iloc[-1] >= threshold:
        out["status"] = "above threshold now"
    elif per_hour > 0 and r2 >= 0.5:
        eta = (threshold - now) / per_hour
        out["eta_hours"] = round(eta, 2)
        out["status"] = "will cross within horizon" if eta <= horizon_h else "rising, not within horizon"
    else:
        out["status"] = "stable or falling"
    return out


def service_forecasts(windows: pd.DataFrame) -> list[dict]:
    """Forecast for every (source, service, metric) series; threshold = normal level + 3 robust sigmas."""
    from agents.trends import service_series

    out = []
    for (src, svc), (sr, minutes) in service_series(windows).items():
        for metric, (label, floor) in FORECAST_METRICS.items():
            if metric not in sr or sr[metric].notna().sum() < 6:
                continue
            x = sr[metric].astype(float)
            med = float(x.median())
            mad = float((x - med).abs().median()) * 1.4826
            thr = med + max(3 * mad, floor)
            fc = forecast_series(x, thr, minutes)
            if "current" not in fc:
                continue
            out.append({"source": src, "service": svc, "metric": metric, "label": label, "bucket_minutes": minutes,
                        "normal": round(med, 4), **fc})
    order = {"above threshold now": 0, "will cross within horizon": 1, "rising, not within horizon": 2,
             "stable or falling": 3}
    return sorted(out, key=lambda r: (order.get(r["status"], 9), r.get("eta_hours") or 1e9))


# ------------------------------------------------------------------ resource saturation
SATURATION_PCT = 85.0
RESOURCE_RX = {  # (label, used pattern, total pattern) read from resource reports in the messages
    "memory_used_pct": ("memory used (% of physical)", r"used_ram=(\d+(?:\.\d+)?)MB", r"phys_ram=(\d+(?:\.\d+)?)MB"),
    "disk_used_pct": ("disk used (% of physical)", r"used_disk=(\d+(?:\.\d+)?)GB", r"phys_disk=(\d+(?:\.\d+)?)GB"),
    "vcpu_used_pct": ("vCPUs used (% of total)", r"used_vcpus=(\d+(?:\.\d+)?)", r"total_vcpus=(\d+(?:\.\d+)?)"),
}


def resource_utilisation(logs: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    """Memory / disk / vCPU use as % of capacity from the hosts' resource reports, per run and host:
    the latest level and a forecast towards SATURATION_PCT. Over 100% = overcommitted."""
    from agents.trends import bucket_minutes

    msg = logs["message"].astype(str)
    rep = logs[msg.str.contains("used_ram=|used_disk=|used_vcpus=", regex=True)]
    if rep.empty:
        return [], []
    host = rep["message"].astype(str).str.extract(r"name=([A-Za-z][\w.-]+)")[0].fillna("unknown host")
    rep = rep.assign(_host=host)
    latest, forecasts = [], []
    for (src, h, svc), g in rep.groupby([rep["source"].astype(str), "_host", rep["service"].astype(str)]):
        g = g.sort_values("timestamp")
        minutes = bucket_minutes(g["timestamp"].max() - g["timestamp"].min())
        for metric, (label, used_rx, total_rx) in RESOURCE_RX.items():
            used = pd.to_numeric(g["message"].str.extract(used_rx)[0], errors="coerce")
            total = pd.to_numeric(g["message"].str.extract(total_rx)[0], errors="coerce")
            pct = (used / total.where(total > 0) * 100).dropna()
            if pct.empty:
                continue
            series = pd.Series(pct.values, index=g.loc[pct.index, "timestamp"]).resample(f"{minutes}min").max().dropna()
            now = float(series.iloc[-1])
            latest.append({"source": src, "host": h, "service": svc, "metric": metric, "label": label,
                           "latest_pct": round(now, 1), "peak_pct": round(float(series.max()), 1),
                           "status": "over capacity (overcommitted)" if now > 100 else
                                     "saturated" if now >= SATURATION_PCT else "ok",
                           "reports": int(len(pct)), "last_report": str(g["timestamp"].iloc[-1])[:19]})
            fc = forecast_series(series, SATURATION_PCT, minutes) if len(series) >= 6 else {
                "current": round(now, 2), "threshold": SATURATION_PCT, "status": "above threshold now"
                if now >= SATURATION_PCT else "not enough data", "eta_hours": None, "slope_per_hour": None, "r2": None}
            forecasts.append({"source": src, "service": svc, "metric": metric, "label": f"{label} on {h}",
                              "bucket_minutes": minutes, "normal": round(float(series.median()), 2), **fc})
    return latest, forecasts


def pre_alert_windows(windows: pd.DataFrame) -> dict:
    """Per service: windows whose strongest signal is between 2 and 3 sigma (early warning, not yet an alert),
    in total and in the last hour of each run."""
    zc = [c for c in windows.columns if c.endswith("_z")]
    if not zc:
        return {}
    w = windows.assign(_z=windows[zc].max(axis=1))
    hit = w[(w["_z"] >= PRE_ALERT_Z[0]) & (w["_z"] < PRE_ALERT_Z[1])]
    end = w.groupby(w["source"].astype(str))["window_start"].transform("max")
    recent = hit[hit["window_start"] >= end.loc[hit.index] - pd.Timedelta(hours=1)]
    return {svc: {"total": int((hit["service"].astype(str) == svc).sum()),
                  "last_hour": int((recent["service"].astype(str) == svc).sum())}
            for svc in sorted(w["service"].astype(str).unique())}


def service_risk(logs: pd.DataFrame, findings: list, trends: list, problems: list,
                 forecasts: list | None = None, pre_alerts: dict | None = None,
                 recurring_problems: list | None = None) -> list[dict]:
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
        fc = [f for f in (forecasts or []) if f["service"] == svc and f["status"] in
              ("above threshold now", "will cross within horizon")]
        if fc:
            f0 = fc[0]
            pts += 30
            why.append(f"forecast: {f0['label']} above its threshold now" if f0["status"] == "above threshold now"
                       else f"forecast: {f0['label']} reaches {f0['threshold']} in about {f0['eta_hours']} h")
        pa = (pre_alerts or {}).get(svc, {})
        if pa.get("last_hour", 0) >= 3:
            pts += 10; why.append(f"{pa['last_hour']} early-warning windows (2-3σ) in the last hour")
        rp = [r for r in (recurring_problems or []) if svc in (r.get("origin_services") or r.get("services", []))]
        if rp:
            pts += 15; why.append(f"recurring problem: {rp[0].get('label', rp[0]['signature'])[:70]} "
                                  f"({rp[0]['occurrences']} times)")
        pts = min(pts, 100)
        out.append({"service": svc, "risk": "High" if pts >= 50 else "Medium" if pts >= 20 else "Low",
                    "points": pts, "why": why or ["no recent findings, trends or new problem types"],
                    "findings": len(fs)})
    return sorted(out, key=lambda r: -r["points"])


def run(state: dict | None = None) -> dict:
    state = dict(state or {})
    logs = load_df(state.get("logs_path", PATHS["logs"]))
    if not pd.api.types.is_datetime64_any_dtype(logs["timestamp"]):
        logs["timestamp"] = pd.to_datetime(logs["timestamp"], format="mixed", errors="coerce")
    logs = logs.dropna(subset=["timestamp"])
    findings = (_load_json("findings.json") or {}).get("findings", [])
    trends = (_load_json("trends.json") or {}).get("trends", [])
    problems = (_load_json("patterns.json") or {}).get("new_problem_types", [])
    forecasts, pre_alerts = [], {}
    try:
        w = load_df(state.get("windows_path", PATHS["windows"]))
        if not pd.api.types.is_datetime64_any_dtype(w["window_start"]):
            w["window_start"] = pd.to_datetime(w["window_start"], format="mixed", errors="coerce")
        w = w.dropna(subset=["window_start"])
        forecasts, pre_alerts = service_forecasts(w), pre_alert_windows(w)
    except FileNotFoundError:
        pass
    resources, res_fc = [], []
    try:
        resources, res_fc = resource_utilisation(logs)
    except Exception as e:  # resource reports are optional
        resources = [{"error": f"{type(e).__name__}: {e}"}]
    order = {"above threshold now": 0, "will cross within horizon": 1, "rising, not within horizon": 2}
    forecasts = sorted(res_fc + forecasts, key=lambda r: (order.get(r["status"], 9), r.get("eta_hours") or 1e9))
    rec = (_load_json("correlation.json") or {}).get("recurring", [])
    out = {"method": f"Isolation Forest on each entity's first {EARLY_EVENTS} events, trained on normal runs",
           "early_events": EARLY_EVENTS, "entities": [],
           "service_risk": service_risk(logs, findings, trends, problems, forecasts, pre_alerts, rec),
           "forecasts": forecasts[:60], "pre_alert_windows": pre_alerts, "resources": resources,
           "forecast_rules": {"points": FORECAST_POINTS, "horizon_h": FORECAST_HORIZON_H,
                              "threshold": "normal (median) + 3 robust sigmas (MAD); resources: 85% of capacity",
                              "pre_alert_z": PRE_ALERT_Z}}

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
    OUT.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    v = out.get("validation", {})
    state["predictions_path"] = str(OUT)
    state["prediction_summary"] = {"high": out.get("counts", {}).get("High", 0), "medium": out.get("counts", {}).get("Medium", 0),
                                   "forecast_alerts": sum(f["status"] in ("above threshold now", "will cross within horizon")
                                                          for f in forecasts),
                                   "services_high": sum(s["risk"] == "High" for s in out["service_risk"]),
                                   "failures_predicted_high": v.get("failures_predicted_high"),
                                   "labelled_failures": v.get("labelled_failures")}
    print(f"  {state['prediction_summary']}")
    return state


if __name__ == "__main__":
    run({})
