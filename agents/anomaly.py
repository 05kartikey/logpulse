"""Anomaly Detection Agent (P4) — generic, works on any parsed dataset.

Two detectors, both learn "normal" from the data itself (labels are never used here):

1. Time-window detector (statistical)
   Per service and minute, compares error rate, warning rate, log volume, HTTP 5xx, response time and
   operation duration with a rolling baseline of the previous 60 minutes (z-scores from the Metrics Agent).
   A window is flagged when a signal is > 3 sigma and repeats in 2 of 3 minutes (or one huge spike > 6 sigma).
   Neighbouring flagged minutes are merged into episodes.

2. Entity detector (ML, Isolation Forest)
   For entities such as VM instances, HDFS blocks or app IDs: learns the normal shape of an entity's
   lifecycle (event counts, errors, warnings, duration, rare events, template mix) and flags entities that
   deviate. If the data has a "normal" source (e.g. openstack_normal*.log), the model is trained ONLY on it.

Every anomaly carries a plain-English reason, the time of its first warning sign, and evidence log lines.

Reads   data/processed/logs.parquet, windows.parquet, instance_features.parquet
Writes  data/processed/anomalies.json
Run alone:  python -m agents.anomaly
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from agents.io_utils import PATHS, load_df

OUT = Path(PATHS["logs"]).parent / "anomalies.json"
Z_THRESHOLD = 3.0
BIG_SPIKE = 6.0
MIN_ENTITY_EVENTS = 3
MAX_WINDOW_EPISODES = 60
SEVERE = {"ERROR", "CRITICAL", "FATAL"}

WINDOW_SIGNALS = {
    "error_rate_z": "error rate",
    "warn_rate_z": "warning rate",
    "log_count_z": "log volume",
    "http_5xx_z": "HTTP 5xx errors",
    "resp_p95_z": "response time (p95)",
    "op_seconds_mean_z": "operation duration",
}


# ------------------------------------------------------------------ helpers
def _evidence(logs: pd.DataFrame, rare: set, n: int = 5) -> list[str]:
    """Most telling lines: errors first, then warnings, then rare events; one line per template."""
    if logs.empty:
        return []
    d = logs.copy()
    d["prio"] = np.select(
        [d["level"].isin(SEVERE), d["level"].eq("WARNING"), d["template_id"].isin(rare)], [0, 1, 2], 3)
    d = d.sort_values(["prio", "timestamp"]).drop_duplicates("template_id").head(n)
    return [f"{t:%Y-%m-%d %H:%M:%S} {lv} {svc}: {msg[:240]}"
            for t, lv, svc, msg in zip(d["timestamp"], d["level"], d["service"], d["message"])]


def _rare_templates(logs: pd.DataFrame, ref_mask: pd.Series) -> set:
    """Templates that are rare (<= 3 times) or never seen in the reference (normal) data."""
    ref_counts = logs.loc[ref_mask, "template_id"].value_counts()
    all_counts = logs["template_id"].value_counts()
    unseen = set(all_counts.index) - set(ref_counts.index)
    rare = set(all_counts[all_counts <= 3].index)
    return unseen | rare


# ------------------------------------------------------------------ detector 1: time windows
def window_anomalies(w: pd.DataFrame, logs: pd.DataFrame, rare: set) -> list[dict]:
    cols = [c for c in WINDOW_SIGNALS if c in w]
    if not cols or w.empty:
        return []
    w = w.sort_values(["source", "service", "window_start"]).copy()
    z = w[cols].clip(lower=0).fillna(0)
    # ignore tiny absolute changes (e.g. 1 error in a quiet minute)
    if "error_rate_z" in z:
        z.loc[w["error_count"] < 2, "error_rate_z"] = 0
    if "warn_rate_z" in z:
        z.loc[w["warn_count"] < 2, "warn_rate_z"] = 0
    w["score_z"] = z.max(axis=1)
    w["top_signal"] = z.idxmax(axis=1)
    w["hit"] = w["score_z"] >= Z_THRESHOLD
    w["persist"] = w.groupby(["source", "service"])["hit"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    w["flag"] = (w["hit"] & (w["persist"] >= 2)) | (w["score_z"] >= BIG_SPIKE)
    flagged = w[w["flag"]]
    if flagged.empty:
        return []

    episodes = []
    empty_logs = logs.iloc[0:0]
    by_ss = {k: g for k, g in logs.groupby([logs["source"].astype(str), logs["service"].astype(str)], sort=False)}
    for (src, svc), g in flagged.groupby(["source", "service"]):
        g = g.sort_values("window_start")
        gap = g["window_start"].diff().dt.total_seconds().fillna(0) > 180
        ss_logs = by_ss.get((str(src), str(svc)), empty_logs)
        for _, ep in g.groupby(gap.cumsum()):
            start, end = ep["window_start"].min(), ep["window_start"].max() + pd.Timedelta(minutes=1)
            peak = ep.loc[ep["score_z"].idxmax()]
            signals = sorted({WINDOW_SIGNALS[s] for s in ep["top_signal"]})
            lines = ss_logs[(ss_logs["timestamp"] >= start) & (ss_logs["timestamp"] < end)] if len(ss_logs) else ss_logs
            new_events = lines.loc[lines["template_id"].isin(rare), "template"].drop_duplicates().head(2).tolist()
            reason = f"{WINDOW_SIGNALS[peak['top_signal']]} {peak['score_z']:.1f}σ above its 60-min baseline"
            if len(signals) > 1:
                reason += f"; also {', '.join(s for s in signals if s != WINDOW_SIGNALS[peak['top_signal']])}"
            if new_events:
                reason += f"; rare event: '{new_events[0][:80]}'"
            first_warn = lines.loc[lines["level"].isin(SEVERE | {"WARNING"}), "timestamp"].min()
            episodes.append({
                "type": "time_window", "source": str(src), "service": str(svc), "entity_id": None,
                "start": str(start), "end": str(end), "minutes": int(len(ep)),
                "score": round(float(min(1.0, peak["score_z"] / 10)), 3), "peak_sigma": round(float(peak["score_z"]), 2),
                "signals": signals, "reason": reason,
                "first_warning": None if pd.isna(first_warn) else str(first_warn),
                "evidence": _evidence(lines, rare),
                "label": int(lines["label"].max()) if "label" in lines and len(lines) else 0,
            })
    episodes.sort(key=lambda e: -e["score"])
    return episodes[:MAX_WINDOW_EPISODES]


# ------------------------------------------------------------------ detector 2: entities
def entity_anomalies(inst: pd.DataFrame, logs: pd.DataFrame, rare: set) -> tuple[list[dict], dict]:
    if inst is None or inst.empty:
        return [], {"used": False, "why": "no entity IDs in this dataset"}
    inst = inst[inst["n_events"] >= MIN_ENTITY_EVENTS].copy()
    if len(inst) < 20:
        return [], {"used": False, "why": f"only {len(inst)} entities with >= {MIN_ENTITY_EVENTS} events"}
    from sklearn.ensemble import IsolationForest

    ent_logs = logs[logs["instance_id"].isin(inst["instance_id"])]
    rare_cnt = ent_logs[ent_logs["template_id"].isin(rare)].groupby("instance_id").size()
    inst["n_rare_events"] = inst["instance_id"].map(rare_cnt).fillna(0)
    feats = [c for c in inst.columns if c.startswith("cnt_")] + [
        c for c in ["n_events", "n_errors", "n_warnings", "n_templates", "n_services", "duration_s",
                    "max_op_seconds", "n_rare_events"] if c in inst]
    X = inst[feats].astype(float).fillna(0)
    X = np.log1p(X.clip(lower=0))

    has_normal_source = inst["source"].astype(str).str.contains("normal").any() and \
        inst["source"].astype(str).str.contains("abnormal").any()
    train_mask = inst["source"].astype(str).eq("normal") if has_normal_source else pd.Series(True, index=inst.index)
    model = IsolationForest(n_estimators=200, contamination="auto", random_state=42)
    model.fit(X[train_mask])
    raw = -model.score_samples(X)  # higher = more anomalous
    train_scores = raw[train_mask.values]
    threshold = float(np.quantile(train_scores, 0.995))  # top 0.5% of normal behaviour = alert line
    inst["if_score"] = raw
    # extreme durations (e.g. a VM that takes 80 s to spawn when normal is 20 s): robust z vs the normal reference
    slow = pd.Series(False, index=inst.index)
    for f in [c for c in ["max_op_seconds", "duration_s"] if c in inst]:
        ref_f = inst.loc[train_mask, f].astype(float)
        med_f = ref_f.median()
        mad = 1.4826 * (ref_f - med_f).abs().median()
        spread_f = max(mad, 0.05 * abs(med_f), 1e-6)
        slow |= (inst[f].astype(float) - med_f) / spread_f > 8
    inst["slow"] = slow
    # only trust an ML alert when at least one feature is clearly outside the normal 10-90% range
    ref_all = inst.loc[train_mask, feats].astype(float)
    rng = (ref_all.quantile(0.9) - ref_all.quantile(0.1)).replace(0, 1.0)
    inst["max_dev"] = ((inst[feats].astype(float) - ref_all.median()).abs() / rng).max(axis=1)
    inst["flag"] = (((inst["if_score"] > threshold) & (inst["max_dev"] > 1.0))
                    | ((inst["n_rare_events"] > 0) & (inst["n_errors"] + inst["n_warnings"] > 0))
                    | inst["slow"])
    lo, hi = raw.min(), raw.max()
    inst["score"] = (raw - lo) / (hi - lo + 1e-9)
    inst.loc[inst["flag"], "score"] = inst.loc[inst["flag"], "score"].clip(lower=0.5)

    ref = inst.loc[train_mask, feats]
    med, spread = ref.median(), ref.quantile(0.9) - ref.quantile(0.1) + 1e-9
    by_ent = {k: g.sort_values("timestamp") for k, g in ent_logs.groupby("instance_id", sort=False)}
    tmpl_map = logs.drop_duplicates("template_id").set_index("template_id")["template"].to_dict()
    out = []
    for _, row in inst[inst["flag"]].sort_values("score", ascending=False).head(150).iterrows():
        lines = by_ent[row["instance_id"]]
        dev = ((row[feats] - med) / spread).abs().sort_values(ascending=False)
        top = [f for f in dev.index[:3] if dev[f] > 0.5]
        parts = []
        for f in top:
            name = f.replace("cnt_", "event ") if f.startswith("cnt_") else f.replace("_", " ")
            if f.startswith("cnt_"):
                tmpl = tmpl_map.get(f[4:])
                name = f"'{tmpl[:60]}'" if tmpl else name
            parts.append(f"{name}: {row[f]:g} (normal ≈ {med[f]:g})")
        if row["n_rare_events"] > 0:
            parts.insert(0, f"{int(row['n_rare_events'])} rare/unseen events")
        if row["slow"]:
            if "max_op_seconds" in row and row["max_op_seconds"] > med.get("max_op_seconds", 0) * 2:
                parts.insert(0, f"very slow operation: {row['max_op_seconds']:g} s (normal ≈ {med['max_op_seconds']:g} s)")
            else:
                parts.insert(0, f"lifecycle took {row['duration_s']:g} s (normal ≈ {med.get('duration_s', 0):g} s)")
        warn_lines = lines[lines["level"].isin(SEVERE | {"WARNING"}) | lines["template_id"].isin(rare)]
        first_warn = warn_lines["timestamp"].min() if len(warn_lines) else pd.NaT
        end = lines["timestamp"].max()
        out.append({
            "type": "entity", "source": str(row["source"]), "service": ", ".join(sorted(lines["service"].unique()))[:80],
            "entity_id": str(row["instance_id"]), "start": str(lines["timestamp"].min()), "end": str(end),
            "score": round(float(row["score"]), 3), "signals": ["entity behaviour"],
            "reason": "Unusual lifecycle vs normal entities — " + ("; ".join(parts) if parts else "rare combination of events"),
            "first_warning": None if pd.isna(first_warn) else str(first_warn),
            "lead_time_s": None if pd.isna(first_warn) else round((end - first_warn).total_seconds(), 1),
            "evidence": _evidence(lines, rare),
            "label": int(row.get("label", 0)),
        })
    info = {"used": True, "entities_scored": int(len(inst)), "trained_on": "normal source only" if has_normal_source
            else "all entities (no labels used)", "threshold": round(threshold, 4), "flagged": int(inst["flag"].sum())}
    return out, info


# ------------------------------------------------------------------ agent entry point
def run(state: dict | None = None) -> dict:
    state = dict(state or {})
    logs = load_df(state.get("logs_path", PATHS["logs"]))
    if not pd.api.types.is_datetime64_any_dtype(logs["timestamp"]):
        logs["timestamp"] = pd.to_datetime(logs["timestamp"])
    w = load_df(state.get("windows_path", PATHS["windows"]))
    if not pd.api.types.is_datetime64_any_dtype(w["window_start"]):
        w["window_start"] = pd.to_datetime(w["window_start"])
    inst_path = state["instances_path"] if "instances_path" in state else PATHS["instances"]
    try:
        inst = load_df(inst_path) if inst_path else None
    except FileNotFoundError:
        inst = None
    if "label" not in logs:
        logs["label"] = 0

    src = logs["source"].astype(str)
    ref_mask = src.eq("normal") if src.eq("normal").any() and src.eq("abnormal").any() else pd.Series(True, index=logs.index)
    rare = _rare_templates(logs, ref_mask)

    win_eps = window_anomalies(w, logs, rare)
    ent_eps, ent_info = entity_anomalies(inst, logs, rare)
    episodes = sorted(ent_eps + win_eps, key=lambda e: -e["score"])
    for i, e in enumerate(episodes, 1):
        e["episode_id"] = i
    result = {
        "summary": {
            "window_episodes": len(win_eps), "entity_anomalies": len(ent_eps),
            "rare_templates": len(rare), "entity_model": ent_info,
            "method": "rolling z-score per service (3σ, 2 of 3 minutes) + Isolation Forest on entity lifecycles",
        },
        "episodes": episodes,
    }
    OUT.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    state.update({"anomalies_path": str(OUT), "anomaly_summary": result["summary"]})
    return state


if __name__ == "__main__":
    s = run()
    print(json.dumps(s["anomaly_summary"], indent=2))
