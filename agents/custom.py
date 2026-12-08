"""Custom Analysis Agent – define your own metric, get anomalies for it.

A metric definition (spec) says:
  WHICH lines   services, levels, text / regex in the message, template IDs
  WHAT to measure per time window
                count  – number of matching lines
                rate   – matching lines / all lines of that service in the window
                mean / p95 / max / sum of a number: a parsed column (response_time, op_seconds, ...)
                or a number pulled out of the message with a regex capture group
  HOW to judge  window size, baseline length (past windows), sigma, persistence (k of 3 windows),
                direction (up / down / both) and an optional fixed threshold

For every window the value is compared with the mean and std of the previous N windows (past only),
so the "normal" level is learned from the data. Until N/3 past windows exist (start of the log, short
logs), the median and MAD of the whole series are used instead. A window is anomalous when it is >= sigma above
(or below) that baseline in k of the last 3 windows, or >= 2*sigma once, or crosses the fixed threshold.
Neighbouring anomalous windows merge into episodes with a reason, an early "first rise" signal and
evidence log lines. Labels are never used.

Specs are saved in data/custom_metrics.json (kept across datasets).
Run alone (all saved specs on the current dataset):  python -m agents.custom
Writes data/processed/custom_anomalies.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset

from agents.io_utils import PATHS, load_df

PROCESSED = Path(PATHS["logs"]).parent
SPECS = PROCESSED.parent / "custom_metrics.json"
OUT = PROCESSED / "custom_anomalies.json"

NUMERIC_COLS = ["response_time", "op_seconds", "used_ram_mb", "used_disk_gb", "used_vcpus", "http_status"]
MEASURES = ["count", "rate", "mean", "p95", "max", "sum"]
WINDOWS = ["1min", "5min", "15min", "1h"]
SEVERE = {"ERROR", "CRITICAL", "FATAL"}

DEFAULT = {
    "name": "My metric", "services": [], "levels": [], "text": "", "regex": False, "templates": [],
    "measure": "count", "value_col": None, "extract_regex": "",
    "window": "1min", "baseline_windows": 60, "sigma": 3.0, "persist": 2, "direction": "up",
    "fixed_threshold": None, "split_by_service": True,
}

PRESETS = {
    "Error lines per window": {"name": "Error lines", "levels": ["ERROR", "CRITICAL", "FATAL"], "measure": "count"},
    "Warning + error share": {"name": "Warning+error share", "levels": ["WARNING", "ERROR", "CRITICAL", "FATAL"],
                              "measure": "rate"},
    "Failure keywords (fail|timeout|refused|exception)": {
        "name": "Failure keywords", "text": "fail|timeout|refused|exception|denied", "regex": True, "measure": "count"},
    "API p95 response time": {"name": "API p95 response time", "value_col": "response_time", "measure": "p95"},
    "Slowest operation (spawn / delete)": {"name": "Operation duration", "value_col": "op_seconds", "measure": "max"},
    "HTTP 5xx responses": {"name": "HTTP 5xx", "text": r"status: 5\d\d", "regex": True, "measure": "count"},
    "OpenStack: 'Unknown base file' warnings": {"name": "Unknown base file", "text": "Unknown base file",
                                                "measure": "count", "window": "5min"},
}


# ------------------------------------------------------------------ spec storage
def load_specs() -> list[dict]:
    try:
        return json.loads(SPECS.read_text(encoding="utf-8")) if SPECS.exists() else []
    except Exception:
        return []


def save_spec(spec: dict) -> None:
    specs = [s for s in load_specs() if s.get("name") != spec.get("name")]
    specs.append({**DEFAULT, **spec})
    SPECS.parent.mkdir(parents=True, exist_ok=True)
    SPECS.write_text(json.dumps(specs, indent=2), encoding="utf-8")


def delete_spec(name: str) -> None:
    SPECS.write_text(json.dumps([s for s in load_specs() if s.get("name") != name], indent=2), encoding="utf-8")


def describe(s: dict) -> str:
    what = []
    if s.get("levels"):
        what.append("level in " + "/".join(s["levels"]))
    if s.get("text"):
        what.append(("matching /" if s.get("regex") else "containing '") + s["text"] + ("/" if s.get("regex") else "'"))
    if s.get("templates"):
        what.append("templates " + ", ".join(s["templates"][:5]))
    if s.get("services"):
        what.append("services " + ", ".join(s["services"][:5]))
    lines = "lines " + (", ".join(what) if what else "(all)")
    m = s.get("measure", "count")
    if m == "count":
        meas = f"number of {lines}"
    elif m == "rate":
        meas = f"share of {lines}"
    else:
        src = f"regex /{s['extract_regex']}/" if s.get("extract_regex") else s.get("value_col")
        meas = f"{m} of {src} over {lines}"
    rule = f"> {s['sigma']}σ vs last {s['baseline_windows']} windows ({s['persist']} of 3)"
    if s.get("fixed_threshold") is not None:
        rule += f" or {'below' if s.get('direction') == 'down' else 'above'} {s['fixed_threshold']}"
    return f"{meas} per {s['window']}" + (", per service" if s.get("split_by_service") else "") + f"; alert when {rule}"


# ------------------------------------------------------------------ computation
def _mask(logs: pd.DataFrame, s: dict) -> pd.Series:
    m = pd.Series(True, index=logs.index)
    if s["services"]:
        m &= logs["service"].astype(str).isin(s["services"])
    if s["levels"]:
        m &= logs["level"].astype(str).str.upper().isin([x.upper() for x in s["levels"]])
    if s["templates"]:
        m &= logs["template_id"].astype(str).isin(s["templates"])
    if s["text"]:
        m &= logs["message"].astype(str).str.contains(s["text"], case=False, regex=bool(s["regex"]), na=False)
    return m


def _values(sub: pd.DataFrame, s: dict):
    if s["measure"] in ("count", "rate"):
        return None
    if s.get("extract_regex"):
        v = sub["message"].astype(str).str.extract(s["extract_regex"], expand=True).iloc[:, 0]
        return pd.to_numeric(v, errors="coerce")
    col = s.get("value_col")
    if not col or col not in sub:
        raise ValueError(f"Measure '{s['measure']}' needs a numeric column or an extract regex.")
    return pd.to_numeric(sub[col], errors="coerce")


def _evidence(lines: pd.DataFrame, n: int = 5) -> list[str]:
    if lines.empty:
        return []
    lv = lines["level"].astype(str).str.upper()
    order = lines.assign(_p=np.where(lv.isin(SEVERE), 0, np.where(lv.str.startswith("WARN"), 1, 2)))
    pick = order.sort_values(["_p", "timestamp"]).head(n).sort_values("timestamp")
    return [f"{str(r.timestamp)[:19]} {r.level} {r.service}: {str(r.message)[:220]}" for r in pick.itertuples()]


def compute(logs: pd.DataFrame, spec: dict | None) -> dict:
    s = {**DEFAULT, **(spec or {})}
    s["sigma"], s["persist"], s["baseline_windows"] = float(s["sigma"]), int(s["persist"]), int(s["baseline_windows"])
    if not pd.api.types.is_datetime64_any_dtype(logs["timestamp"]):
        logs = logs.copy()
        logs["timestamp"] = pd.to_datetime(logs["timestamp"], errors="coerce")
    if logs["timestamp"].isna().any():
        logs = logs.dropna(subset=["timestamp"])
    sub = logs[_mask(logs, s)].copy()
    res = {"spec": s, "description": describe(s), "matched_lines": int(len(sub)),
           "series": pd.DataFrame(), "episodes": [], "note": ""}
    if sub.empty:
        res["note"] = "No log lines match this definition."
        return res
    vals = _values(sub, s)
    if vals is not None:
        sub["_v"] = vals
        sub = sub.dropna(subset=["_v"])
        if sub.empty:
            res["note"] = "Matching lines have no numeric value to measure."
            return res
        res["matched_lines"] = int(len(sub))

    freq, measure, n = s["window"], s["measure"], s["baseline_windows"]
    step = to_offset(freq)
    span = (logs["timestamp"].max() - logs["timestamp"].min()) / pd.Timedelta(step)
    if span > 300_000:
        raise ValueError("Too many windows for this time span – choose a larger window.")
    pool = logs[logs["service"].astype(str).isin(s["services"])] if s["services"] else logs
    groups = sub.groupby(sub["service"].astype(str)) if s["split_by_service"] else [("all services", sub)]

    pool_by_svc = {k: g for k, g in pool.groupby(pool["service"].astype(str), sort=False)} if s["split_by_service"] else None
    parts, episodes = [], []
    for g, d in groups:
        base = pool_by_svc.get(g, pool.iloc[0:0]) if s["split_by_service"] else pool
        total = base.groupby(base["timestamp"].dt.floor(freq)).size()
        total = total[total > 0]  # only windows where this service logged anything (skip gaps)
        if total.empty:
            continue
        rb = d["timestamp"].dt.floor(freq)
        if measure in ("count", "rate"):
            cnt = d.groupby(rb).size().reindex(total.index, fill_value=0).astype(float)
            v = cnt if measure == "count" else cnt / total
        elif measure == "p95":
            v = d.groupby(rb)["_v"].quantile(0.95).reindex(total.index)
        else:
            v = d.groupby(rb)["_v"].agg(measure).reindex(total.index)
            if measure == "sum":
                v = v.fillna(0)
        df = pd.DataFrame({"window_start": v.index, "group": g, "value": v.values.astype(float)})

        past = df["value"].shift(1)
        minp = max(3, min(10, n // 3))
        mu = past.rolling(n, min_periods=minp).mean()
        sd = past.rolling(n, min_periods=minp).std()
        # Warm-up: until enough past windows exist, compare with the robust level of the whole series
        # (median and MAD), so early spikes and short logs are not silently skipped.
        vals = df["value"].dropna()
        if len(vals) >= 5:
            med = float(vals.median())
            mad = float((vals - med).abs().median()) * 1.4826
            mu = mu.fillna(med)
            sd = sd.fillna(mad if mad > 0 else float(vals.std() or 0))
        floor = {"count": 1.0, "rate": 0.01}.get(measure, max(1e-9, 0.05 * float(np.nanstd(df["value"])) or 1e-9))
        denom = np.maximum.reduce([sd.fillna(0).to_numpy(), 0.1 * np.abs(mu.fillna(0).to_numpy()),
                                   np.full(len(df), floor)])
        z = (df["value"] - mu) / denom
        dz = {"up": z, "down": -z}.get(s["direction"], z.abs())
        hit = (dz >= s["sigma"]).fillna(False)
        stat = (hit & (hit.astype(int).rolling(3, min_periods=1).sum() >= s["persist"])) | (dz >= 2 * s["sigma"]).fillna(False)
        fixed = pd.Series(False, index=df.index)
        thr = s.get("fixed_threshold")
        if thr is not None and thr != "":
            thr = float(thr)
            fixed = (df["value"] < thr) if s["direction"] == "down" else (df["value"] > thr)
            fixed = fixed.fillna(False)
        df["baseline"], df["z"], df["flag"] = mu, z, (stat | fixed).astype(bool)
        parts.append(df)

        # ---- merge flagged windows into episodes
        run_id = (df["flag"] != df["flag"].shift()).cumsum()
        for _, ep in df[df["flag"]].groupby(run_id[df["flag"]]):
            i0 = ep.index[0]
            peak = ep.loc[ep["z"].abs().fillna(0).idxmax()]
            start, end = ep["window_start"].iloc[0], ep["window_start"].iloc[-1] + step
            # early signal: walk back while the metric was already >= 1 sigma off its baseline
            j = i0
            while j - 1 >= 0 and pd.notna(dz.iloc[j - 1]) and dz.iloc[j - 1] >= 1.0 and i0 - (j - 1) <= 10:
                j -= 1
            first_rise = df["window_start"].iloc[j] if j < i0 else None
            pz = peak["z"]
            if pd.notna(pz) and abs(pz) >= s["sigma"]:
                reason = (f"{s['name']} = {peak['value']:.4g} vs baseline {peak['baseline']:.4g} "
                          f"({pz:+.1f}σ)")
                score = round(float(min(1.0, abs(pz) / 10)), 3)
            else:
                reason = f"{s['name']} = {peak['value']:.4g} crossed the fixed threshold {thr}"
                score = 0.5
            in_ep = d[(d["timestamp"] >= start) & (d["timestamp"] < end)]
            episodes.append({
                "metric": s["name"], "group": g, "start": str(start), "end": str(end),
                "windows": int(len(ep)), "peak_value": None if pd.isna(peak["value"]) else round(float(peak["value"]), 4),
                "baseline": None if pd.isna(peak["baseline"]) else round(float(peak["baseline"]), 4),
                "peak_sigma": None if pd.isna(pz) else round(float(pz), 2), "score": score, "reason": reason,
                "first_rise": None if first_rise is None else str(first_rise),
                "lead_time_s": None if first_rise is None else round((start - first_rise).total_seconds(), 1),
                "matching_lines": int(len(in_ep)), "evidence": _evidence(in_ep)})

    res["series"] = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    res["episodes"] = sorted(episodes, key=lambda e: -e["score"])[:200]
    if not res["episodes"]:
        res["note"] = "No anomalies for this metric with the current sensitivity."
    return res


def run(state: dict | None = None) -> dict:
    state = dict(state or {})
    logs = load_df(state.get("logs_path", PATHS["logs"]))
    out = []
    for spec in state.get("custom_specs") or load_specs():
        try:
            r = compute(logs, spec)
            out.append({"metric": r["spec"]["name"], "description": r["description"],
                        "matched_lines": r["matched_lines"], "note": r["note"], "episodes": r["episodes"]})
        except Exception as e:  # one bad definition must not stop the others
            out.append({"metric": spec.get("name"), "error": str(e), "episodes": []})
    OUT.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    for m in out:
        print(f"{m['metric']}: {len(m['episodes'])} anomalies" + (f" ({m['error']})" if m.get("error") else ""))
    state["custom_anomalies_path"] = str(OUT)
    return state


if __name__ == "__main__":
    run({})
