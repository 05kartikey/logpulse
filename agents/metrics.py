"""Metrics Agent (P3): key events, baseline metrics and per-instance features.

Reads  data/processed/logs.parquet
Writes data/processed/windows.parquet            per source x service x 1-minute window
       data/processed/instance_features.parquet  per instance (for the Anomaly Agent)
       data/processed/summary.json               Milestone 1 exploration summary

Run on its own:  python -m agents.metrics
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from agents.io_utils import PATHS, load_df, save_df

WINDOW = "1min"
BASELINE_WINDOWS = 60  # rolling baseline over the previous 60 minutes
TOP_TEMPLATES = 50
ERROR_LEVELS = {"ERROR", "CRITICAL", "FATAL"}


def build_windows(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["window_start"] = d["timestamp"].dt.floor(WINDOW)
    d["is_error"] = d["level"].isin(ERROR_LEVELS)
    d["is_warn"] = d["level"].eq("WARNING") | d["level"].eq("WARN")
    d["is_5xx"] = d["http_status"].ge(500)
    d["is_4xx"] = d["http_status"].between(400, 499)
    keys = ["source", "service", "window_start"]
    g = d.groupby(keys)
    w = g.agg(
        log_count=("message", "size"),
        error_count=("is_error", "sum"),
        warn_count=("is_warn", "sum"),
        unique_templates=("template_id", "nunique"),
        active_instances=("instance_id", "nunique"),
        http_requests=("http_status", "count"),
        http_5xx=("is_5xx", "sum"),
        http_4xx=("is_4xx", "sum"),
        resp_mean=("response_time", "mean"),
        used_ram_mb=("used_ram_mb", "last"),
        used_disk_gb=("used_disk_gb", "last"),
        used_vcpus=("used_vcpus", "last"),
        op_seconds_mean=("op_seconds", "mean"),
    ).reset_index()
    resp_valid = d[d["response_time"].notna()]
    if len(resp_valid):
        r95 = resp_valid.groupby(keys)["response_time"].quantile(0.95).rename("resp_p95").reset_index()
        w = w.merge(r95, on=keys, how="left")
    else:
        w["resp_p95"] = np.nan
    w["error_rate"] = w["error_count"] / w["log_count"]
    w["warn_rate"] = w["warn_count"] / w["log_count"]

    # rolling baselines + z-scores, per source and service, using only PAST windows
    roll_cols = ["log_count", "error_rate", "warn_rate", "http_5xx", "resp_p95", "op_seconds_mean"]
    shifted = w.groupby(["source", "service"], sort=False)[roll_cols].shift(1)
    roll = shifted.groupby([w["source"], w["service"]], sort=False).rolling(BASELINE_WINDOWS, min_periods=10)
    means = roll.mean().reset_index(level=[0, 1], drop=True).reindex(w.index)
    stds = roll.std().reset_index(level=[0, 1], drop=True).reindex(w.index)
    for col in roll_cols:
        mean = means[col]
        std = stds[col]
        w[f"{col}_baseline"] = mean
        w[f"{col}_z"] = ((w[col] - mean) / std.replace(0, np.nan)).fillna(0.0)
    return w


def build_instance_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df["instance_id"].notna()].copy()
    if d.empty:
        return pd.DataFrame()
    d["is_error"] = d["level"].isin(ERROR_LEVELS)
    d["is_warn"] = d["level"].isin({"WARNING", "WARN"})
    g = d.groupby("instance_id")
    feats = g.agg(
        source=("source", "first"),
        label=("label", "max"),
        first_ts=("timestamp", "min"),
        last_ts=("timestamp", "max"),
        n_events=("message", "size"),
        n_errors=("is_error", "sum"),
        n_warnings=("is_warn", "sum"),
        n_templates=("template_id", "nunique"),
        n_services=("service", "nunique"),
        max_op_seconds=("op_seconds", "max"),
    ).reset_index()
    feats["duration_s"] = (feats["last_ts"] - feats["first_ts"]).dt.total_seconds()
    top = d["template_id"].value_counts().head(TOP_TEMPLATES).index
    sub = d[d["template_id"].isin(top)]
    counts = sub.groupby(["instance_id", "template_id"]).size().unstack(fill_value=0).add_prefix("cnt_").reset_index()
    return feats.merge(counts, on="instance_id", how="left").fillna(0)


def build_summary(df: pd.DataFrame, w: pd.DataFrame, inst: pd.DataFrame) -> dict:
    tmpl = df.groupby(["template_id", "template"]).size().sort_values(ascending=False)
    errs = df[df["level"].isin(ERROR_LEVELS | {"WARNING", "WARN"})]
    err_tmpl = errs.groupby(["template_id", "template", "level"]).size().sort_values(ascending=False)
    normal = df[df["source"] != "abnormal"]
    nw = w[w["source"] != "abnormal"]
    first_seen = df.groupby(["template_id", "template"])["timestamp"].min().sort_values()
    rare = df["template_id"].value_counts()
    rare_ids = set(rare[rare <= 3].index)

    def pct(s, q):
        s = s.dropna()
        return round(float(s.quantile(q)), 4) if len(s) else None

    summary = {
        "dataset": {
            "lines": int(len(df)),
            "time_start": str(df["timestamp"].min()),
            "time_end": str(df["timestamp"].max()),
            "sources": df["source"].value_counts().to_dict(),
            "services": df["service"].value_counts().to_dict(),
            "components": df["component"].value_counts().head(15).to_dict(),
            "levels": df["level"].value_counts().to_dict(),
            "templates": int(df["template_id"].nunique()),
            "instances": int(df["instance_id"].nunique()),
            "abnormal_instances": int(inst["label"].sum()) if len(inst) else 0,
            "abnormal_lines": int(df["label"].sum()) if "label" in df else 0,
            "requests": int(df["request_id"].nunique()),
        },
        "baseline_normal": {
            "response_time_median_s": pct(normal["response_time"], 0.5),
            "response_time_p95_s": pct(normal["response_time"], 0.95),
            "error_rate_per_min_mean": round(float(nw["error_rate"].mean()), 5) if len(nw) else None,
            "logs_per_min_mean": round(float(nw["log_count"].mean()), 2) if len(nw) else None,
            "http_5xx_share": round(float((normal["http_status"] >= 500).sum() / max(normal["http_status"].notna().sum(), 1)), 5),
            "instance_events_median": float(inst.loc[inst["label"] == 0, "n_events"].median()) if len(inst) else None,
            "instance_duration_median_s": float(inst.loc[inst["label"] == 0, "duration_s"].median()) if len(inst) else None,
        },
        "top_events": [
            {"template_id": t, "template": tx, "count": int(c)} for (t, tx), c in tmpl.head(10).items()
        ],
        "top_error_warning_events": [
            {"template_id": t, "template": tx, "level": lv, "count": int(c)} for (t, tx, lv), c in err_tmpl.head(10).items()
        ],
        "rare_events": [
            {"template_id": t, "template": tx, "first_seen": str(ts)}
            for (t, tx), ts in first_seen.items() if t in rare_ids
        ][:15],
    }
    if len(inst) and inst["label"].sum() > 0:
        summary["normal_vs_abnormal_instances"] = (
            inst.groupby("label")[["n_events", "n_errors", "n_warnings", "n_templates", "duration_s"]]
            .median().rename(index={0: "normal", 1: "abnormal"}).round(2).to_dict(orient="index")
        )
    return summary


def run(state: dict | None = None) -> dict:
    state = dict(state or {})
    df = load_df(state.get("logs_path", PATHS["logs"]))
    if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    w = build_windows(df)
    inst = build_instance_features(df)
    wpath = save_df(w, PATHS["windows"])
    if len(inst):
        ipath = save_df(inst, PATHS["instances"])
    else:  # no entities in this dataset: remove any file left over from a previous dataset
        ipath = None
        for ext in (".parquet", ".csv"):
            Path(PATHS["instances"]).with_suffix(ext).unlink(missing_ok=True)
    summary = build_summary(df, w, inst)
    Path(PATHS["summary"]).write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    state.update({"windows_path": wpath, "instances_path": ipath, "summary_path": PATHS["summary"],
                  "metrics_summary": summary})
    return state


if __name__ == "__main__":
    s = run()
    print(f"Saved {s['windows_path']}, {s['instances_path']}, {s['summary_path']}")
    print(json.dumps(s["metrics_summary"]["dataset"], indent=2))
    print(json.dumps(s["metrics_summary"]["baseline_normal"], indent=2))
