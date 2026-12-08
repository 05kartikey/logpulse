"""Trend Agent: finds metrics that are rising steadily – an early warning before a spike or failure.

Adapted from the trend detector of the team's second prototype (slope with R² >= 0.7).
Per source and service (separate runs such as normal / abnormal files are never joined across their time gap),
the per-minute windows from the Metrics Agent are rolled up into buckets (size chosen from each series' time span,
so short and long logs both work). For each metric:
  1. smooth with a 3-bucket rolling median (removes single-bucket noise)
  2. fit a straight line over the last TREND_BUCKETS buckets
  3. a trend is flagged when the line fits well (R² >= MIN_R2), the rise over the run is >= 30% of the
     service's normal level (median of the previous BASELINE_BUCKETS buckets) and the current value is >= 1.25x it
Neighbouring flagged buckets merge into one trend with its start, end, from -> to values and slope per hour.
Labels are never used.

Reads   data/processed/windows.parquet
Writes  data/processed/trends.json
Run alone:  python -m agents.trends
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from agents.io_utils import PATHS, load_df

OUT = Path(PATHS["logs"]).parent / "trends.json"
TREND_BUCKETS = 6
BASELINE_BUCKETS = 24
MIN_R2 = 0.7
REL_RISE = 0.3
REL_LEVEL = 1.25
# metric -> (label, smallest change that matters)
METRICS = {
    "problem_lines": ("warning + error lines", 3.0),
    "problem_rate": ("warning + error share", 0.02),
    "resp_p95": ("p95 response time (s)", 0.05),
    "op_seconds_mean": ("operation duration (s)", 0.5),
    "log_count": ("log volume", 20.0),
}


def bucket_minutes(span: pd.Timedelta) -> int:
    minutes = span.total_seconds() / 60
    for b in (1, 5, 15, 60, 240):
        if minutes / b <= 400:
            return b
    return 1440


def service_series(w: pd.DataFrame) -> dict[tuple, tuple[pd.DataFrame, int]]:
    """One series per (source, service): separate runs (e.g. normal vs abnormal files) are never joined
    across the gap between them. The bucket size is chosen from each series' own time span."""
    agg = {"log_count": "sum", "error_count": "sum", "warn_count": "sum"}
    for c in ("resp_p95", "op_seconds_mean"):
        if c in w:
            agg[c] = "mean"
    out = {}
    for (src, svc), g in w.groupby([w["source"].astype(str), w["service"].astype(str)]):
        minutes = bucket_minutes(g["window_start"].max() - g["window_start"].min())
        s = g.assign(bucket=g["window_start"].dt.floor(f"{minutes}min")).groupby("bucket").agg(agg).sort_index()
        s = s[s["log_count"] > 0]
        if len(s) < TREND_BUCKETS + 3:
            continue
        s["problem_lines"] = s["error_count"] + s["warn_count"]
        s["problem_rate"] = s["problem_lines"] / s["log_count"]
        out[(src, svc)] = (s, minutes)
    return out


def find_trends(s: pd.DataFrame, svc: str, minutes: int, source: str = "") -> list[dict]:
    found = []
    t = np.arange(TREND_BUCKETS, dtype=float)
    for metric, (label, floor) in METRICS.items():
        if metric not in s or s[metric].notna().sum() < TREND_BUCKETS + 3:
            continue
        x = s[metric].astype(float).ffill().rolling(3, min_periods=1).median()
        base = x.shift(TREND_BUCKETS).rolling(BASELINE_BUCKETS, min_periods=max(3, BASELINE_BUCKETS // 4)).median()
        base = base.fillna(x.expanding().median().shift(TREND_BUCKETS))
        vals, hits = x.to_numpy(), []
        for i in range(TREND_BUCKETS - 1, len(x)):
            y, b = vals[i - TREND_BUCKETS + 1:i + 1], base.iat[i]
            if np.isnan(y).any() or pd.isna(b):
                continue
            slope, icpt = np.polyfit(t, y, 1)
            ss_tot = ((y - y.mean()) ** 2).sum()
            r2 = 1 - ((y - (slope * t + icpt)) ** 2).sum() / ss_tot if ss_tot > 0 else 0.0
            rise, cur, ref = slope * (TREND_BUCKETS - 1), y[-1], max(b, floor)
            if r2 >= MIN_R2 and slope > 0 and rise >= REL_RISE * ref and cur >= REL_LEVEL * ref and cur - b >= floor:
                hits.append((i, float(slope), float(r2), float(b), float(y[0]), float(cur)))
        # merge neighbouring buckets into one trend
        run: list = []
        for h in hits + [None]:
            if h is not None and (not run or h[0] - run[-1][0] <= 1):
                run.append(h)
                continue
            if run:
                first, last = run[0], max(run, key=lambda r: r[5])
                start = s.index[max(first[0] - TREND_BUCKETS + 1, 0)]
                end = s.index[run[-1][0]] + pd.Timedelta(minutes=minutes)
                per_hour = last[1] * 60 / minutes
                found.append({
                    "service": svc, "source": source, "bucket_minutes": minutes, "metric": metric, "label": label, "start": str(start), "end": str(end),
                    "baseline": round(last[3], 4), "from_value": round(first[4], 4), "to_value": round(last[5], 4),
                    "rise_vs_baseline": round(last[5] / max(last[3], floor), 2), "slope_per_hour": round(per_hour, 4),
                    "r2": round(max(r[2] for r in run), 3), "buckets": len(run) + TREND_BUCKETS - 1,
                    "reason": f"{label} rose steadily from {first[4]:.4g} to {last[5]:.4g} "
                              f"(normal ≈ {last[3]:.4g}, fit R² {max(r[2] for r in run):.2f})",
                })
            run = [h] if h is not None else []
    return found


def run(state: dict | None = None) -> dict:
    state = dict(state or {})
    w = load_df(state.get("windows_path", PATHS["windows"]))
    w["window_start"] = pd.to_datetime(w["window_start"], format="mixed", errors="coerce")
    w = w.dropna(subset=["window_start"])
    trends, sizes = [], set()
    for (src, svc), (s, minutes) in service_series(w).items():
        sizes.add(minutes)
        trends += find_trends(s, svc, minutes, src)
    trends.sort(key=lambda r: -r["rise_vs_baseline"])
    out = {"bucket_minutes": sorted(sizes),
           "rules": {"trend_buckets": TREND_BUCKETS, "baseline_buckets": BASELINE_BUCKETS, "min_r2": MIN_R2,
                     "min_rise_vs_normal": REL_RISE, "min_level_vs_normal": REL_LEVEL},
           "trends": trends[:100]}
    OUT.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    state["trends_path"] = str(OUT)
    state["trends_summary"] = {"rising": len(trends), "bucket_minutes": sorted(sizes),
                               "services": sorted({t["service"] for t in trends})}
    print(f"  {state['trends_summary']}")
    return state


if __name__ == "__main__":
    run({})
