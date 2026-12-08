"""LogPulse dashboard (P5). Run:  streamlit run app.py

Pick any dataset in the sidebar (OpenStack, any Loghub sample, or upload your own log file),
click Analyse, and every tab shows that dataset's results.
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from agents import runner
from agents.io_utils import PATHS, load_df

st.set_page_config(page_title="LogPulse", layout="wide")

# ------------------------------------------------------------------ sidebar: dataset picker
st.sidebar.header("Dataset")
datasets = runner.list_datasets()
up = st.sidebar.file_uploader("Upload any log file", type=None, help="Plain text, syslog, JSON lines, ... one event per line")
if up is not None and st.sidebar.button("Add uploaded file", width="stretch"):
    runner.save_upload(up.name, up.getvalue())
    st.rerun()

if not datasets:
    st.error("No datasets found. Put OpenStack logs in data/raw/openstack/ or clone Loghub into data/raw/loghub-repo/.")
    st.stop()

names = [d["name"] for d in datasets]
cur = runner.current()
default_idx = next((i for i, d in enumerate(datasets) if cur and d["id"] == cur["id"]), 0)
choice = st.sidebar.selectbox("Choose dataset", names, index=default_idx)
ds = datasets[names.index(choice)]
meta = runner.cached(ds)

c1, c2 = st.sidebar.columns(2)
if meta:
    if c1.button("Load", width="stretch", help=f"Cached run ({meta['seconds']} s)"):
        runner.activate(ds)
        st.cache_data.clear()
        st.rerun()
    analyse_label = "Re-analyse"
else:
    analyse_label = "Analyse"
if c2.button(analyse_label, type="primary", width="stretch"):
    with st.spinner(f"Parsing and analysing {ds['name']} ..."):
        runner.analyse(ds)
    st.cache_data.clear()
    st.rerun()

cur = runner.current()
if not cur or cur["id"] != ds["id"]:
    st.sidebar.info("Click Load or Analyse to show this dataset.")
if st.sidebar.button("Refresh results", width="stretch", help="Reload files from data/processed/ after a CLI run"):
    st.cache_data.clear()
    st.rerun()


# ------------------------------------------------------------------ data loading
@st.cache_data
def get_logs():
    df = load_df(PATHS["logs"])
    if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["source"] = df["source"].astype(str)
    df["service"] = df["service"].astype(str)
    return df


@st.cache_data
def get_windows():
    w = load_df(PATHS["windows"])
    if not pd.api.types.is_datetime64_any_dtype(w["window_start"]):
        w["window_start"] = pd.to_datetime(w["window_start"])
    w["source"] = w["source"].astype(str)
    w["service"] = w["service"].astype(str)
    return w


@st.cache_data(ttl=5)
def get_json(path):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@st.cache_data
def _cached_event_tables(_ds_id: str, src_key: tuple[str, ...], svc_key: tuple[str, ...]):
    sub = get_logs()
    if len(src_key) < sub["source"].nunique() or len(svc_key) < sub["service"].nunique():
        sub = sub[sub["source"].isin(src_key) & sub["service"].isin(svc_key)]
    top = sub.groupby(["template_id", "template"]).size().reset_index(name="count").sort_values("count", ascending=False)
    ew = sub[sub["level"].isin(["ERROR", "CRITICAL", "FATAL", "WARNING"])]
    ew_top = (ew.groupby(["level", "template"]).size().reset_index(name="count")
              .sort_values("count", ascending=False).head(15)) if len(ew) else pd.DataFrame()
    tcount = top.head(300)
    tmpl_label = {r.template_id: f"{r.template_id} · {str(r.template)[:80]} ({r.count:,})" for r in tcount.itertuples()}
    lvl_opts = sorted(set(sub["level"].astype(str).str.upper().unique()) | {"ERROR", "WARNING"})
    return top.head(15), ew_top, tmpl_label, lvl_opts


try:
    logs = get_logs()
    windows = get_windows()
except FileNotFoundError:
    st.title("LogPulse – Predictive Incident Intelligence")
    st.info("Choose a dataset in the sidebar and click Analyse.")
    st.stop()

active = runner.current() or {"name": "last pipeline run", "id": ""}
active_meta = next((runner.cached(d) for d in datasets if d["id"] == active.get("id")), None) or {}
pstats = active_meta.get("parser_stats", {})
summary = get_json(PATHS["summary"]) or {}
processed = Path(PATHS["logs"]).parent
anomalies = get_json(processed / "anomalies.json")
validation = get_json(processed / "validation.json")
patterns = get_json(processed / "patterns.json") or {}
trends = get_json(processed / "trends.json") or {}
findings = get_json(processed / "findings.json") or {}
trace = get_json(processed / "trace.json") or []
verification = get_json(processed / "verification.json") or {}
correlation = get_json(processed / "correlation.json") or {}
predictions = get_json(processed / "predictions.json") or {}
advisor_out = get_json(processed / "advisor.json") or {}

st.title("LogPulse – Predictive Incident Intelligence")
st.caption(f"Showing: **{active['name']}** · works on any text/JSON log")
_failed = [t["agent"] for t in trace if isinstance(t, dict) and t.get("status") == "failed"]
if _failed:
    st.warning(f"Some agents failed and were skipped: {', '.join(_failed)}. The other results are complete – "
               "see the Agents tab for details.")
elif not trace:
    st.info("Results for this dataset come from an older run – click Re-analyse in the sidebar to run all agents "
            "(adds the Agents, Incidents and pattern / trend results).")

# ------------------------------------------------------------------ filters
st.sidebar.header("Filters")
sources = sorted(logs["source"].unique())
pick_src = st.sidebar.multiselect("Log source", sources, default=sources)
services = sorted(logs["service"].unique())
pick_svc = st.sidebar.multiselect("Service", services, default=services)
svc_filtered = set(pick_svc) != set(services)
src_filtered = set(pick_src) != set(sources)
if svc_filtered or src_filtered:
    L = logs[logs["source"].isin(pick_src) & logs["service"].isin(pick_svc)]
    W = windows[windows["source"].isin(pick_src) & windows["service"].isin(pick_svc)]
else:
    L, W = logs, windows
if L.empty:
    st.warning("No rows match the filters.")
    st.stop()

(tab_data, tab_agents, tab_over, tab_events, tab_agent, tab_anom, tab_inc, tab_corr, tab_pred, tab_adv, tab_custom,
 tab_ins) = st.tabs(["Dataset", "Agents", "Overview", "Events", "Log Analysis Agent", "Anomalies", "Incidents",
                     "Correlation", "Prediction", "Advisor", "Custom Analysis", "Insights"])


def section_failed(name: str, e: Exception) -> None:
    """A broken section shows an error box instead of stopping the whole dashboard."""
    st.error(f"The {name} section could not be shown: {type(e).__name__}: {e}")
    with st.expander("Details"):
        st.exception(e)


# ------------------------------------------------------------------ Agents: what each agent did (trace)
with tab_agents:
    try:
        from agents.supervisor import AGENTS

        st.subheader("Multi-agent pipeline")
        st.caption("A LangGraph supervisor runs these agents in order over one shared state. Only the Parser and "
                   "Metrics agents may stop a run; if another agent fails, it is skipped and the rest continue.")
        roles = {n: r for n, r, _ in AGENTS}
        if trace:
            T = pd.DataFrame(trace)
            T["status"] = T["status"].map({"ok": "✅ ok", "skipped": "⏭ skipped", "failed": "❌ failed"}).fillna(T["status"])
            T["what it did"] = T.get("note", pd.Series([""] * len(T))).fillna("")
            if "error" in T:
                T["what it did"] = T["what it did"].where(T["error"].isna(), T["error"])
            T["role"] = T["agent"].map(roles).fillna(T.get("role", ""))
            c = st.columns(3)
            c[0].metric("Agents run", len(T))
            c[1].metric("Succeeded", int((pd.DataFrame(trace)["status"] == "ok").sum()))
            c[2].metric("Total time (s)", round(float(pd.DataFrame(trace)["seconds"].sum()), 1))
            st.dataframe(T[["agent", "status", "seconds", "what it did", "role"]], width="stretch", hide_index=True)
        else:
            st.info("No agent trace for this dataset yet – click Re-analyse in the sidebar to run all agents.")
            st.dataframe(pd.DataFrame([{"agent": n, "role": r} for n, r, _ in AGENTS]), width="stretch", hide_index=True)
        st.markdown("**Flow:** " + " → ".join(n for n, _, _ in AGENTS) + " → dashboard")
        with st.expander("Data contract status (agents/schema.py)"):
            from agents.schema import CONTRACT, status as schema_status
            st_rows = []
            for ag_name, files_ok in schema_status().items():
                if not files_ok:
                    continue
                st_rows.append({
                    "agent": ag_name,
                    "outputs ready": "yes" if all(files_ok.values()) else "partial / missing",
                    "files": ", ".join(f"{fn} ({'ok' if ok else 'missing'})" for fn, ok in files_ok.items()),
                    "state keys": ", ".join(CONTRACT[ag_name]["state"]),
                })
            st.dataframe(pd.DataFrame(st_rows), width="stretch", hide_index=True)
    except Exception as e:
        section_failed("Agents", e)

# ------------------------------------------------------------------ Dataset: what the parser detected
with tab_data:
    files = pstats.get("files", [])
    fmt = ", ".join(sorted({f.get("timestamp_format") or "?" for f in files})) if files else "?"
    c = st.columns(5)
    c[0].metric("Detected format", fmt)
    c[1].metric("Lines parsed", f"{len(logs):,}")
    c[2].metric("Event templates", logs["template_id"].nunique())
    c[3].metric("Levels read from log", f"{1 - logs['level_inferred'].mean():.0%}" if "level_inferred" in logs else "n/a")
    has_labels = int(logs["label"].sum()) > 0 if "label" in logs else False
    c[4].metric("Ground-truth labels", "yes" if has_labels else "none")
    if active_meta.get("seconds") is not None:
        st.caption(f"Parsed in {active_meta['seconds']} s · engine: {pstats.get('template_engine', '?')}")

    st.subheader("Raw input → structured output")
    left, right = st.columns(2)
    left.caption("Raw lines (unstructured)")
    raw = runner.raw_preview(active_meta.get("path", "")) if active_meta.get("path") else []
    left.code("\n".join(raw) if raw else "(not available)", language=None)
    right.caption("What the parser extracted")
    cols = [c for c in ["timestamp", "service", "level", "entity_id", "template"] if c in logs]
    right.dataframe(logs.sort_values("timestamp").head(5)[cols], width="stretch", hide_index=True)

    st.subheader("Fields found in this dataset")
    found = {
        "Timestamps": True,
        "Log levels": "level_inferred" in logs and not logs["level_inferred"].all(),
        "Components / services": logs["service"].nunique() > 1,
        "Entity IDs (VM, block, app...)": logs["entity_id"].notna().any() if "entity_id" in logs else False,
        "HTTP status": logs["http_status"].notna().any(),
        "Response time": logs["response_time"].notna().any(),
        "Resource usage": logs["used_ram_mb"].notna().any(),
        "Labels": has_labels,
    }
    st.dataframe(pd.DataFrame({"Field": list(found), "Present": ["yes" if v else "no" for v in found.values()]}),
                 width="stretch", hide_index=True)

# ------------------------------------------------------------------ Overview
with tab_over:
    c = st.columns(6)
    c[0].metric("Log lines", f"{len(L):,}")
    c[1].metric("Services", L["service"].nunique())
    c[2].metric("Event templates", L["template_id"].nunique())
    c[3].metric("Entities", L["instance_id"].nunique() if "instance_id" in L else 0)
    err = L["level"].isin(["ERROR", "CRITICAL", "FATAL", "WARNING"]).mean()
    c[4].metric("Warning+error share", f"{err:.2%}")
    c[5].metric("Time span (h)", round((L["timestamp"].max() - L["timestamp"].min()).total_seconds() / 3600, 1))
    st.caption(f"From {L['timestamp'].min()} to {L['timestamp'].max()}")

    top_svc = L["service"].value_counts().head(8).index
    Wt = W[W["service"].isin(top_svc)]
    left, right = st.columns(2)
    left.subheader("Log volume per minute")
    left.line_chart(Wt.groupby(["window_start", "service"])["log_count"].sum().unstack(fill_value=0))
    right.subheader("Warnings + errors per minute")
    W2 = Wt.assign(err_warn=Wt["error_count"] + Wt["warn_count"])
    right.line_chart(W2.groupby(["window_start", "service"])["err_warn"].sum().unstack(fill_value=0))

    api = W[W["resp_p95"].notna()]
    res = L[L["used_ram_mb"].notna()].set_index("timestamp")[["used_ram_mb", "used_vcpus", "used_disk_gb"]]
    if len(api) or len(res):
        left, right = st.columns(2)
        if len(api):
            left.subheader("Response time p95 (s)")
            left.line_chart(api.pivot_table(index="window_start", columns="source", values="resp_p95", aggfunc="mean"))
        if len(res):
            r = res.resample("1min").last().ffill()
            right.subheader("Compute resource usage")
            right.caption("Used RAM (MB)")
            right.line_chart(r[["used_ram_mb"]])
            right.caption("Used vCPUs and disk (GB)")
            right.line_chart(r[["used_vcpus", "used_disk_gb"]])

    if summary.get("baseline_normal"):
        st.subheader("Normal baselines")
        st.json({k: v for k, v in summary["baseline_normal"].items() if v is not None})

# ------------------------------------------------------------------ Events
with tab_events:
    top_ev15, ew_top15, _tmpl_lbl_cache, _lvl_opts_cache = _cached_event_tables(
        active.get("id", ""), tuple(pick_src), tuple(pick_svc)
    )
    left, right = st.columns(2)
    left.subheader("Top events")
    left.dataframe(top_ev15, width="stretch", hide_index=True)
    right.subheader("Warnings & errors by event")
    if len(ew_top15):
        right.dataframe(ew_top15, width="stretch", hide_index=True)
    else:
        right.info("No warnings or errors in the selection.")
    left, right = st.columns(2)
    left.subheader("Levels by service")
    left.bar_chart(L[L["service"].isin(top_svc)].groupby(["service", "level"]).size().unstack(fill_value=0))
    if L["http_status"].notna().any():
        right.subheader("HTTP status codes")
        right.bar_chart(L["http_status"].dropna().astype(int).astype(str).value_counts())
    if summary.get("normal_vs_abnormal_instances"):
        st.subheader("Normal vs abnormal entities (median)")
        st.dataframe(pd.DataFrame(summary["normal_vs_abnormal_instances"]).T, width="stretch")
    if summary.get("rare_events"):
        st.subheader("Rare events (seen 3 times or fewer)")
        st.dataframe(pd.DataFrame(summary["rare_events"]), width="stretch", hide_index=True)

    try:
        if patterns:
            st.subheader("Pattern Agent – event types that signal trouble")
            c = st.columns(4)
            c[0].metric("Event types", patterns.get("templates", 0))
            c[1].metric("New problem types", len(patterns.get("new_problem_types", [])))
            c[2].metric("Bursts", len(patterns.get("bursts", [])))
            c[3].metric("Only outside normal runs", len(patterns.get("unseen_in_normal", [])))
            if patterns.get("new_problem_types"):
                st.caption("Warning/error event types that are new, rare or never seen in normal runs – one row per "
                           "event (lines of the same stack trace are grouped).")
                st.dataframe(pd.DataFrame(patterns["new_problem_types"])[
                    [c for c in ["first_seen", "services", "template", "count", "related_types", "example"]
                     if c in pd.DataFrame(patterns["new_problem_types"])]], width="stretch", hide_index=True)
            t1, t2, t3 = st.tabs(["Bursts", "Rare", "New"])
            with t1:
                if patterns.get("bursts"):
                    st.dataframe(pd.DataFrame(patterns["bursts"]), width="stretch", hide_index=True)
                else:
                    st.caption("No hour where an event type ran at 5x its usual rate.")
            with t2:
                st.dataframe(pd.DataFrame(patterns.get("rare", [])), width="stretch", hide_index=True)
            with t3:
                st.dataframe(pd.DataFrame(patterns.get("new", [])), width="stretch", hide_index=True)
        if trends:
            st.subheader("Trend Agent – steady rises (early warning)")
            if trends.get("trends"):
                st.dataframe(pd.DataFrame(trends["trends"])[["service", "source", "label", "start", "end", "from_value",
                                                             "to_value", "baseline", "r2", "reason"]],
                             width="stretch", hide_index=True)
            else:
                st.caption("No metric rose steadily (straight-line fit R² ≥ 0.7 and ≥ 1.25x its normal level). "
                           "Failures in this data appear suddenly, not as slow build-ups.")
    except Exception as e:
        section_failed("Pattern / Trend", e)

# ------------------------------------------------------------------ Anomalies (Milestone 2)
# ------------------------------------------------------------------ Log Analysis Agent report
with tab_agent:
    from agents import log_report

    st.subheader("Log Analysis Agent – report")
    st.caption("Combines the Parser, Metrics and Anomaly agents into one verdict: health status, service health, "
               "key findings and early warning signals with evidence. Labels are never used here.")
    if not anomalies:
        st.info("No anomaly results for this dataset yet – click Re-analyse in the sidebar.")
    else:
        rep = None if (svc_filtered or src_filtered) else get_json(processed / "log_analysis_report.json")
        if rep is None:
            rep = log_report.build_report(L, W, summary, anomalies, findings or None, patterns or None, trends or None)
        colour = {"Healthy": "green", "Watch": "orange", "Degraded": "orange", "Critical": "red"}[rep["health"]]
        st.markdown(f"### System health: :{colour}[{rep['health']}]")
        st.write(rep["headline"])
        k = rep["counts"]
        c = st.columns(5)
        c[0].metric("Log lines", f"{k['lines']:,}")
        c[1].metric("Warnings + errors", f"{k['warnings'] + k['errors']:,}")
        c[2].metric("High-severity anomalies", k["high"])
        c[3].metric("Medium / low", f"{k['medium']} / {k['low']}")
        c[4].metric("Services affected", f"{k['services_affected']} / {k['services']}")

        st.markdown("#### Key findings")
        for f in rep["findings"]:
            st.markdown(f"- {f}")

        st.markdown("#### Service health")
        sv = pd.DataFrame(rep["services"])
        if len(sv):
            icon = {"Healthy": "🟢", "Watch": "🟡", "Degraded": "🟠", "Critical": "🔴"}
            sv.insert(0, "", sv["status"].map(icon))
            st.dataframe(sv[["", "service", "status", "lines", "errors", "warnings", "warn_error_share",
                             "anomalies", "peak_severity", "trend"]],
                         width="stretch", hide_index=True,
                         column_config={"warn_error_share": st.column_config.NumberColumn("warn+error share", format="percent")})

        st.markdown("#### Early warning signals")
        ew = rep["early_warnings"]
        if not ew:
            st.caption("No early warning signals.")
        for s in ew[:15]:
            dot = {"High": "🔴", "Medium": "🟠", "Low": "🟡"}.get(s["severity"], "⚪")
            with st.expander(f"{dot} {s['severity']} · {s['when']} · {s['where']}"):
                st.write(s["signal"])
                if s.get("lead_time_s"):
                    st.caption(f"Warning came {s['lead_time_s']} s before the anomaly.")
                if s["evidence"]:
                    st.code(s["evidence"], language=None)

        d1, d2 = st.columns(2)
        d1.download_button("Download report (Markdown)", log_report.to_markdown(rep, active["name"]),
                           file_name="log_analysis_report.md", width="stretch")
        d2.download_button("Download agent output (JSON)", json.dumps(rep, indent=2, default=str),
                           file_name="log_analysis_report.json", width="stretch")
        with st.expander("Raw agent output (JSON)"):
            st.json(rep, expanded=False)

with tab_anom:
    if not anomalies:
        st.info("No anomaly results for this dataset yet – click Re-analyse in the sidebar (or run python run_pipeline.py).")
    else:
        A = pd.DataFrame(anomalies.get("episodes", []) if isinstance(anomalies, dict) else anomalies)
        smry = anomalies.get("summary", {}) if isinstance(anomalies, dict) else {}
        c = st.columns(4)
        c[0].metric("Anomalies found", len(A))
        c[1].metric("Time-window spikes", smry.get("window_episodes", 0))
        c[2].metric("Unusual entities", smry.get("entity_anomalies", 0))
        c[3].metric("Rare / unseen event types", smry.get("rare_templates", 0))
        st.caption("Method: " + smry.get("method", "") + ". Labels are never used for detection.")
        em = smry.get("entity_model", {})
        if em and not em.get("used"):
            st.caption(f"Entity model skipped: {em.get('why')}")

        # validation first: this is the proof
        v = validation or {}
        if v.get("entity_level"):
            e = v["entity_level"]
            st.subheader("Validation against the labelled failures")
            c = st.columns(5)
            c[0].metric("Failures caught", f"{e['true_positives']} / {e['labelled_failures']}")
            c[1].metric("Recall", f"{e['recall']:.0%}")
            c[2].metric("Precision", f"{e['precision']:.0%}")
            c[3].metric("False alarms", e["false_positives"])
            c[4].metric("Median warning lead time", f"{e['median_lead_time_s']} s" if e.get("median_lead_time_s") is not None else "n/a")
            st.caption(f"Evaluated on {e['evaluated_on']}.")
            st.dataframe(pd.DataFrame(e["failures"]), width="stretch", hide_index=True)
        elif v.get("window_level"):
            wl = v["window_level"]
            st.subheader("Validation against labelled log lines")
            c = st.columns(3)
            c[0].metric("Episodes containing labelled lines", f"{wl['episodes_with_labelled_lines']} / {wl['episodes']}")
            c[1].metric("Episode precision", f"{wl['episode_precision']:.0%}")
            c[2].metric("Labelled minutes covered", f"{wl['labelled_minutes_covered']} / {wl['labelled_minutes']}")
        elif v:
            st.caption(v.get("note", ""))

        if len(A):
            import altair as alt

            A["start_ts"] = pd.to_datetime(A["start"], format="mixed", errors="coerce")
            A["kind"] = A["type"].map({"entity": "Unusual entity", "time_window": "Time-window spike"}).fillna(A["type"])
            A["who"] = A["entity_id"].where(A["entity_id"].notna(), A["service"]) if "entity_id" in A else A["service"]
            A["status"] = A["label"].map({1: "labelled failure"}).fillna("") if "label" in A else ""
            st.subheader("Anomalies over time")
            st.caption("Each dot is one anomaly: position = when it started, height = anomaly score. Hover for details.")
            dots = (alt.Chart(A.dropna(subset=["start_ts"]))
                    .mark_circle(size=140, opacity=0.85)
                    .encode(x=alt.X("start_ts:T", title="Time"),
                            y=alt.Y("score:Q", title="Anomaly score", scale=alt.Scale(domain=[0, 1.05])),
                            color=alt.Color("kind:N", title="Type"),
                            shape=alt.Shape("status:N", title="Ground truth"),
                            tooltip=["episode_id", "kind", "who", "start", "score", "status", "reason"])
                    .properties(height=320)
                    .interactive())
            st.altair_chart(dots)

            st.subheader("Anomalies per hour")
            span = pd.date_range(L["timestamp"].min().floor("1h"), L["timestamp"].max().ceil("1h"), freq="1h")
            per_hour = (A.dropna(subset=["start_ts"]).assign(hour=lambda d: d["start_ts"].dt.floor("1h"))
                        .pivot_table(index="hour", columns="kind", values="episode_id", aggfunc="count")
                        .reindex(span, fill_value=0).fillna(0))
            st.bar_chart(per_hour)

            st.subheader("Early warning signals (top 10)")
            show = [c for c in ["episode_id", "type", "service", "entity_id", "start", "first_warning",
                                "lead_time_s", "score", "reason"] if c in A]
            st.dataframe(A[show].head(10), width="stretch", hide_index=True)

            st.subheader("Evidence")
            kinds = sorted(A["type"].unique())
            pick = st.multiselect("Show", kinds, default=kinds)
            for _, row in A[A["type"].isin(pick)].head(25).iterrows():
                who = row["entity_id"] if pd.notna(row.get("entity_id")) else row.get("service")
                tag = " · labelled failure" if row.get("label") == 1 else ""
                with st.expander(f"#{row['episode_id']} {row['type']} · {who} · {row['start']} · score {row['score']}{tag}"):
                    st.write(row.get("reason", ""))
                    if pd.notna(row.get("first_warning")) and row.get("first_warning"):
                        st.caption(f"First warning sign: {row['first_warning']}")
                    for line in row.get("evidence", []) or []:
                        st.code(line, language=None)

# ------------------------------------------------------------------ Incidents: findings with severity, status, action
with tab_inc:
    try:
        st.subheader("Incident Agent – findings, severity and recommended actions")
        st.caption("Every anomaly becomes a finding built only from facts the detectors produced: an explainable "
                   "severity score (0-100), a status, a confidence and a recommended action. Every explanation is "
                   "checked by the Evidence Verification Agent.")
        F = findings.get("findings", []) if findings else []
        if not F:
            st.info("No findings for this dataset yet – click Re-analyse in the sidebar.")
        else:
            sm = findings.get("summary", {})
            c = st.columns(5)
            c[0].metric("Findings", sm.get("findings", len(F)))
            c[1].metric("Confirmed incidents", sm.get("confirmed", 0))
            c[2].metric("High severity", sm.get("high", 0))
            c[3].metric("Benign noise", sm.get("benign", 0))
            vs = verification or {}
            c[4].metric("Passed evidence check", f"{vs.get('passed', 0)}/{vs.get('checked', 0)}" if vs else "–")
            FD = pd.DataFrame(F)
            show_benign = st.checkbox("Show benign noise", value=False)
            statuses = sorted(FD["status"].unique())
            pick_status = st.multiselect("Status", statuses, default=statuses)
            FD = FD[FD["status"].isin(pick_status) & (show_benign | ~FD["is_benign_noise"])]
            st.dataframe(FD[["finding_id", "severity", "severity_score", "status", "confidence", "category", "service",
                             "entity_id", "window_start"]], width="stretch", hide_index=True)
            icon = {"High": "🔴", "Medium": "🟠", "Low": "🟡"}
            for f in FD.to_dict("records")[:30]:
                head = (f"{icon.get(f['severity'], '⚪')} {f['finding_id']} · {f['title']} · {f['severity']} "
                        f"{f['severity_score']}/100 · {f['status']}" + (" · benign noise" if f["is_benign_noise"] else ""))
                with st.expander(head):
                    st.write(f["explanation"])
                    st.markdown(f"**Recommended action:** {f['recommended_action']}")
                    if f.get("immediate_action"):
                        appr = (f.get("immediate_action_safety") or {}).get("requires_human_approval")
                        st.markdown(f"**Next best action{' (⚠ needs human approval)' if appr else ''}:** {f['immediate_action']}"
                                    + (f" (typically ~{f['typical_recovery_min']} min, playbook estimate)"
                                       if f.get("typical_recovery_min") else ""))
                    if f.get("checks"):
                        st.markdown("**Check:** " + " · ".join(f["checks"]))
                    left, right = st.columns(2)
                    left.caption("Severity breakdown (points)")
                    left.bar_chart(pd.Series(f["score_breakdown"], name="points"))
                    right.caption(f"Confidence {f['confidence']} · detectors: {', '.join(f['detectors'])}")
                    if f.get("early_warning"):
                        right.caption(f"Earliest warning: {f['early_warning']['what']} at {f['early_warning']['time'][:19]}")
                    for line in f.get("evidence") or []:
                        st.code(line, language=None)
    except Exception as e:
        section_failed("Incidents", e)

# ------------------------------------------------------------------ Correlation: incidents across services
with tab_corr:
    try:
        st.subheader("Correlation Agent – incidents across services")
        st.caption("Findings that start close together are grouped into one incident. Request IDs and VM IDs link the "
                   "events across services into one timeline; the earliest warning/error line is the "
                   "root-cause candidate and its service the origin.")
        I = correlation.get("incidents", [])
        rec_list = correlation.get("recurring", [])
        if svc_filtered and I:
            picked = set(pick_svc)
            I = [inc for inc in I if picked & set(inc.get("services") or [])]
            rec_list = [r for r in rec_list if picked & set(r.get("services") or [])]
            st.caption(f"Filtered by sidebar services ({', '.join(pick_svc)}).")
        if not I:
            st.info("No correlation results match the current selection – click Re-analyse in the sidebar or adjust filters.")
        else:
            sm = correlation.get("summary", {})
            c = st.columns(4)
            c[0].metric("Incidents", len(I) if svc_filtered else sm.get("incidents", len(I)))
            c[1].metric("Spanning 2+ services", sum(bool(inc.get("cross_service")) for inc in I))
            c[2].metric("Recurring problems", len(rec_list))
            c[3].metric("Events linked", f"{sum(int(inc.get('events_linked', 0)) for inc in I):,}")
            deps = sm.get("observed_dependencies") or []
            if deps:
                st.caption("Calls between services seen in the data (request IDs): " +
                           " · ".join(f"{d['from']} → {d['to']} ({d['requests']:,} requests)" for d in deps))
            if correlation.get("pairs"):
                with st.expander(f"Pairwise correlation scores ({sum(p['related'] for p in correlation['pairs'])} related "
                                 f"pairs, {sum(p['recurring'] for p in correlation['pairs'])} recurrences)"):
                    st.caption("Score = 30% time proximity + 20% shared services + 25% shared event types + 15% shared "
                               "error codes + 10% shared request IDs / same VM; related at ≥ 0.60 with supporting evidence.")
                    PP = pd.DataFrame(correlation["pairs"])
                    PP["reasons"] = PP["reasons"].map(", ".join)
                    st.dataframe(PP[["from", "to", "relationship", "score", "reasons"]], width="stretch", hide_index=True)
            if rec_list:
                st.markdown("#### Recurring problems (same root-cause event type or error codes)")
                R = pd.DataFrame(rec_list)
                R["incidents"] = R["incidents"].map(", ".join)
                R["origin"] = R.get("origin_services", R["services"]).map(lambda x: ", ".join(x) if isinstance(x, list) else x)
                R["error_codes"] = R["error_codes"].map(lambda x: ", ".join(x) or "–")
                st.dataframe(R[["occurrences", "label", "worst_severity", "origin", "error_codes", "first_seen",
                                "last_seen", "incidents"]], width="stretch", hide_index=True)
                st.markdown("#### All incidents")
            ID = pd.DataFrame(I)
            ID["root cause candidate"] = ID["root_cause_candidate"].map(lambda r: (r or {}).get("event", ""))
            ID["chain"] = ID["service_chain"].map(lambda x: " → ".join(x))
            if len(ID) >= 2 and ID["origin_service"].notna().any():
                st.caption("Linked events by origin service")
                st.bar_chart(ID.assign(origin=ID["origin_service"].fillna("unknown"))
                             .groupby("origin")["events_linked"].sum())
            st.dataframe(ID[["incident_id", "severity", "status", "start", "origin_service", "chain", "requests_linked",
                             "root cause candidate"]], width="stretch", hide_index=True)
            for inc in I[:20]:
                origin_lbl = inc.get("origin_service") or "–"
                with st.expander(f"{inc['incident_id']} · {inc['severity']} · {inc['title']} · origin: {origin_lbl}"):
                    rc = inc.get("root_cause_candidate") or {}
                    rc_label = "Root-cause candidate" if inc.get("root_is_problem_line", True) else \
                        "First related event (no warning/error line)"
                    st.markdown(f"**Service chain:** {' → '.join(inc['service_chain']) or '–'}  \n"
                                f"**{rc_label}:** {rc.get('time', '')} · {rc.get('service', '')} · "
                                f"{rc.get('level', '')} · {rc.get('message', '')[:200]}  \n"
                                f"**Recommended action:** {inc['recommended_action']}")
                    st.caption("Correlation does not prove causation; the root-cause line is a candidate, not proven.")
                    st.caption(f"Findings: {', '.join(inc['findings'])} · {inc['requests_linked']} requests and "
                               f"{inc['events_linked']:,} events linked"
                               + (f" · error codes: {', '.join(inc['error_codes'])}" if inc.get("error_codes") else ""))
                    imp, ctx = inc.get("impact") or {}, inc.get("context") or {}
                    if imp:
                        st.markdown(f"**Impact:** {imp.get('vms_affected', 0)} VM(s) · {imp.get('requests_affected', 0)} "
                                    f"request(s) · {imp.get('error_lines', 0)} error / {imp.get('warning_lines', 0)} "
                                    f"warning lines · lasted {imp.get('duration_s', 0)} s")
                    if inc.get("immediate_action"):
                        appr = (inc.get("immediate_action_safety") or {}).get("requires_human_approval")
                        st.markdown(f"**Next best action{' (⚠ needs human approval)' if appr else ''}:** {inc['immediate_action']}"
                                    + (f" (typically ~{inc['typical_recovery_min']} min, playbook estimate)"
                                       if inc.get("typical_recovery_min") else ""))
                    if ctx:
                        roles = "; ".join(f"{k}: {v['role']} – depends on {', '.join(v['depends_on']) or 'unknown'}"
                                          for k, v in (ctx.get("services") or {}).items())
                        st.caption(f"Context · hosts: {', '.join(ctx.get('hosts', []))} ({ctx.get('hosts_basis', '')}) · "
                                   f"environment: {', '.join(ctx.get('environment', []))} · version: "
                                   f"{', '.join(ctx.get('version', []))} · {roles}")
                    if inc.get("sequence") and len(inc["sequence"]) > 1:
                        st.caption("Order: " + " → ".join(f"{x['id']} ({x['service']}"
                                                          + (f", +{x['lag_s']:.0f} s" if x.get('lag_s') else "") + ")"
                                                          for x in inc["sequence"]))
                    if inc.get("timeline"):
                        st.dataframe(pd.DataFrame(inc["timeline"])[["time", "service", "level", "link", "message"]],
                                     width="stretch", hide_index=True)
    except Exception as e:
        section_failed("Correlation", e)

# ------------------------------------------------------------------ Prediction: risk per VM and per service
with tab_pred:
    try:
        st.subheader("Prediction Agent – which VMs are likely to fail, and why")
        st.caption(predictions.get("method", "") + ". Only each entity's first events are used, so the risk is known "
                   "before its lifecycle is over. Labels are used only to check the result.")
        if not predictions:
            st.info("No predictions yet – click Re-analyse in the sidebar.")
        else:
            picked_svc = set(pick_svc)
            picked_src = set(pick_src)
            sr_rows = predictions.get("service_risk", [])
            rs_rows = [r for r in predictions.get("resources", []) if "metric" in r]
            fc_rows = predictions.get("forecasts", [])
            ent_rows = predictions.get("entities", [])
            pa = predictions.get("pre_alert_windows") or {}
            if svc_filtered:
                sr_rows = [r for r in sr_rows if r.get("service") in picked_svc]
                rs_rows = [r for r in rs_rows if not r.get("service") or r.get("service") in picked_svc]
                fc_rows = [r for r in fc_rows if r.get("service") in picked_svc]
                ent_rows = [r for r in ent_rows if picked_svc & set(str(r.get("services", "")).split(", "))]
                pa = {k: v for k, v in pa.items() if k in picked_svc}
            if src_filtered:
                rs_rows = [r for r in rs_rows if str(r.get("source")) in picked_src]
                fc_rows = [r for r in fc_rows if str(r.get("source")) in picked_src]
                ent_rows = [r for r in ent_rows if str(r.get("source")) in picked_src]
            if svc_filtered or src_filtered:
                st.caption(f"Filtered by sidebar selection ({', '.join(pick_svc)}).")

            alert_statuses = ("above threshold now", "will cross within horizon")
            cnt = predictions.get("counts", {})
            kc = st.columns(4)
            kc[0].metric("High-risk services", sum(1 for r in sr_rows if r.get("risk") == "High"))
            kc[1].metric("Forecast alerts", sum(1 for r in fc_rows if r.get("status") in alert_statuses))
            kc[2].metric("High-risk entities",
                         sum(1 for r in ent_rows if r.get("risk") == "High") if (svc_filtered or src_filtered) else cnt.get("High", 0))
            kc[3].metric("Medium-risk entities",
                         sum(1 for r in ent_rows if r.get("risk") == "Medium") if (svc_filtered or src_filtered) else cnt.get("Medium", 0))

            v = predictions.get("validation") or {}
            if v:
                c = st.columns(4)
                c[0].metric("Failures predicted High", f"{v['failures_predicted_high']} / {v['labelled_failures']}")
                c[1].metric("Precision of High", f"{v['precision_high']:.0%}" if v.get("precision_high") is not None else "–")
                c[2].metric("Median lead time", f"{v['median_lead_time_s']} s" if v.get("median_lead_time_s") is not None else "–")
                c[3].metric("Failure ranks", ", ".join(map(str, v.get("failure_ranks", []))))
                st.caption(f"Checked on {v['evaluated_on']}. {v.get('note', '')}")
            st.markdown("#### Risk per service (next period)")
            SR = pd.DataFrame(sr_rows)
            if len(SR):
                import altair as alt

                risk_chart = (alt.Chart(SR)
                              .mark_bar()
                              .encode(x=alt.X("points:Q", title="Risk points (0–100)", scale=alt.Scale(domain=[0, 100])),
                                      y=alt.Y("service:N", sort="-x", title="Service"),
                                      color=alt.Color("risk:N", title="Risk",
                                                      scale=alt.Scale(domain=["High", "Medium", "Low"],
                                                                      range=["#e74c3c", "#f39c12", "#2ecc71"])),
                                      tooltip=["service", "risk", "points", "findings"])
                              .properties(height=max(140, min(320, 32 * len(SR)))))
                st.altair_chart(risk_chart, width="stretch")
                SR["why"] = SR["why"].map(lambda w: "; ".join(w))
                st.dataframe(SR[["service", "risk", "points", "why", "findings"]], width="stretch", hide_index=True)
            RS = pd.DataFrame(rs_rows)
            if len(RS):
                st.markdown("#### Resource saturation (from the hosts' resource reports)")
                st.dataframe(RS[["host", "source", "label", "latest_pct", "peak_pct", "status", "reports", "last_report"]],
                             width="stretch", hide_index=True)
                st.caption("Saturated = 85% or more of capacity; over 100% = overcommitted.")
            FC = pd.DataFrame(fc_rows)
            if len(FC):
                st.markdown("#### Forecast per service and metric")
                st.caption("Straight line fitted to the last 12 buckets; threshold = normal level + 3 robust sigmas; "
                           "'will cross' = expected within 6 hours.")
                show_all = st.checkbox("Show stable metrics too", value=False)
                if not show_all:
                    FC = FC[FC["status"] != "stable or falling"]
                if len(FC):
                    st.dataframe(FC[["service", "source", "label", "status", "current", "normal", "threshold",
                                     "slope_per_hour", "eta_hours", "r2"]], width="stretch", hide_index=True)
                else:
                    st.caption("All metrics are stable or falling.")
            if pa:
                st.caption("Early-warning windows (strongest signal 2-3σ, just below the alert line): " +
                           " · ".join(f"{k}: {v['total']} in total, {v['last_hour']} in the last hour" for k, v in pa.items()))
            E = pd.DataFrame(ent_rows)
            if len(E):
                st.markdown("#### High and medium risk entities")
                st.caption(f"High {cnt.get('High', 0)} · Medium {cnt.get('Medium', 0)} · Low {cnt.get('Low', 0)} "
                           "(High = above the 99th percentile of normal entities, Medium = above the 95th)")
                only_test = st.checkbox("Only entities outside the training runs", value=True)
                if only_test and "in_training" in E:
                    E = E[~E["in_training"]]
                cols = [c for c in ["entity_id", "services", "risk", "risk_pct", "reason", "predicted_at",
                                    "lead_time_s", "early_events", "total_events"] if c in E]
                st.dataframe(E[cols].head(100), width="stretch", hide_index=True)
            elif predictions.get("note"):
                st.info(predictions["note"])
    except Exception as e:
        section_failed("Prediction", e)

# ------------------------------------------------------------------ Advisor: recommended actions + questions
with tab_adv:
    try:
        st.subheader("Advisor Agent – what to do, and why")
        st.caption("Recommendations are built only from the other agents' results. Answers are written from those facts; "
                   "if an LLM rewords them, every sentence is checked by the Evidence Verification Agent and anything "
                   "not in the facts is removed.")
        recs = advisor_out.get("recommendations", [])
        if svc_filtered and recs:
            picked = set(pick_svc)
            recs = [r for r in recs if any(s in json.dumps(r, default=str) for s in picked)]
            st.caption(f"Filtered by sidebar services ({', '.join(pick_svc)}).")
        if not recs:
            st.info("No recommendations match the current selection – click Re-analyse in the sidebar or adjust filters.")
        else:
            sm = advisor_out.get("summary", {})
            vs = verification or {}
            c = st.columns(4)
            c[0].metric("Act now (P1)", sum(1 for r in recs if r.get("priority") == "P1") if svc_filtered else sm.get("p1", 0))
            c[1].metric("Act today (P2)", sum(1 for r in recs if r.get("priority") == "P2") if svc_filtered else sm.get("p2", 0))
            c[2].metric("Watch (P3)", sum(1 for r in recs if r.get("priority") == "P3") if svc_filtered else sm.get("p3", 0))
            c[3].metric("Evidence check", f"{vs.get('passed', 0)}/{vs.get('checked', 0)}" if vs else "–")
            n_appr = sum(bool(r.get("requires_human_approval")) for r in recs)
            if n_appr:
                st.caption(f"⚠ {n_appr} next best action(s) change a running system (restart, clean up, reset, scale …) "
                           "and need human approval; read-only checks never do.")
            for r in recs:
                icon = {"P1": "🔴", "P2": "🟠", "P3": "🟡"}.get(r["priority"], "⚪")
                badge = " · ⚠ approval" if r.get("requires_human_approval") else ""
                with st.expander(f"{icon} {r['id']} · {r['priority']} ({r['urgency']}) · {r['title']}{badge}"):
                    st.markdown(f"**Do (read-only checks, no approval needed):** {r['action']}")
                    if r.get("immediate_action"):
                        if r.get("requires_human_approval"):
                            st.warning(f"**Next best action – ⚠ needs human approval:** {r['immediate_action']}")
                            if r.get("caution"):
                                st.caption(f"Caution: {r['caution']}")
                        else:
                            st.markdown(f"**Next best action:** {r['immediate_action']}")
                    if r.get("expected_benefit"):
                        st.markdown(f"**Expected benefit:** {r['expected_benefit']} *(playbook statement, not measured)*")
                    st.markdown(f"**Why:** {r['why']}")
                    ex = r.get("explanation") or {}
                    labels = [("observed", "Observed"), ("correlated", "Correlated"),
                              ("possible_explanations", "Possible explanation (not confirmed)"),
                              ("predicted", "Predicted (estimate)")]
                    parts = [f"**{lab}:** " + " ".join(ex[k]) for k, lab in labels if ex.get(k)]
                    if parts:
                        st.markdown("  \n".join(parts))
                    imp, er = r.get("impact") or {}, r.get("expected_recovery") or {}
                    if imp:
                        st.markdown("**Impact:** " + " · ".join(f"{k.replace('_', ' ')}: "
                                                                 f"{', '.join(v) if isinstance(v, list) else v}"
                                                                 for k, v in imp.items()))
                    if er.get("minutes"):
                        st.markdown(f"**Expected recovery:** about {er['minutes']} min ({er['basis']})")
                    if r.get("checks"):
                        st.markdown("**Check:** " + " · ".join(map(str, r["checks"])))
                    st.caption(f"Confidence {r['confidence']} · based on {', '.join(map(str, r['based_on']))}")
                    for line in r.get("evidence") or []:
                        st.code(str(line), language=None)
        st.markdown("#### Ask the Advisor")
        quick_qs = ["What should I fix first?", "Which service is at risk?", "What keeps happening?"]
        if correlation.get("incidents"):
            quick_qs.append(f"What should I do about {correlation['incidents'][0]['incident_id']}?")
        qcols = st.columns(len(quick_qs))
        clicked_q = None
        for idx_q, (col_q, qq) in enumerate(zip(qcols, quick_qs)):
            if col_q.button(qq, key=f"adv_quick_{idx_q}", width="stretch"):
                clicked_q = qq
                st.session_state["advisor_q"] = qq
        q = st.text_input("Question", key="advisor_q", placeholder="why did VM 544fd51c fail?")
        modes = ["Agent – the LLM chooses which tools to call (Groq)", "Single answer – LLM words the facts",
                 "Facts only – no LLM"]
        mode = st.radio("Mode", modes, index=0, horizontal=True)
        st.caption("More examples: why is CPU high? · is disk full on nova-compute? · which hosts are affected? · "
                   "what evidence supports the prediction for VM a445709b?")
        ask_clicked = st.button("Ask", type="primary")
        run_q = clicked_q or (q.strip() if ask_clicked and q.strip() else None)
        if run_q:
            from agents import advisor
            with st.spinner("The Advisor is looking up the facts ..."):
                if mode == modes[0]:
                    res = advisor.agent_answer(run_q)
                else:
                    res = advisor.answer(run_q, use_llm=mode == modes[1])
            st.caption(f"Answered by: {res['engine']}")
            if res.get("tool_calls"):
                st.caption("Tools the agent chose: " + " → ".join(
                    f"{c['tool']}({', '.join(f'{k}={v}' for k, v in c['args'].items())})" for c in res["tool_calls"]))
            st.markdown(res["answer"])
            if res.get("removed"):
                with st.expander(f"Evidence check removed {len(res['removed'])} sentence(s)"):
                    for x in res["removed"]:
                        st.markdown(f"- ~~{x['sentence']}~~ – {'; '.join(x['problems'])}")
            if res.get("llm_errors") and not res["engine"].startswith("agent"):
                st.caption("LLM not used: " + " | ".join(res["llm_errors"]))
            with st.expander("Facts used for this answer"):
                st.json(res["facts"], expanded=False)
        elif advisor_out.get("sample_answers"):
            with st.expander("Pre-computed grounded answers"):
                for sa in advisor_out["sample_answers"]:
                    st.markdown(f"**{sa['question']}**")
                    st.markdown(sa["answer"])
    except Exception as e:
        section_failed("Advisor", e)

# ------------------------------------------------------------------ Custom Analysis: user-defined metrics
with tab_custom:
    import altair as alt
    from agents import custom

    st.subheader("Custom Analysis – define a metric, find its anomalies")
    st.caption("Choose which log lines to watch and what to measure. The agent learns that metric's normal level "
               "from the past windows and flags windows that break away from it, with evidence. Labels are never used.")

    saved = custom.load_specs()
    starts = ["Blank metric"] + list(custom.PRESETS) + [f"Saved: {x['name']}" for x in saved]
    start = st.selectbox("Start from", starts, help="A preset or a saved definition fills the form; change anything.")
    if start in custom.PRESETS:
        base = {**custom.DEFAULT, **custom.PRESETS[start]}
    elif start.startswith("Saved: "):
        base = {**custom.DEFAULT, **next(x for x in saved if x["name"] == start[7:])}
    else:
        base = dict(custom.DEFAULT)
    k = "cm_" + str(abs(hash(start)))  # new widget keys per starting point, so the form refills

    svc_opts = sorted(L["service"].unique())
    lvl_opts = _lvl_opts_cache
    tmpl_label = _tmpl_lbl_cache
    num_opts = [c for c in custom.NUMERIC_COLS if c in L and L[c].notna().any()]

    with st.form(k):
        c1, c2 = st.columns(2)
        name = c1.text_input("Metric name", base["name"], key=k + "name")
        measure = c2.selectbox("Measure per window", custom.MEASURES, index=custom.MEASURES.index(base["measure"]),
                               key=k + "meas", help="count = matching lines · rate = matching / all lines of the "
                               "service · mean/p95/max/sum = of a number")
        st.markdown("**Which log lines**")
        c1, c2 = st.columns(2)
        services = c1.multiselect("Services (empty = all)", svc_opts,
                                  [x for x in base["services"] if x in svc_opts], key=k + "svc")
        levels = c2.multiselect("Levels (empty = all)", lvl_opts,
                                [x for x in base["levels"] if x in lvl_opts], key=k + "lvl")
        c1, c2 = st.columns([3, 1])
        text = c1.text_input("Message contains", base["text"], key=k + "txt",
                             placeholder="e.g. timeout   or with regex: fail|refused")
        regex = c2.checkbox("Regex", bool(base["regex"]), key=k + "rx")
        templates = st.multiselect("Event templates (empty = all)", list(tmpl_label),
                                   [x for x in base["templates"] if x in tmpl_label],
                                   format_func=lambda t: tmpl_label.get(t, t), key=k + "tpl")
        st.markdown("**Number to measure** (only for mean / p95 / max / sum)")
        c1, c2 = st.columns(2)
        vc_opts = ["–"] + num_opts
        value_col = c1.selectbox("Parsed column", vc_opts,
                                 index=vc_opts.index(base["value_col"]) if base["value_col"] in vc_opts else 0,
                                 key=k + "vc")
        extract = c2.text_input("…or extract from message (regex, 1st group)", base["extract_regex"], key=k + "ex",
                                placeholder=r"e.g. time: ([\d.]+)")
        st.markdown("**When is it an anomaly**")
        c1, c2, c3, c4 = st.columns(4)
        window = c1.selectbox("Window", custom.WINDOWS, index=custom.WINDOWS.index(base["window"]), key=k + "win")
        nbase = c2.number_input("Baseline (past windows)", 5, 1440, int(base["baseline_windows"]), key=k + "nb")
        sigma = c3.slider("Sensitivity (σ)", 1.5, 8.0, float(base["sigma"]), 0.5, key=k + "sig",
                          help="Lower = more alerts")
        persist = c4.selectbox("Must repeat in … of 3 windows", [1, 2, 3], index=int(base["persist"]) - 1,
                               key=k + "per")
        c1, c2, c3 = st.columns(3)
        dirs = ["up", "down", "both"]
        direction = c1.selectbox("Direction", dirs, index=dirs.index(base["direction"]), key=k + "dir")
        thr = c2.text_input("Fixed threshold (optional)", "" if base["fixed_threshold"] is None
                            else str(base["fixed_threshold"]), key=k + "thr")
        split = c3.checkbox("Separate baseline per service", bool(base["split_by_service"]), key=k + "split")
        b1, b2 = st.columns(2)
        go = b1.form_submit_button("Run analysis", type="primary", width="stretch")
        go_save = b2.form_submit_button("Run and save definition", width="stretch")

    if go or go_save:
        spec = {"name": name.strip() or "My metric", "services": services, "levels": levels, "text": text,
                "regex": regex, "templates": templates, "measure": measure,
                "value_col": None if value_col == "–" else value_col, "extract_regex": extract.strip(),
                "window": window, "baseline_windows": int(nbase), "sigma": float(sigma), "persist": int(persist),
                "direction": direction, "split_by_service": split, "fixed_threshold": None}
        try:
            spec["fixed_threshold"] = float(thr) if thr.strip() else None
        except ValueError:
            st.warning("Fixed threshold must be a number – ignored.")
        try:
            with st.spinner("Computing the metric and its baseline ..."):
                st.session_state["custom_result"] = custom.compute(L, spec)
            if go_save:
                custom.save_spec(spec)
                st.toast(f"Saved '{spec['name']}'")
        except Exception as e:
            st.error(f"Could not compute this metric: {e}")
            st.session_state.pop("custom_result", None)

    res = st.session_state.get("custom_result")
    if res:
        st.markdown(f"**{res['spec']['name']}** – {res['description']}")
        ser, eps = res["series"], res["episodes"]
        c = st.columns(4)
        c[0].metric("Matching lines", f"{res['matched_lines']:,}")
        c[1].metric("Windows analysed", f"{len(ser):,}")
        c[2].metric("Anomalies", len(eps))
        c[3].metric("Groups", ser["group"].nunique() if len(ser) else 0)
        if res["note"]:
            st.info(res["note"])
        if len(ser):
            alt.data_transformers.disable_max_rows()
            groups = (ser.groupby("group")["flag"].sum().sort_values(ascending=False).index[:6].tolist())
            show = ser[ser["group"].isin(groups)]
            if len(groups) < ser["group"].nunique():
                st.caption(f"Chart shows the {len(groups)} groups with the most anomalies.")
            sel = alt.selection_interval(bind="scales", encodings=["x"])
            line = alt.Chart(show).mark_line(strokeWidth=1).encode(
                x=alt.X("window_start:T", title="Time"), y=alt.Y("value:Q", title=res["spec"]["name"]),
                color=alt.Color("group:N", title="Group"))
            basel = alt.Chart(show).mark_line(strokeDash=[4, 3], opacity=0.6).encode(
                x="window_start:T", y="baseline:Q", color=alt.Color("group:N", legend=None))
            pts = alt.Chart(show[show["flag"]]).mark_circle(size=90, color="red").encode(
                x="window_start:T", y="value:Q",
                tooltip=["group", "window_start", alt.Tooltip("value:Q", format=".4g"),
                         alt.Tooltip("baseline:Q", format=".4g"), alt.Tooltip("z:Q", format=".1f")])
            st.altair_chart((line + basel + pts).add_params(sel).properties(height=320))
            st.caption("Solid = metric, dashed = learned baseline, red dots = anomalous windows. Drag to zoom.")
        if eps:
            st.markdown("#### Anomalies for this metric")
            tbl = pd.DataFrame(eps)
            st.dataframe(tbl[["group", "start", "end", "peak_value", "baseline", "peak_sigma", "score",
                              "first_rise", "lead_time_s", "matching_lines", "reason"]],
                         width="stretch", hide_index=True)
            for e in eps[:15]:
                with st.expander(f"{e['group']} · {e['start']} · score {e['score']}"):
                    st.write(e["reason"])
                    if e["first_rise"]:
                        st.caption(f"Early signal: the metric started rising at {e['first_rise']} "
                                   f"({e['lead_time_s']} s before the alert).")
                    for line_ in e["evidence"]:
                        st.code(line_, language=None)
            st.download_button("Download results (JSON)", json.dumps(
                {"metric": res["spec"], "description": res["description"], "episodes": eps}, indent=2, default=str),
                file_name=f"custom_{res['spec']['name'].replace(' ', '_')}.json")

    if saved:
        with st.expander(f"Saved definitions ({len(saved)})"):
            for x in saved:
                a, b = st.columns([5, 1])
                a.markdown(f"**{x['name']}** – {custom.describe(x)}")
                if b.button("Delete", key="del_" + x["name"]):
                    custom.delete_spec(x["name"])
                    st.rerun()

# ------------------------------------------------------------------ Insights
with tab_ins:
    st.write("Plain-English summary of the findings (LLM: Groq, then Gemini; offline summary if neither is reachable).")
    saved = processed / "insights.md"
    if st.button("Generate insights", type="primary"):
        with st.spinner("Writing the summary ..."):
            from agents import insights
            out = insights.run({})
        st.caption(f"Engine: {out.get('insights_engine')}")
        if out.get("insights_errors") and out.get("insights_engine") == "offline":
            st.caption("LLM not reachable: " + " | ".join(out["insights_errors"]))
        st.markdown(out.get("insights_text", ""))
        iv = out.get("insights_verification") or {}
        if iv.get("sentences_removed"):
            with st.expander(f"Evidence check removed {iv['sentences_removed']} sentence(s) with facts not in the results"):
                for r in iv["removed"]:
                    st.markdown(f"- ~~{r['sentence']}~~ – {'; '.join(r['problems'])}")
        elif out.get("insights_engine") != "offline":
            st.caption("Evidence check: every sentence matches the analysis results.")
    elif saved.exists():
        st.markdown(saved.read_text(encoding="utf-8"))
