"""Ingestion & Parser Agent (P2) — works on ANY unstructured text log.

What it does, for every line of every .log file:
  1. detects the timestamp format automatically (ISO, syslog, HDFS, BGL, Apache, Android, Spark, ...)
  2. finds the log level (or infers it from words like "error", "failed", "timeout")
  3. finds the component / service that wrote the line
  4. finds an entity id that groups related lines (VM instance, HDFS block, Hadoop app, UUID)
  5. extracts optional numbers when present (HTTP status, response time, "took N seconds", OpenStack resources)
  6. masks variable values and mines event templates with Drain3
Labels are optional: per-line labels (BGL/Thunderbird style) or a labels file (anomaly_labels.txt / *label*.csv).

Run on its own:  python -m agents.parser [file or folder]   (default: data/raw/openstack/)
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path

import pandas as pd

from agents.io_utils import PATHS, RAW_DIR, ROOT, save_df

UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
MAX_SERVICES = 15  # rarer components are grouped as "other" so charts stay readable

# ---------------------------------------------------------------- timestamps
# (name, regex, strptime format or special parser). Order matters: most specific first.
TS_FORMATS = [
    ("bgl", re.compile(r"\b(\d{4}-\d{2}-\d{2}-\d{2}\.\d{2}\.\d{2}\.\d{6})\b"), "%Y-%m-%d-%H.%M.%S.%f"),
    ("iso", re.compile(r"\b(\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:[.,]\d{1,6})?)"), "iso"),
    ("healthapp", re.compile(r"\b(\d{8}-\d{2}:\d{2}:\d{2}:\d{3})\b"), "%Y%m%d-%H:%M:%S:%f"),
    ("hdfs", re.compile(r"^(\d{6} \d{6})\b"), "%y%m%d %H%M%S"),
    ("spark", re.compile(r"\b(\d{2}/\d{2}/\d{2} \d{2}:\d{2}:\d{2})\b"), "%y/%m/%d %H:%M:%S"),
    ("apache", re.compile(r"\[\w{3} (\w{3} \d{2} \d{2}:\d{2}:\d{2} \d{4})\]"), "%b %d %H:%M:%S %Y"),
    ("android", re.compile(r"^(\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3})\b"), "%m-%d %H:%M:%S.%f"),
    ("proxifier", re.compile(r"^\[(\d{2}\.\d{2} \d{2}:\d{2}:\d{2})\]"), "%m.%d %H:%M:%S"),
    ("syslog", re.compile(r"\b([A-Z][a-z]{2}\s+\d{1,2} \d{2}:\d{2}:\d{2})\b"), "%b %d %H:%M:%S"),
    ("epoch", re.compile(r"\b(1\d{9})\b"), "epoch"),
]


def parse_ts(text: str, fmt: str):
    try:
        if fmt == "iso":
            return datetime.fromisoformat(text.replace(",", ".").replace("T", " "))
        if fmt == "epoch":
            return datetime.fromtimestamp(int(text), tz=timezone.utc).replace(tzinfo=None)
        text = re.sub(r"\s+", " ", text)
        if "%Y" not in fmt and "%y" not in fmt:  # formats without a year: use a fixed placeholder year
            return datetime.strptime("2000 " + text, "%Y " + fmt)
        return datetime.strptime(text, fmt)
    except ValueError:
        return None


def detect_ts_format(lines: list[str]):
    scores = Counter()
    for line in lines[:300]:
        for name, rx, fmt in TS_FORMATS:
            m = rx.search(line)
            if m and parse_ts(m.group(1), fmt):
                scores[name] += 1
                break
    if not scores:
        return None
    best = scores.most_common(1)[0][0]
    return next(f for f in TS_FORMATS if f[0] == best)


# ---------------------------------------------------------------- levels
LEVEL_RX = re.compile(
    r"(?<![\w-])\[?(TRACE|DEBUG|INFO|NOTICE|WARN(?:ING)?|ERROR|SEVERE|CRITICAL|FATAL|EMERG|ALERT|"
    r"trace|debug|info|notice|warn(?:ing)?|error|severe|crit(?:ical)?|fatal|emerg|alert|Info|Warning|Error)\]?(?![\w-])"
)
ANDROID_LEVEL_RX = re.compile(r"^\S+ \S+\s+\d+\s+\d+\s+([VDIWEF])\s")
LEVEL_MAP = {"WARN": "WARNING", "SEVERE": "ERROR", "CRIT": "CRITICAL", "EMERG": "FATAL", "ALERT": "CRITICAL",
             "NOTICE": "INFO", "TRACE": "DEBUG", "V": "DEBUG", "D": "DEBUG", "I": "INFO", "W": "WARNING",
             "E": "ERROR", "F": "FATAL"}
ERROR_WORDS = re.compile(r"\b(error|exception|fatal|fail(?:ed|ure|s)?|panic|crash(?:ed)?|corrupt(?:ed)?|segfault)\b", re.I)
WARN_WORDS = re.compile(r"\b(warn(?:ing)?|timeout|timed out|retry(?:ing)?|denied|refused|unavailable|unreachable|"
                        r"invalid|break-in|killed|lost|unknown)\b", re.I)


def norm_level(raw: str) -> str:
    up = raw.upper()
    return LEVEL_MAP.get(up, LEVEL_MAP.get(up[:4], up))


# ---------------------------------------------------------------- ids and numbers
ENTITY_RX = [
    re.compile(r"\[instance: (" + UUID + r")\]"),                    # OpenStack VM
    re.compile(r"\b(blk_-?\d+)\b"),                                 # HDFS block
    re.compile(r"\b((?:appattempt|application|container|job|task|attempt)_\d+(?:_\d+)+)\b"),  # Hadoop/YARN
    re.compile(r"(?<!req-)\b(" + UUID + r")\b"),                     # any other UUID (not request ids)
]
REQ_RX = re.compile(r"\b(req-" + UUID + r")\b")
CTX_RX = re.compile(r"^(?:\[(?:req-[^\]]*|[-\s]+)\]\s*)+")
OPENSTACK_FILE_RX = re.compile(r"^(?P<svc>[\w-]+)\.log\S*\s")
HTTP_RX = re.compile(r'"(?:GET|POST|PUT|DELETE|HEAD|PATCH|OPTIONS) \S+ HTTP/[\d.]+"\s*(?:status:\s*)?(\d{3})')
RESP_RX = re.compile(r"\btime: ([\d.]+)\b")
TOOK_RX = re.compile(r"\b[Tt]ook (\d+(?:\.\d+)?)\s*(ms|milliseconds|s|sec|secs|seconds)\b(?: to ([a-z ]+?)(?: the instance| instance|\.|$))?")
RES_RX = re.compile(r"used_ram=(\d+)MB.*?used_disk=(\d+)GB.*?used_vcpus=(\d+)")
LINE_LABEL_RX = re.compile(r"^(\S+)\s+\d{10}\s+\d{4}\.\d{2}\.\d{2}\s")  # BGL / Thunderbird: "<label> <epoch> <date> ..."

# ---------------------------------------------------------------- masking + templates
MASKS = [
    (re.compile(UUID), "<ID>"),
    (re.compile(r"\breq-<ID>"), "<REQ>"),
    (re.compile(r"\bblk_-?\d+\b"), "<BLK>"),
    (re.compile(r"\b(?:appattempt|application|container|job|task|attempt)_\d+(?:_\d+)+\b"), "<APPID>"),
    (re.compile(r"\b[0-9a-f]{24,64}\b", re.I), "<HEX>"),
    (re.compile(r"\b0x[0-9a-fA-F]+\b"), "<HEX>"),
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b"), "<IP>"),
    (re.compile(r"(?<=name=)\S+"), "<HOST>"),
    (re.compile(r"(?<=host ')[^']+"), "<HOST>"),
    (re.compile(r"(?:/[\w.\-]+){2,}/?"), "<PATH>"),
    (re.compile(r"(?<![A-Za-z])-?\d+(?:\.\d+)?"), "<NUM>"),
]


@lru_cache(maxsize=16384)
def mask(text: str) -> str:
    for rx, token in MASKS:
        text = rx.sub(token, text)
    return re.sub(r"\s+", " ", text).strip()


class TemplateMiner:
    """Drain3 when installed; otherwise deterministic regex-mask templates."""

    def __init__(self):
        self.drain = None
        try:
            from drain3 import TemplateMiner as Drain
            from drain3.template_miner_config import TemplateMinerConfig

            cfg = TemplateMinerConfig()
            cfg.drain_sim_th = 0.5
            cfg.drain_depth = 4
            cfg.profiling_enabled = False
            self.drain = Drain(config=cfg)
        except ImportError:
            pass

    @property
    def engine(self) -> str:
        return "drain3" if self.drain else "regex-mask"

    def mine(self, masked: str) -> tuple[str, str]:
        if self.drain:
            r = self.drain.add_log_message(masked)
            return f"E{r['cluster_id']}", r["template_mined"]
        return "E" + hashlib.md5(masked.encode()).hexdigest()[:8], masked

    def final_templates(self) -> dict:
        if not self.drain:
            return {}
        try:
            return {f"E{c.cluster_id}": c.get_template() for c in self.drain.drain.clusters}
        except AttributeError:
            return {}


# ---------------------------------------------------------------- per-line parsing
COMPONENT_COLON_RX = re.compile(r"^\[?([A-Za-z][\w.$\-/]*?)(?:\(\S*?\))?(?:\[\d+\])?\]?:$")


def split_header(rest: str, level_span):
    """Return (component, message) from the text after the timestamp."""
    stripped = rest.strip()
    # 0) pipe-delimited lines (e.g. HealthApp: "|Component|pid|message")
    if stripped.startswith("|") and stripped.count("|") >= 3:
        parts = stripped.strip("|").split("|")
        return parts[0], "|".join(parts[2:]).strip()
    tokens = stripped.split()
    # 1) a "name:" token in the first 6 tokens (HDFS, Hadoop, Spark, syslog, Android, ...)
    for i, tok in enumerate(tokens[:6]):
        m = COMPONENT_COLON_RX.match(tok)
        if m and not tok.startswith("http"):
            return m.group(1).split("$")[0], " ".join(tokens[i + 1:])
    if level_span:
        before = [t for t in rest[: level_span[0]].split() if re.match(r"^[A-Za-z][\w.\-]*$", t)]
        after = rest[level_span[1]:].split()
        # 2) an ALL-CAPS word right before the level (BGL: "RAS KERNEL INFO ...")
        if before and before[-1].isupper() and len(before[-1]) > 1:
            return before[-1], rest[level_span[1]:].strip()
        if after:
            tok = after[0].strip(":")
            # 3) the token right after the level (OpenStack: "INFO nova.compute.manager ...")
            if re.match(r"^[A-Za-z][\w.\-]*$", tok):
                return tok, " ".join(after[1:]).lstrip("- ")
            # 4) a bracketed token after the level (Zookeeper: "[...:FastLeaderElection@774]")
            if tok.startswith("["):
                names = re.findall(r"[A-Za-z][\w.$]*", tok)
                if names:
                    return names[-1].split("$")[0], " ".join(after[1:]).lstrip("- ")
        if before:
            return before[-1], rest[level_span[1]:].strip()
    return None, stripped


JSON_TIME_KEYS = ("timestamp", "time", "ts", "@timestamp", "datetime", "date", "asctime")
JSON_LEVEL_KEYS = ("level", "severity", "levelname", "log.level", "loglevel")
JSON_MSG_KEYS = ("message", "msg", "log", "text", "event")
JSON_COMP_KEYS = ("service", "logger", "component", "name", "module", "app", "source")


def json_to_text(line: str):
    """Turn one JSON log line into (timestamp_text, level, component, message), or None."""
    try:
        obj = json.loads(line)
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None
    pick = lambda keys: next((str(obj[k]) for k in keys if k in obj and obj[k] not in (None, "")), None)
    msg = pick(JSON_MSG_KEYS)
    if msg is None:
        msg = " ".join(f"{k}={v}" for k, v in obj.items() if k not in JSON_TIME_KEYS + JSON_LEVEL_KEYS)
    return pick(JSON_TIME_KEYS), pick(JSON_LEVEL_KEYS), pick(JSON_COMP_KEYS), msg


def parse_file(path: Path, miner: TemplateMiner):
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    is_json = sum(l.lstrip().startswith("{") for l in lines[:100]) > 50
    if is_json:
        return parse_json_file(path, lines, miner)
    fmt = detect_ts_format(lines)
    synthetic_start = datetime(2000, 1, 1)
    src = "abnormal" if "abnormal" in path.name.lower() else ("normal" if "normal" in path.name.lower() else path.stem)
    has_line_labels = sum(bool(LINE_LABEL_RX.match(l)) for l in lines[:200]) > 100
    rows, last_ts, no_ts = [], None, 0
    ts_cache: dict[str, datetime | None] = {}
    for line in lines:
        if not line.strip():
            continue
        label = None
        body = line
        if has_line_labels:
            m = LINE_LABEL_RX.match(line)
            if m:
                label = 0 if m.group(1) == "-" else 1
                body = line[len(m.group(1)):].lstrip()
        svc = None
        if ".log" in body:
            m = OPENSTACK_FILE_RX.match(body)
            if m:
                svc = m.group("svc")
        # timestamp
        ts, rest = None, body
        if fmt:
            tm = fmt[1].search(body)
            if tm:
                raw_ts = tm.group(1)
                ts = ts_cache.get(raw_ts)
                if ts is None and raw_ts not in ts_cache:
                    ts = parse_ts(raw_ts, fmt[2])
                    if len(ts_cache) > 8192:
                        ts_cache.clear()
                    ts_cache[raw_ts] = ts
                rest = body[tm.end():]
        continuation = ts is None and fmt is not None
        if ts is None:
            no_ts += 1
            # unknown format: use line order as time (1 line = 1 second); else inherit previous time
            ts = last_ts if fmt else synthetic_start + timedelta(seconds=len(rows))
        last_ts = ts or last_ts
        # level
        am = ANDROID_LEVEL_RX.match(body) if fmt and fmt[0] == "android" else None
        head = rest[:120]
        lm = LEVEL_RX.search(head)
        if am:
            level, inferred, lspan = norm_level(am.group(1)), False, None
            rest = body[am.end():]
        elif lm:
            level, inferred, lspan = norm_level(lm.group(1)), False, lm.span()
        else:
            lspan = None
            inferred = True
            level = "ERROR" if ERROR_WORDS.search(rest) else ("WARNING" if WARN_WORDS.search(rest) else "INFO")
        component, message = split_header(rest, lspan)
        message = message or rest.strip()
        if message.startswith("["):
            message = CTX_RX.sub("", message) or message  # drop leading request-context blocks like "[req-... - - -]"
        if continuation and rows:  # stack-trace style line: belongs to the previous line's service
            svc, component = rows[-1]["service"], rows[-1]["component"]
        # ids and numbers (substring pre-checks avoid regex work on non-matching lines)
        entity = next((m.group(1) for rx in ENTITY_RX if (m := rx.search(body))), None) if ("-" in body or "_" in body) else None
        req = REQ_RX.search(body) if "req-" in body else None
        http = HTTP_RX.search(body) if "HTTP/" in body else None
        resp = RESP_RX.search(body) if "time:" in body else None
        took = TOOK_RX.search(body) if "ook " in body else None
        res = RES_RX.search(body) if "used_ram=" in body else None
        op_secs = None
        if took:
            op_secs = float(took.group(1)) / (1000 if took.group(2).startswith("m") else 1)
        tid, template = miner.mine(mask(message))
        rows.append({
            "timestamp": ts,
            "source": src,
            "service": svc or component or path.stem,
            "component": component or svc or path.stem,
            "level": level,
            "level_inferred": inferred,
            "entity_id": entity,
            "request_id": req.group(1) if req else None,
            "http_status": int(http.group(1)) if http else None,
            "response_time": float(resp.group(1)) if resp else None,
            "op": (took.group(3) or "").strip() or None if took else None,
            "op_seconds": op_secs,
            "used_ram_mb": int(res.group(1)) if res else None,
            "used_disk_gb": int(res.group(2)) if res else None,
            "used_vcpus": int(res.group(3)) if res else None,
            "template_id": tid,
            "template": template,
            "message": message,
            "line_label": label,
        })
    return rows, {"file": path.name, "timestamp_format": fmt[0] if fmt else "none (line order used)",
                  "lines": len(rows), "lines_without_timestamp": no_ts, "per_line_labels": has_line_labels}


def parse_json_file(path: Path, lines: list[str], miner: TemplateMiner):
    """JSON-lines logs: read fields by key, then reuse the same extraction + templates."""
    src = "abnormal" if "abnormal" in path.name.lower() else ("normal" if "normal" in path.name.lower() else path.stem)
    rows, last_ts, no_ts = [], None, 0
    for line in lines:
        parsed = json_to_text(line) if line.strip() else None
        if not parsed:
            continue
        ts_text, lvl, comp, message = parsed
        ts = None
        if ts_text:
            ts = pd.to_datetime(ts_text, errors="coerce", utc=True)
            ts = None if pd.isna(ts) else ts.tz_convert(None).to_pydatetime()
        if ts is None:
            no_ts += 1
            ts = last_ts or datetime(2000, 1, 1) + timedelta(seconds=len(rows))
        last_ts = ts
        if lvl:
            level, inferred = norm_level(lvl), False
        else:
            inferred = True
            level = "ERROR" if ERROR_WORDS.search(message) else ("WARNING" if WARN_WORDS.search(message) else "INFO")
        entity = next((m.group(1) for rx in ENTITY_RX if (m := rx.search(line))), None)
        req = REQ_RX.search(line)
        http = HTTP_RX.search(message)
        took = TOOK_RX.search(message)
        tid, template = miner.mine(mask(message))
        rows.append({
            "timestamp": ts, "source": src, "service": comp or path.stem, "component": comp or path.stem,
            "level": level, "level_inferred": inferred, "entity_id": entity,
            "request_id": req.group(1) if req else None,
            "http_status": int(http.group(1)) if http else None, "response_time": None,
            "op": None, "op_seconds": (float(took.group(1)) / (1000 if took.group(2).startswith("m") else 1)) if took else None,
            "used_ram_mb": None, "used_disk_gb": None, "used_vcpus": None,
            "template_id": tid, "template": template, "message": message, "line_label": None,
        })
    return rows, {"file": path.name, "timestamp_format": "json", "lines": len(rows),
                  "lines_without_timestamp": no_ts, "per_line_labels": False}


# ---------------------------------------------------------------- labels file (optional)
def load_label_ids(folders) -> set[str]:
    ids = set()
    for folder in folders:
        for f in list(folder.glob("anomaly_label*.txt")) + list(folder.glob("*label*.csv")):
            text = f.read_text(encoding="utf-8", errors="replace")
            if f.suffix == ".csv":
                df = pd.read_csv(f)
                if df.shape[1] >= 2:
                    lab = df.iloc[:, 1].astype(str).str.lower()
                    ids |= set(df.loc[lab.isin(["anomaly", "abnormal", "1", "true"]), df.columns[0]].astype(str))
            else:
                ids |= set(re.findall(UUID, text)) | set(re.findall(r"blk_-?\d+", text))
    return ids


def find_inputs(arg):
    if arg:
        p = Path(arg)
        if p.is_dir():
            return sorted(f for f in p.iterdir() if f.suffix in {".log", ".txt", ".jsonl", ".json", ""} and f.is_file()
                          and "label" not in f.name.lower())
        return [p]
    files = sorted(RAW_DIR.glob("*.log"))
    if files:
        return files
    sample = ROOT / "data" / "raw" / "loghub-repo" / "OpenStack" / "OpenStack_2k.log"
    return [sample] if sample.exists() else []


def run(state: dict | None = None) -> dict:
    state = dict(state or {})
    files = find_inputs(state.get("input"))
    if not files:
        raise FileNotFoundError(f"No .log files found (looked in {RAW_DIR}). Pass a file or folder.")
    miner = TemplateMiner()
    rows, per_file = [], []
    for f in files:
        r, info = parse_file(f, miner)
        rows += r
        per_file.append(info)
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df[df["timestamp"].notna()]
    final = miner.final_templates()
    if final:
        df["template"] = df["template_id"].map(final).fillna(df["template"])
    # labels: per-line labels win; otherwise a labels file keyed by entity id
    label_ids = load_label_ids({f.parent for f in files} | {RAW_DIR})
    if df["line_label"].notna().any():
        df["label"] = df["line_label"].fillna(0).astype(int)
    elif label_ids:
        df["label"] = df["entity_id"].astype(str).isin(label_ids).astype(int)
    else:
        df["label"] = 0
    df = df.drop(columns=["line_label"])
    # keep the most frequent services, group the rest
    top = df["service"].value_counts().head(MAX_SERVICES).index
    df["service"] = df["service"].where(df["service"].isin(top), "other")
    df["instance_id"] = df["entity_id"]  # kept for the other agents (generic entity: VM, block, app, ...)
    df = df.sort_values("timestamp").reset_index(drop=True)
    out = save_df(df, PATHS["logs"])

    stats = {
        "files": per_file,
        "lines_parsed": int(len(df)),
        "time_start": str(df["timestamp"].min()),
        "time_end": str(df["timestamp"].max()),
        "hours": round((df["timestamp"].max() - df["timestamp"].min()).total_seconds() / 3600, 2),
        "services": df["service"].value_counts().head(10).to_dict(),
        "levels": df["level"].value_counts().to_dict(),
        "levels_inferred_share": round(float(df["level_inferred"].mean()), 3),
        "templates": int(df["template_id"].nunique()),
        "template_engine": miner.engine,
        "entities": int(df["entity_id"].nunique()),
        "labelled_abnormal_lines": int(df["label"].sum()),
        "labelled_abnormal_entities": int(df.loc[df["label"] == 1, "entity_id"].nunique()),
        "http_lines": int(df["http_status"].notna().sum()),
        "response_time_lines": int(df["response_time"].notna().sum()),
        "resource_lines": int(df["used_ram_mb"].notna().sum()),
    }
    state.update({"logs_path": out, "parser_stats": stats})
    return state


if __name__ == "__main__":
    s = run({"input": sys.argv[1] if len(sys.argv) > 1 else None})
    print(f"Saved {s['logs_path']}")
    print(json.dumps(s["parser_stats"], indent=2, default=str))
