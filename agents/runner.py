"""Dataset discovery + run/caching helpers used by the dashboard (and usable from scripts).

- list_datasets(): every dataset the app can analyse (OpenStack folder, Loghub 2k samples, uploads)
- analyse(ds):     runs every agent on it (fail-safe), caches the outputs per dataset
- activate(ds):    copies a cached run into data/processed/ so every agent reads that dataset
"""
from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path

from agents.io_utils import PATHS, PROCESSED, ROOT, clear_cache
from agents.supervisor import OUTPUT_FILES

RAW = ROOT / "data" / "raw"
UPLOADS = ROOT / "data" / "uploads"
CACHE = PROCESSED / "cache"
CURRENT = PROCESSED / "current.json"
OUTPUT_KEYS = ["logs", "windows", "instances", "summary"]


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_").lower()


def list_datasets() -> list[dict]:
    out = []
    os_dir = RAW / "openstack"
    if any(os_dir.glob("*.log")):
        out.append({"name": "OpenStack – full (labelled failures)", "path": str(os_dir), "kind": "folder"})
    hub = RAW / "loghub-repo"
    if hub.exists():
        for d in sorted(p for p in hub.iterdir() if p.is_dir()):
            f = next(iter(sorted(d.glob("*_2k.log"))), None)
            if f:
                out.append({"name": f"Loghub – {d.name} (2k sample)", "path": str(f), "kind": "file"})
    if UPLOADS.exists():
        for f in sorted(UPLOADS.iterdir()):
            if f.is_file():
                out.append({"name": f"Uploaded – {f.name}", "path": str(f), "kind": "file"})
    for ds in out:
        ds["id"] = slug(ds["name"])
    return out


def save_upload(name: str, data: bytes) -> str:
    UPLOADS.mkdir(parents=True, exist_ok=True)
    target = UPLOADS / Path(name).name
    target.write_bytes(data)
    return str(target)


def _existing(path: str):
    p = Path(path)
    if p.exists():
        return p
    alt = p.with_suffix(".csv")
    return alt if alt.exists() else None


def cached(ds: dict) -> dict | None:
    meta = CACHE / ds["id"] / "run.json"
    return json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else None


def activate(ds: dict) -> dict:
    """Make a cached dataset the active one (copy its files into data/processed/)."""
    clear_cache()
    src = CACHE / ds["id"]
    meta = json.loads((src / "run.json").read_text(encoding="utf-8"))
    for f in src.iterdir():
        if f.name != "run.json":
            shutil.copy2(f, PROCESSED / f.name)
    # remove outputs of later agents that belong to another dataset
    for stale in OUTPUT_FILES:
        p = PROCESSED / stale
        if p.exists() and not (src / stale).exists():
            p.unlink()
    CURRENT.write_text(json.dumps({"id": ds["id"], "name": ds["name"]}), encoding="utf-8")
    return meta


def analyse(ds: dict, names: list[str] | None = None) -> dict:
    """Run every agent (fail-safe, see agents/supervisor.py) on one dataset and cache the result."""
    from agents.supervisor import run_all

    clear_cache()
    for stale in OUTPUT_FILES:
        (PROCESSED / stale).unlink(missing_ok=True)
    t0 = time.time()
    state = run_all({"input": ds["path"]}, names)
    dst = CACHE / ds["id"]
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for key in OUTPUT_KEYS:
        p = _existing(PATHS[key])
        if p:
            shutil.copy2(p, dst / p.name)
    for extra in OUTPUT_FILES:
        p = PROCESSED / extra
        if p.exists():
            shutil.copy2(p, dst / extra)
    meta = {"name": ds["name"], "path": ds["path"], "seconds": round(time.time() - t0, 1),
            "parser_stats": state.get("parser_stats", {}), "anomaly_summary": state.get("anomaly_summary", {}),
            "correlation_summary": state.get("correlation_summary", {}),
            "prediction_summary": state.get("prediction_summary", {}),
            "advisor_summary": state.get("advisor_summary", {}),
            "verification_summary": state.get("verification_summary", {}),
            "agents": {t["agent"]: t["status"] for t in state.get("trace", [])}}
    (dst / "run.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    CURRENT.write_text(json.dumps({"id": ds["id"], "name": ds["name"]}), encoding="utf-8")
    return meta


def current() -> dict | None:
    return json.loads(CURRENT.read_text(encoding="utf-8")) if CURRENT.exists() else None


def raw_preview(path: str, n: int = 5) -> list[str]:
    p = Path(path)
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.suffix in {".log", ".txt", ".jsonl"} and "label" not in f.name.lower())
        p = files[0] if files else None
    if not p:
        return []
    with open(p, encoding="utf-8", errors="replace") as fh:
        return [next(fh, "").rstrip("\n") for _ in range(n)]
