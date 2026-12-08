"""Shared file helpers and paths for all LogPulse agents (the data contract lives here)."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw" / "openstack"
PROCESSED = ROOT / "data" / "processed"

PATHS = {
    "raw_dir": str(RAW_DIR),
    "logs": str(PROCESSED / "logs.parquet"),
    "windows": str(PROCESSED / "windows.parquet"),
    "instances": str(PROCESSED / "instance_features.parquet"),
    "summary": str(PROCESSED / "summary.json"),
    "findings": str(PROCESSED / "findings.json"),
    "correlation": str(PROCESSED / "correlation.json"),
    "predictions": str(PROCESSED / "predictions.json"),
    "advisor": str(PROCESSED / "advisor.json"),
    "verification": str(PROCESSED / "verification.json"),
    "trace": str(PROCESSED / "trace.json"),
}


def _file_sig(p: Path) -> tuple[int, int] | None:
    try:
        st = p.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


_DF_CACHE: dict[str, tuple[tuple[int, int], pd.DataFrame]] = {}


def clear_cache() -> None:
    _DF_CACHE.clear()


def save_df(df: pd.DataFrame, path: str) -> str:
    """Save as parquet; fall back to CSV if pyarrow is not installed."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(path, index=False)
        out = path
    except ImportError:
        out = str(Path(path).with_suffix(".csv"))
        df.to_csv(out, index=False)
    p = Path(out).resolve()
    sig = _file_sig(p)
    if sig is not None:
        _DF_CACHE[str(p)] = (sig, df.copy(deep=False))
    return out


def load_df(path: str) -> pd.DataFrame:
    p = Path(path)
    target = p if (p.suffix == ".parquet" and p.exists()) else p.with_suffix(".csv")
    if not target.exists():
        raise FileNotFoundError(f"{path} not found. Run the previous agent first.")
    resolved = target.resolve()
    key = str(resolved)
    sig = _file_sig(resolved)
    cached = _DF_CACHE.get(key)
    if cached is not None and sig is not None and cached[0] == sig:
        return cached[1].copy(deep=False)
    df = pd.read_parquet(resolved) if resolved.suffix == ".parquet" else pd.read_csv(resolved, low_memory=False)
    if sig is not None:
        _DF_CACHE[key] = (sig, df.copy(deep=False))
    return df.copy(deep=False)
