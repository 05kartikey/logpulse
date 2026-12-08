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


def save_df(df: pd.DataFrame, path: str) -> str:
    """Save as parquet; fall back to CSV if pyarrow is not installed."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(path, index=False)
        return path
    except ImportError:
        alt = str(Path(path).with_suffix(".csv"))
        df.to_csv(alt, index=False)
        return alt


def load_df(path: str) -> pd.DataFrame:
    p = Path(path)
    if p.suffix == ".parquet" and p.exists():
        return pd.read_parquet(p)
    alt = p.with_suffix(".csv")
    if alt.exists():
        return pd.read_csv(alt, low_memory=False)
    raise FileNotFoundError(f"{path} not found. Run the previous agent first.")
