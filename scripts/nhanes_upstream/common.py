"""Shared paths and helpers for the NHANES upstream reconstruction scripts.

The scripts rebuild the person, person-day and minute tables from official
NHANES XPT files (``$NHANES_SOURCE_ROOT/data/raw/nhanes``) and the public
minute-level CSV mirror (``$NHANES_SOURCE_ROOT/data/raw/paxmin/extracted/data``).
Intermediate tables are written to ``data/processed`` (not tracked in git).
"""

from pathlib import Path
import os
import json
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO
SOURCE = Path(os.environ.get("NHANES_SOURCE_ROOT", ""))
NHANES = SOURCE / "data/raw/nhanes"
MINUTE_SRC = SOURCE / "data/raw/paxmin/extracted/data"
PROC = REPO / "data/processed"
OUT = REPO / "results/provenance"

CYCLE_YEARS = {"G": "2011-2012", "H": "2013-2014"}
CYCLES = ("G", "H")
SAMPLES_PER_MINUTE = 4800
CYCLE_DIR = {"G": "study-g", "H": "study-h"}


def require_source() -> None:
    """Stop with a clear message when NHANES_SOURCE_ROOT is not configured."""
    if not str(SOURCE):
        raise SystemExit(
            "Set NHANES_SOURCE_ROOT to the directory containing data/raw/nhanes "
            "and data/raw/paxmin (see docs/data_provenance.md)."
        )


def ensure_dirs():
    for d in [PROC, OUT]:
        d.mkdir(parents=True, exist_ok=True)


def minute_csv_dir(cycle):
    return MINUTE_SRC / CYCLE_DIR[cycle]


def read_xpt(name, cycle, usecols=None):
    import pyreadstat

    p = NHANES / f"{name}_{cycle}.xpt"
    df, _ = pyreadstat.read_xport(str(p))
    df.columns = [c.upper() for c in df.columns]
    return df[usecols].copy() if usecols else df


def dump_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def parse_hms(series):
    s = series.astype("string").str.strip().str.split(":", expand=True)
    hh = pd.to_numeric(s[0], errors="coerce")
    mm = pd.to_numeric(s[1], errors="coerce")
    ss = pd.to_numeric(s[2], errors="coerce").fillna(0)
    return (hh * 60 + mm + ss / 60).round().astype("Int64")


def to_int(series, dtype="Int8"):
    return pd.to_numeric(series.replace("", pd.NA), errors="coerce").astype(dtype)
