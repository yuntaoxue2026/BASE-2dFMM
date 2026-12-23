#!/usr/bin/env python3
"""Compare the official PAXMIN header range with the mirror for the first subject.

Requires ``NHANES_SOURCE_ROOT`` and the cached 1 MiB header segments created by
``scripts/audit/fetch_official_samples.py`` (``data/raw/PAXMIN_{G,H}_header.part``).
Writes ``results/provenance/raw_segment_comparison.json``.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat

ROOT = Path(__file__).resolve().parents[2]


def source_root() -> Path:
    value = os.environ.get("NHANES_SOURCE_ROOT")
    if not value:
        raise SystemExit("Set NHANES_SOURCE_ROOT (see docs/data_provenance.md).")
    return Path(value)


def main() -> None:
    external = source_root()
    rows = []
    for cyc in ["G", "H"]:
        header = ROOT / f"data/raw/PAXMIN_{cyc}_header.part"
        if not header.exists():
            raise SystemExit(
                "Missing data/raw/PAXMIN_{}_header.part; run "
                "scripts/audit/fetch_official_samples.py first.".format(cyc)
            )
        raw, meta = pyreadstat.read_xport(str(header), row_limit=8000)
        sid = int(raw.SEQN.iloc[0])
        raw = raw[raw.SEQN == sid]
        mirror = pd.read_csv(
            external / f"data/raw/paxmin/extracted/data/study-{cyc.lower()}/{sid}.csv"
        ).iloc[: len(raw)]
        errors = {}
        for col in ["SEQN", "PAXDAYM", "PAXDAYWM", "PAXSSNMP", "PAXTSM",
                    "PAXMTSM", "PAXPREDM", "PAXTRANM", "PAXQFM"]:
            a = pd.to_numeric(raw[col])
            b = pd.to_numeric(mirror[col])
            errors[col] = float(np.nanmax(abs(a.to_numpy() - b.to_numpy())))
        rows.append(
            dict(
                cycle=cyc,
                subject=sid,
                records_compared=len(raw),
                max_abs_difference=errors,
                official_file_bytes={"G": 8125196000, "H": 9351691760}[cyc],
                range_bytes=header.stat().st_size,
            )
        )
    target = ROOT / "results/provenance/raw_segment_comparison.json"
    target.write_text(json.dumps(rows, indent=2))
    print(rows)


if __name__ == "__main__":
    main()
