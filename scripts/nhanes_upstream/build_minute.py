#!/usr/bin/env python3
"""Build the minute table from the per-person CSV mirror and restore clock time.

Clock-time reconstruction
-------------------------
    sample offset = (PAXSSNMP - PAXSSNDP) / 4800      # 4800 = 80 Hz * 60 s
    clock_minute  = (PAXMSTD minutes + sample offset) mod 1440

``audit_paxday.py`` verifies that PAXMSTD and PAXTMD chain consistently across
days, so PAXMSTD is the clock time of the day's first sample.

Per-day grid check
------------------
For every (person, day) the clock offsets relative to the day start must be
exactly ``0, 1, ..., n-1`` with ``n == PAXDAY.PAXTMD``.  This covers both row
counts and grid continuity.

Output
------
data/processed/minute_G.parquet, minute_H.parquet
results/provenance/audit_minute_build.json

Usage
-----
    python scripts/nhanes_upstream/build_minute.py
    python scripts/nhanes_upstream/build_minute.py --limit 50   # smoke test
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

USE_COLS = ["SEQN", "PAXDAYM", "PAXDAYWM", "PAXSSNMP", "PAXTSM",
            "PAXMTSM", "PAXPREDM", "PAXTRANM", "PAXQFM"]

DTYPES = {
    "SEQN": "int32", "PAXDAYM": "int8", "PAXDAYWM": "int8", "PAXSSNMP": "int64",
    "PAXTSM": "int16", "PAXMTSM": "float32", "PAXPREDM": "int8",
    "PAXTRANM": "int8", "PAXQFM": "int16",
}

SCHEMA = pa.schema([
    ("seqn", pa.int32()),
    ("study_day", pa.int8()),
    ("clock_minute", pa.int16()),
    ("weekday", pa.int8()),
    ("mims", pa.float32()),
    ("wear_state", pa.int8()),
    ("transition", pa.bool_()),
    ("valid_seconds", pa.int16()),
    ("qc_count", pa.int16()),
])

FLUSH_FILES = 200


def load_lookup(cyc: str) -> pd.DataFrame:
    """Start clock minute and start sample index for every (person, day)."""
    d = pd.read_parquet(C.PROC / "paxday_daily.parquet",
                       columns=["seqn", "cycle", "day", "start_min", "start_sample", "total_min"])
    d = d[d["cycle"] == cyc]
    return d.rename(columns={"seqn": "SEQN", "day": "PAXDAYM"})


def process_file(path: Path, seqns: set[int], lookup: pd.DataFrame,
                 stats: dict) -> pd.DataFrame | None:
    df = pd.read_csv(path, usecols=USE_COLS, dtype=DTYPES)
    stats["rows_read"] += len(df)
    if df.empty or not df["SEQN"].iloc[0] in seqns:
        stats["rows_skipped_noncohort"] += len(df)
        return None

    m = df.merge(lookup, on=["SEQN", "PAXDAYM"], how="left")
    orphan = m["start_min"].isna()
    stats["rows_orphan_day"] += int(orphan.sum())
    m = m[~orphan]
    if m.empty:
        return None

    offset = (m["PAXSSNMP"] - m["start_sample"]) / C.SAMPLES_PER_MINUTE
    step_ok = (offset == offset.round())
    stats["rows_noninteger_offset"] += int((~step_ok).sum())

    cm = (m["start_min"].astype("float64") + offset.round()) % 1440
    cm = cm.round().astype("int16")

    # Per-day grid completeness: sorted(offset) must be 0..n-1 and n == PAXTMD.
    rel = ((cm.astype("float64") - m["start_min"].astype("float64")) % 1440).astype("int16")
    chk = pd.DataFrame({"seqn": m["SEQN"].to_numpy(),
                        "day": m["PAXDAYM"].to_numpy(),
                        "rel": rel.to_numpy()})
    chk = chk.sort_values(["seqn", "day", "rel"], kind="stable")
    chk["rank"] = chk.groupby(["seqn", "day"], sort=False).cumcount()
    grid_bad = int((chk["rel"].to_numpy() != chk["rank"].to_numpy()).sum())
    stats["days_grid_broken_cells"] += grid_bad

    sizes = (m.groupby(["SEQN", "PAXDAYM"], sort=False).size()
              .rename("n_csv").reset_index())
    joined = sizes.merge(lookup[["SEQN", "PAXDAYM", "total_min"]],
                         on=["SEQN", "PAXDAYM"], how="left")
    diff = joined["n_csv"] - joined["total_min"]
    stats["days_count_mismatch"] += int((diff != 0).sum())
    stats["days_checked"] += int(len(joined))
    if (diff != 0).any():
        bad = joined[diff != 0]
        stats["mismatch_examples"].append({
            "file": path.name,
            "pairs": bad[["SEQN", "PAXDAYM", "n_csv", "total_min"]]
                     .head(5).to_dict("records"),
        })

    out = pd.DataFrame({
        "seqn": m["SEQN"].astype("int32"),
        "study_day": m["PAXDAYM"].astype("int8"),
        "clock_minute": cm,
        "weekday": m["PAXDAYWM"].astype("int8"),
        "mims": m["PAXMTSM"].astype("float32"),
        "wear_state": m["PAXPREDM"].astype("int8"),
        "transition": m["PAXTRANM"].astype("int8") == 1,
        "valid_seconds": m["PAXTSM"].astype("int16"),
        "qc_count": m["PAXQFM"].astype("int16"),
    })
    stats["rows_written"] += len(out)
    return out


def build(cyc: str, seqns: set[int], limit: int | None) -> dict:
    src = C.minute_csv_dir(cyc)
    files = sorted(p for p in src.glob("*.csv") if not p.name.startswith("._"))
    if limit:
        files = files[:limit]

    lookup = load_lookup(cyc)
    stats = {
        "cycle": cyc, "files_total": len(files), "files_processed": 0,
        "rows_read": 0, "rows_skipped_noncohort": 0, "rows_written": 0,
        "rows_orphan_day": 0, "rows_noninteger_offset": 0,
        "days_checked": 0, "days_count_mismatch": 0, "days_grid_broken_cells": 0,
        "mismatch_examples": [],
    }

    out_path = C.PROC / f"minute_{cyc}.parquet"
    writer = pq.ParquetWriter(out_path, SCHEMA, compression="snappy")
    buf: list[pd.DataFrame] = []
    t0 = time.time()

    try:
        for i, path in enumerate(files, 1):
            part = process_file(path, seqns, lookup, stats)
            if part is not None and not part.empty:
                buf.append(part)
            if len(buf) >= FLUSH_FILES:
                writer.write_table(pa.Table.from_pandas(pd.concat(buf, ignore_index=True),
                                                        schema=SCHEMA, preserve_index=False))
                buf.clear()
            stats["files_processed"] += 1
            if i % 500 == 0:
                el = time.time() - t0
                rate = i / el
                print(f"  [{cyc}] {i}/{len(files)} files  {stats['rows_written']:,} rows  "
                      f"{rate:.1f} files/s  remaining {(len(files)-i)/rate/60:.1f} min", flush=True)
        if buf:
            writer.write_table(pa.Table.from_pandas(pd.concat(buf, ignore_index=True),
                                                    schema=SCHEMA, preserve_index=False))
            buf.clear()
    finally:
        writer.close()

    stats["output"] = str(out_path.relative_to(C.ROOT))
    stats["output_bytes"] = out_path.stat().st_size
    stats["elapsed_min"] = round((time.time() - t0) / 60, 2)
    stats["mismatch_examples"] = stats["mismatch_examples"][:20]
    return stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="Process only the first N files per cycle (smoke test)")
    ap.add_argument("--cycle", choices=list(C.CYCLES), default=None)
    args = ap.parse_args()
    C.require_source()
    C.ensure_dirs()

    person = pd.read_parquet(C.PROC / "person.parquet", columns=["cycle", "seqn", "in_cohort"])
    person = person[person["in_cohort"]]

    results = []
    cycles = [args.cycle] if args.cycle else list(C.CYCLES)
    for cyc in cycles:
        seqns = set(person.loc[person["cycle"] == cyc, "seqn"].tolist())
        print(f"\n=== cycle {cyc}: cohort {len(seqns):,} persons, building minute table ===", flush=True)
        st = build(cyc, seqns, args.limit)
        results.append(st)
        print(f"  wrote {st['rows_written']:,} rows -> {st['output']} "
              f"({st['output_bytes']/1048576:.0f} MB, {st['elapsed_min']} min)", flush=True)
        print(f"  non-cohort rows {st['rows_skipped_noncohort']:,}  orphan-day rows {st['rows_orphan_day']:,}  "
              f"non-integer offsets {st['rows_noninteger_offset']:,}", flush=True)
        print(f"  person-days checked {st['days_checked']:,}, row mismatches {st['days_count_mismatch']}, "
              f"grid-broken cells {st['days_grid_broken_cells']}", flush=True)

    C.dump_json({"runs": results,
                 "note": "Only in_cohort=True participants are written; non-cohort rows are counted only."},
                C.OUT / "audit_minute_build.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
