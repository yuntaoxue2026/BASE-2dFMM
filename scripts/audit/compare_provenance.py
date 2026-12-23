#!/usr/bin/env python3
"""Compare the rebuilt NHANES intermediate tables with an archived copy.

Optional historical provenance check.  It compares

* ``data/processed/{person,paxday_daily,minute_G,minute_H}.parquet`` against
  the same files under ``$NHANES_SOURCE_ROOT/data/processed``;
* with ``--archive-derived DIR``, the derived arrays ``nhanes_rmfd*.npz`` in
  ``data/derived`` against a previously archived copy in ``DIR``.

Writes ``results/provenance/chain_comparison.json``.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]


def source_root() -> Path:
    value = os.environ.get("NHANES_SOURCE_ROOT")
    if not value:
        raise SystemExit("Set NHANES_SOURCE_ROOT (see docs/data_provenance.md).")
    return Path(value)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--archive-derived",
        type=Path,
        default=None,
        help="Directory holding the previously archived nhanes_rmfd*.npz files.",
    )
    args = ap.parse_args()
    ext = source_root()
    out = {}
    for name in ["person", "paxday_daily", "minute_G", "minute_H"]:
        a = ROOT / f"data/processed/{name}.parquet"
        b = ext / f"data/processed/{name}.parquet"
        if name.startswith("minute"):
            aa = pq.ParquetFile(a)
            bb = pq.ParquetFile(b)
            same = aa.metadata.num_rows == bb.metadata.num_rows
            nr = 0
            for x, y in zip(aa.iter_batches(batch_size=250000), bb.iter_batches(batch_size=250000)):
                same = bool(same and x.equals(y))
                nr += x.num_rows
            out[name] = dict(rows=nr, old_rows=bb.metadata.num_rows, all_fields_equal=same)
        else:
            aa = (
                pd.read_parquet(a)
                .sort_values(["seqn"] + (["day"] if name == "paxday_daily" else []))
                .reset_index(drop=True)
            )
            bb = (
                pd.read_parquet(b)
                .sort_values(["seqn"] + (["day"] if name == "paxday_daily" else []))
                .reset_index(drop=True)
            )
            common = list(set(aa.columns) & set(bb.columns))
            bad = []
            for k in common:
                a1 = aa[k].astype("string").fillna("NA")
                b1 = bb[k].astype("string").fillna("NA")
                try:
                    equal = np.allclose(
                        pd.to_numeric(aa[k]), pd.to_numeric(bb[k]),
                        equal_nan=True, rtol=0, atol=0,
                    )
                except (TypeError, ValueError):
                    equal = (a1 == b1).all()
                if not equal:
                    bad.append(k)
            out[name] = dict(rows=len(aa), old_rows=len(bb), mismatched_fields=bad)
        print(name, out[name], flush=True)
    if args.archive_derived is not None:
        for tag in ["", "_sens"]:
            aa = np.load(ROOT / f"data/derived/nhanes_rmfd{tag}.npz")
            bb = np.load(args.archive_derived / f"nhanes_rmfd{tag}.npz")
            equal = {}
            for k in aa.files:
                if aa[k].dtype.kind in "fci":
                    equal[k] = bool(np.array_equal(aa[k], bb[k], equal_nan=True))
                else:
                    equal[k] = bool(np.array_equal(aa[k], bb[k]))
            out[tag or "analysis_main"] = equal
    out["qualification"] = (
        "Minute source is a CDC-derived third-party CSV mirror, not a complete CDC raw "
        "XPT reconstruction. Official header-range comparisons are limited checks."
    )
    target = ROOT / "results/provenance/chain_comparison.json"
    target.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
