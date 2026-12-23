#!/usr/bin/env python3
"""Hash all local NHANES input files (XPT originals, mirror archives and CSVs).

Requires ``NHANES_SOURCE_ROOT``.  Writes ``results/provenance/input_sha256.csv``.
"""

import csv
import hashlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def source_root() -> Path:
    value = os.environ.get("NHANES_SOURCE_ROOT")
    if not value:
        raise SystemExit("Set NHANES_SOURCE_ROOT (see docs/data_provenance.md).")
    return Path(value)


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ext = source_root()
    records = []
    files = list((ext / "data/raw/nhanes").glob("*.xpt")) + list(
        (ext / "data/raw/paxmin").glob("data.7z.*")
    )
    for cyc in ["g", "h"]:
        files += sorted((ext / f"data/raw/paxmin/extracted/data/study-{cyc}").glob("*.csv"))
    for i, p in enumerate(files):
        records.append(
            dict(path=str(p.relative_to(ext)), bytes=p.stat().st_size, sha256=sha(p))
        )
        if i % 2000 == 0:
            print(i, "hashed", flush=True)
    target = ROOT / "results/provenance/input_sha256.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w") as f:
        w = csv.DictWriter(f, fieldnames=["path", "bytes", "sha256"])
        w.writeheader()
        w.writerows(records)
    print("complete", len(records))


if __name__ == "__main__":
    main()
