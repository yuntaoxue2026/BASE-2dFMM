#!/usr/bin/env python3
"""Download limited official PAXMIN ranges and compare them with the mirror.

Fetches the first 1 MiB of PAXMIN_G/H (for the header-range check) and 256
records for two selected subjects per cycle via HTTP range requests, then
compares 200 records with the mirror CSV.  These limited transfers do not
constitute reconstruction from the complete official minute files.

Requires ``NHANES_SOURCE_ROOT`` (for PAXDAY XPT offsets and mirror CSVs).
Writes ``data/raw/PAXMIN_{G,H}_header.part``, ``data/raw/{cyc}_{sid}.part``,
``data/raw/{cyc}_{sid}.xpt`` and ``results/provenance/official_selected_samples.json``.
"""

import concurrent.futures
import json
import os
import subprocess
from pathlib import Path

import pandas as pd
import pyreadstat

ROOT = Path(__file__).resolve().parents[2]
BASE_URL = "https://ftp.cdc.gov/pub/NHANES/LargeDataFiles/PAXMIN_{cyc}.xpt"


def source_root() -> Path:
    value = os.environ.get("NHANES_SOURCE_ROOT")
    if not value:
        raise SystemExit("Set NHANES_SOURCE_ROOT (see docs/data_provenance.md).")
    return Path(value)


def fetch_range(cyc: str, start: int, end: int, target: Path) -> subprocess.CompletedProcess:
    expected = end - start + 1
    if target.exists() and target.stat().st_size == expected:
        return subprocess.CompletedProcess([], 0, "cached range segment", "")
    return subprocess.run(
        [
            "curl", "-L", "--fail", "--range", f"{start}-{end}", "--max-time", "45",
            "--write-out", "http=%{http_code} bytes=%{size_download}",
            BASE_URL.format(cyc=cyc), "-o", str(target),
        ],
        capture_output=True,
        text=True,
    )


def main() -> None:
    ext = source_root()
    out = ROOT / "data/raw"
    out.mkdir(parents=True, exist_ok=True)
    for cyc in ["G", "H"]:
        header = out / f"PAXMIN_{cyc}_header.part"
        p = fetch_range(cyc, 0, 1048575, header)
        if p.returncode != 0 or not header.exists():
            raise SystemExit(f"Could not fetch PAXMIN_{cyc} header: {p.stdout} {p.stderr}")
    jobs = []
    for cyc in ["G", "H"]:
        d, _ = pyreadstat.read_xport(str(ext / f"data/raw/nhanes/PAXDAY_{cyc}.xpt"))
        g = d.groupby("SEQN", sort=True).PAXTMD.sum()
        offset = g.cumsum() - g
        meta = pd.read_csv(ROOT / "data/derived/nhanes_rmfd_meta.csv")
        ids = meta.loc[meta.cycle == cyc, "seqn"].sort_values().to_numpy()
        for index in [len(ids) // 3, 2 * len(ids) // 3]:
            sid = int(ids[index])
            width = 104 if cyc == "G" else 106
            start = 2960 + width * int(offset.loc[sid])
            n = 256
            end = start + width * n - 1
            target = out / f"{cyc}_{sid}.part"
            jobs.append((cyc, sid, start, end, target))

    def fetch(job):
        cyc, sid, start, end, target = job
        p = fetch_range(cyc, start, end, target)
        record = dict(
            cycle=cyc, seqn=sid, start=start, end=end,
            returncode=p.returncode, transfer=p.stdout, stderr=p.stderr,
        )
        if p.returncode == 0 and target.stat().st_size == end - start + 1:
            header = (out / f"PAXMIN_{cyc}_header.part").read_bytes()[:2960]
            blob = header + target.read_bytes()
            blob += b" " * ((-len(blob)) % 80)
            tmp = out / f"{cyc}_{sid}.xpt"
            tmp.write_bytes(blob)
            raw, _ = pyreadstat.read_xport(str(tmp), row_limit=200)
            mirror = pd.read_csv(
                ext / f"data/raw/paxmin/extracted/data/study-{cyc.lower()}/{sid}.csv"
            ).iloc[:200]
            keys = ["SEQN", "PAXDAYM", "PAXDAYWM", "PAXSSNMP", "PAXTSM",
                    "PAXMTSM", "PAXPREDM", "PAXTRANM", "PAXQFM"]
            record["max_abs_difference"] = {
                k: float(
                    abs(pd.to_numeric(raw[k]).to_numpy() - pd.to_numeric(mirror[k]).to_numpy()).max()
                )
                for k in keys
            }
        return record

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        records = list(ex.map(fetch, jobs))
    target = ROOT / "results/provenance/official_selected_samples.json"
    target.write_text(json.dumps(records, indent=2))
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
