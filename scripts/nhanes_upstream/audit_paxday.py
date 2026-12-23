#!/usr/bin/env python3
"""Audit PAXDAY and verify the clock-minute chain.

PAXMIN has no clock column: ``clock_minute`` must be derived from the day's
start time in PAXDAY.  This script changes no data and answers three questions:

1. Is PAXDAY internally consistent (rows, days per person, PAXTMD == 1440,
   do the four state-minute counts sum to the valid/total minutes)?
2. Are consecutive days contiguous in sample index,
   ``SSNDP[d+1] - SSNDP[d] = 4800 * PAXTMD[d]``?
3. Are consecutive days contiguous in clock time,
   ``start_min[d+1] = (start_min[d] + PAXTMD[d]) mod 1440``?

Output
------
data/processed/paxday_daily.parquet
    One row per person-day, used by ``build_minute.py``.
results/provenance/audit_paxday.json
    Results of the three checks.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

COLS = ["SEQN", "PAXDAYD", "PAXDAYWD", "PAXSSNDP", "PAXMSTD", "PAXTMD",
        "PAXAISMD", "PAXVMD", "PAXMTSD", "PAXWWMD", "PAXSWMD", "PAXNWMD",
        "PAXUMD", "PAXLXSD", "PAXQFD"]


def audit_cycle(cyc: str) -> tuple[pd.DataFrame, dict]:
    raw = C.read_xpt("PAXDAY", cyc, COLS)
    df = pd.DataFrame({
        "seqn": raw["SEQN"].astype("int32"),
        "cycle": cyc,
        "day": raw["PAXDAYD"].astype("int8"),
        "weekday": raw["PAXDAYWD"].astype("int8"),
        "start_sample": raw["PAXSSNDP"].astype("int64"),
        "start_min": C.parse_hms(raw["PAXMSTD"]),
        "total_min": raw["PAXTMD"].astype("Int16"),
        "valid_min": raw["PAXVMD"].astype("Int16"),
        "mims_sum": raw["PAXMTSD"].astype("float64"),
        "wake_min": raw["PAXWWMD"].astype("Int16"),
        "sleep_min": raw["PAXSWMD"].astype("Int16"),
        "nonwear_min": raw["PAXNWMD"].astype("Int16"),
        "unknown_min": raw["PAXUMD"].astype("Int16"),
        "lux_sum": raw["PAXLXSD"].astype("float64"),
        "qc_count": raw["PAXQFD"].astype("Int32"),
        "aisleep_min": raw["PAXAISMD"].astype("Int32"),
    })
    df = df.sort_values(["seqn", "day"]).reset_index(drop=True)

    # Check 1: basic shape.
    per_person = df.groupby("seqn")["day"]
    n_days = per_person.transform("size")
    contiguous = per_person.apply(lambda s: s.iloc[-1] == len(s) and s.iloc[0] == 1)
    state_sum = (df["wake_min"].astype("float64") + df["sleep_min"].astype("float64")
                 + df["nonwear_min"].astype("float64") + df["unknown_min"].astype("float64"))

    # Checks 2 and 3: continuity between adjacent days of the same person.
    nxt = df.groupby("seqn")[["start_sample", "start_min", "total_min"]].shift(-1)
    same_person_next = df["seqn"].eq(df["seqn"].shift(-1))
    has_next = nxt["start_sample"].notna() & same_person_next

    sample_gap = (nxt["start_sample"] - df["start_sample"]) / C.SAMPLES_PER_MINUTE
    sample_ok = has_next & (sample_gap == df["total_min"].astype("float64"))

    clock_pred = (df["start_min"].astype("float64") + df["total_min"].astype("float64")) % 1440
    clock_ok = has_next & (clock_pred == nxt["start_min"].astype("float64"))

    checks = {
        "cycle": cyc,
        "years": C.CYCLE_YEARS[cyc],
        "rows_person_days": int(len(df)),
        "persons": int(df["seqn"].nunique()),
        "days_per_person": {str(k): int(v) for k, v in df.groupby("seqn").size().value_counts().sort_index().items()},
        "total_min_eq_1440_pct": round(float((df["total_min"] == 1440).mean() * 100), 2),
        "total_min_median": float(df["total_min"].median()),
        "total_min_min": int(df["total_min"].min()),
        "valid_le_total_pct": round(float((df["valid_min"] <= df["total_min"]).mean() * 100), 3),
        "state_sum_eq_valid_pct": round(float((state_sum == df["valid_min"].astype("float64")).mean() * 100), 3),
        "state_sum_eq_total_pct": round(float((state_sum == df["total_min"].astype("float64")).mean() * 100), 3),
        "persons_days_start_at_1_and_contiguous": int(contiguous.sum()),
        "start_min_distribution": {str(k): int(v) for k, v in
                                   df["start_min"].value_counts().head(6).sort_index().items()},
        "pairs_checked": int(has_next.sum()),
        "sample_continuity_ok": int(sample_ok.sum()),
        "sample_continuity_fail": int((has_next & ~sample_ok).sum()),
        "clock_continuity_ok": int(clock_ok.sum()),
        "clock_continuity_fail": int((has_next & ~clock_ok).sum()),
    }
    checks["sample_continuity_ok_pct"] = round(checks["sample_continuity_ok"] / checks["pairs_checked"] * 100, 4) if checks["pairs_checked"] else None
    checks["clock_continuity_ok_pct"] = round(checks["clock_continuity_ok"] / checks["pairs_checked"] * 100, 4) if checks["pairs_checked"] else None
    return df, checks


def main() -> int:
    C.require_source()
    C.ensure_dirs()
    frames, audits = [], []
    for cyc in C.CYCLES:
        df, checks = audit_cycle(cyc)
        frames.append(df)
        audits.append(checks)
        print(f"[{cyc}] person-days {checks['rows_person_days']:,}  persons {checks['persons']:,}  "
              f"complete days {checks['total_min_eq_1440_pct']}%")
        print(f"      sample-index continuity {checks['sample_continuity_ok']:,}/{checks['pairs_checked']:,} pairs  "
              f"({checks['sample_continuity_ok_pct']}%)")
        print(f"      clock continuity        {checks['clock_continuity_ok']:,}/{checks['pairs_checked']:,} pairs  "
              f"({checks['clock_continuity_ok_pct']}%)")
        print(f"      state minutes sum (=valid): {checks['state_sum_eq_valid_pct']}%   "
              f"(=total): {checks['state_sum_eq_total_pct']}%")

    daily = pd.concat(frames, ignore_index=True)
    daily.to_parquet(C.PROC / "paxday_daily.parquet", index=False)

    summary = {
        "source": "PAXDAY_G/H.xpt (official)",
        "checks": audits,
        "note": ("If clock_continuity is close to 100%, PAXMSTD is the clock time of the "
                 "day's first sample and clock_minute = start_min + (PAXSSNMP - start_sample)/4800 is valid."),
    }
    C.dump_json(summary, C.OUT / "audit_paxday.json")
    print(f"\npaxday_daily.parquet: {len(daily):,} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
