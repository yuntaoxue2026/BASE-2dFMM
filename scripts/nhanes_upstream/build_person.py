#!/usr/bin/env python3
"""Build the person table (one row per adult with PAM data).

Sources: official DEMO / SLQ / BMX / PAXHD XPT files for cycles G and H.

Output
------
data/processed/person.parquet
    All adults (18+) with a PAM status, with the ``in_cohort`` flag.
results/provenance/audit_person_flow.json
    Step-by-step cohort flow counts.

Definitions
-----------
* Main cohort: age >= 18, PAXSTS = 1 (minute data available), and
  SLD010H in [2, 12].
* SLD010H = 12 is the "12 hours or more" top code and is kept with an
  ``srh_capped`` flag; it is not treated as a continuous 12.
* Missing BMI is not an exclusion criterion; ``has_bmi`` is recorded.
* Four-year combined weight = WTMEC2YR / 2 (NHANES pooling rule).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

DEMO_COLS = ["SEQN", "RIDAGEYR", "RIAGENDR", "RIDRETH1", "DMDEDUC2",
             "INDFMPIR", "SDMVPSU", "SDMVSTRA", "WTMEC2YR", "WTINT2YR"]
SLQ_COLS = ["SEQN", "SLD010H", "SLQ050", "SLQ060"]
BMX_COLS = ["SEQN", "BMXBMI"]
PAXHD_COLS = ["SEQN", "PAXSTS", "PAXFDAY", "PAXLDAY", "PAXFTIME", "PAXETLDY", "PAXHAND"]


def build_cycle(cyc: str) -> tuple[pd.DataFrame, dict]:
    demo = C.read_xpt("DEMO", cyc, DEMO_COLS)
    slq_full = C.read_xpt("SLQ", cyc)
    slq = slq_full[[c for c in SLQ_COLS if c in slq_full.columns]].copy()
    bmx = C.read_xpt("BMX", cyc, BMX_COLS)
    hd = C.read_xpt("PAXHD", cyc, PAXHD_COLS)

    df = (demo.merge(slq, on="SEQN", how="left")
               .merge(bmx, on="SEQN", how="left")
               .merge(hd, on="SEQN", how="left"))

    df["cycle"] = cyc
    n_demo = len(df)
    df["adult18"] = df["RIDAGEYR"] >= 18
    df["pam_ok"] = df["PAXSTS"] == 1
    df["srh_valid"] = df["SLD010H"].between(2, 12)
    df["has_bmi"] = df["BMXBMI"].notna()
    df["in_cohort"] = df["adult18"] & df["pam_ok"] & df["srh_valid"]

    # The person table keeps adults only; the flow table still records where
    # younger participants were excluded (n_demo is taken before filtering).
    df = df[df["adult18"]].copy()

    out = pd.DataFrame({
        "cycle": df["cycle"],
        "seqn": df["SEQN"].astype("int32"),
        "age": df["RIDAGEYR"].astype("int16"),
        "sex": df["RIAGENDR"].astype("int8"),
        "race": df["RIDRETH1"].astype("Int8"),
        "edu": df["DMDEDUC2"].astype("Int8"),
        "pir": df["INDFMPIR"].astype("float32"),
        "srh_hours": df["SLD010H"].astype("float32"),
        "srh_capped": (df["SLD010H"] == 12),
        "bmi": df["BMXBMI"].astype("float32"),
        "has_bmi": df["has_bmi"],
        "slq050": df["SLQ050"].astype("Int8") if "SLQ050" in df else pd.NA,
        "slq060": df["SLQ060"].astype("Int8") if "SLQ060" in df else pd.NA,
        "pam_status": C.to_int(df["PAXSTS"]),
        "pam_start_weekday": C.to_int(df["PAXFDAY"]),
        "pam_last_day": C.to_int(df["PAXLDAY"]),
        "pam_first_time": df["PAXFTIME"].astype("string"),
        "pam_last_time": df["PAXETLDY"].astype("string"),
        "pam_hand": C.to_int(df["PAXHAND"]),
        "strata": df["SDMVSTRA"].astype("int16"),
        "psu": df["SDMVPSU"].astype("int8"),
        "wt_mec": df["WTMEC2YR"].astype("float64"),
        "wt_int": df["WTINT2YR"].astype("float64"),
        "wt_mec_4yr": (df["WTMEC2YR"] / 2).astype("float64"),
        "in_cohort": df["in_cohort"],
    })

    flow = {
        "cycle": cyc,
        "years": C.CYCLE_YEARS[cyc],
        "n_demo": int(n_demo),
        "n_adult18": int(len(df)),
        "n_adult_pam": int((df["adult18"] & df["pam_ok"]).sum()),
        "n_adult_pam_srh": int(df["in_cohort"].sum()),
        "n_adult_pam_srh_bmi": int((df["in_cohort"] & df["has_bmi"]).sum()),
        "n_srh_capped": int((df["in_cohort"] & (df["SLD010H"] == 12)).sum()),
        "srh_mean_h": round(float(df.loc[df["srh_valid"], "SLD010H"].mean()), 3),
        "srh_sd_h": round(float(df.loc[df["srh_valid"], "SLD010H"].std()), 3),
        "pam_hand_non_dominant": int((C.to_int(df.loc[df["pam_ok"], "PAXHAND"]) == 1).sum()),
        "n_strata": int(df["SDMVSTRA"].nunique()),
        "n_psu": int(df["SDMVPSU"].nunique()),
    }
    return out, flow


def main() -> int:
    C.require_source()
    C.ensure_dirs()
    frames, flows = [], []
    for cyc in C.CYCLES:
        df, flow = build_cycle(cyc)
        frames.append(df)
        flows.append(flow)
        print(f"[{cyc}] DEMO {flow['n_demo']:,} -> adults {flow['n_adult18']:,} -> "
              f"with minute data {flow['n_adult_pam']:,} -> main cohort {flow['n_adult_pam_srh']:,}")

    person = pd.concat(frames, ignore_index=True)
    person.to_parquet(C.PROC / "person.parquet", index=False)

    cohort = person[person["in_cohort"]]
    summary = {
        "cycles": flows,
        "total_person_rows": int(len(person)),
        "cohort_total": int(len(cohort)),
        "cohort_by_cycle": cohort["cycle"].value_counts().to_dict(),
        "cohort_age_mean": round(float(cohort["age"].mean()), 2),
        "cohort_pct_female": round(float((cohort["sex"] == 2).mean() * 100), 2),
        "cohort_bmi_missing": int((~cohort["has_bmi"]).sum()),
        "cohort_srh_capped": int(cohort["srh_capped"].sum()),
        "note": "person.parquet holds all adults with PAM status; modelling uses in_cohort=True",
    }
    C.dump_json(summary, C.OUT / "audit_person_flow.json")

    print(f"\nperson.parquet: {len(person):,} rows (including non-cohort members)")
    print(f"main cohort in_cohort=True: {len(cohort):,} persons  "
          f"G={summary['cohort_by_cycle'].get('G', 0):,} / H={summary['cohort_by_cycle'].get('H', 0):,}")
    print(f"self-reported sleep top-coded (12h+): {summary['cohort_srh_capped']} persons; "
          f"missing BMI: {summary['cohort_bmi_missing']} persons")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
