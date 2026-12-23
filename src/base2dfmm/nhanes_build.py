"""Build the analysis-ready NHANES repeated functional arrays.

Reads the processed person / day / minute tables produced by the upstream
reconstruction scripts (``scripts/nhanes_upstream``) from ``data/processed``
and the official DPQ XPT files from ``$NHANES_SOURCE_ROOT``.  Writes
``data/derived/nhanes_rmfd{tag}.npz``, the subject metadata CSV and a JSON
manifest.

Definitions (pre-specified before looking at any structure results):

* cohort: ``person.in_cohort == True``
* days: study days 2..8 (7 complete days; days 1 and 9 are partial by design)
* valid minutes: ``wear_state`` in the requested states; other states are
  treated as missing
* bin: 30-minute clock bin (48 bins/day); value = mean of ``log1p(MIMS)`` over
  valid minutes; a bin is valid if it has at least ``min_valid_minutes``
* complete array: all 7 x 48 bins valid
* eligibility: in_cohort, 7 days with ``total_min == 1440``, minimum daily
  ``wake_min >= 600``, complete PHQ-9, and non-missing age/sex/BMI
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

BINS_PER_DAY = 48
MIN_VALID_MINUTES = 20
MIN_WAKE_MINUTES = 600
DAYS = list(range(2, 9))


def source_root() -> Path:
    """External source root holding the official raw XPT files.

    Set ``NHANES_SOURCE_ROOT`` to a directory with
    ``data/raw/nhanes/{DEMO,SLQ,BMX,PAXHD,PAXDAY,DPQ}_{G,H}.xpt``.
    """
    value = os.environ.get("NHANES_SOURCE_ROOT")
    if not value:
        raise SystemExit(
            "Set NHANES_SOURCE_ROOT to the directory containing data/raw/nhanes "
            "and data/raw/paxmin (see docs/data_provenance.md)."
        )
    return Path(value)


def load_person(root: Path, raw_root: Path) -> pd.DataFrame:
    p = pd.read_parquet(root / "data/processed/person.parquet")
    p = p[p.in_cohort].copy()
    parts = []
    for cyc in ["G", "H"]:
        dpq = pd.read_sas(raw_root / f"data/raw/nhanes/DPQ_{cyc}.xpt")
        seqcol = [c for c in dpq.columns if "SEQN" in c.upper()][0]
        items = [c for c in dpq.columns if c.upper().startswith("DPQ0")]
        sub = dpq[[seqcol] + items].rename(columns={seqcol: "seqn"})
        sub["seqn"] = sub["seqn"].astype(int)
        for c in items:
            sub[c] = pd.to_numeric(sub[c], errors="coerce").replace({7: np.nan, 9: np.nan})
        sub["phq9"] = sub[items].sum(axis=1, min_count=len(items))
        sub["phq9_n_missing_items"] = sub[items].isna().sum(axis=1)
        sub["cycle"] = cyc
        parts.append(sub[["seqn", "cycle", "phq9", "phq9_n_missing_items"]])
    p = p.merge(pd.concat(parts, ignore_index=True), on=["seqn", "cycle"], how="left")
    return p


def day_eligibility(root: Path, p: pd.DataFrame) -> pd.DataFrame:
    day = pd.read_parquet(
        root / "data/processed/paxday_daily.parquet",
        columns=["seqn", "day", "total_min", "wake_min", "valid_min", "mims_sum"],
    )
    day = day[day.day.isin(DAYS) & day.seqn.isin(set(p.seqn))]
    g = day.groupby("seqn").agg(
        ndays=("day", "nunique"),
        n_full_days=("total_min", lambda v: int((v == 1440).sum())),
        min_wake=("wake_min", "min"),
        mean_wake=("wake_min", "mean"),
    )
    out = p.merge(g, on="seqn", how="left")
    out["eligible"] = (
        (out["ndays"] == 7)
        & (out["n_full_days"] == 7)
        & (out["min_wake"] >= MIN_WAKE_MINUTES)
        & out["phq9"].notna()
        & out["age"].notna()
        & out["sex"].notna()
        & out["bmi"].notna()
    )
    return out


def build_arrays(
    root: Path,
    seqns: list[int],
    states: tuple[int, ...],
    chunk: int = 500,
    min_valid_minutes: int = MIN_VALID_MINUTES,
):
    seqns = sorted(int(s) for s in seqns)
    n = len(seqns)
    index = {s: i for i, s in enumerate(seqns)}
    Y = np.full((n, len(DAYS), BINS_PER_DAY), np.nan, dtype=np.float32)
    counts = np.zeros((n, len(DAYS), BINS_PER_DAY), dtype=np.int16)
    day_of = {d: i for i, d in enumerate(DAYS)}
    for cyc in ["G", "H"]:
        path = root / f"data/processed/minute_{cyc}.parquet"
        for start in range(0, n, chunk):
            sub = seqns[start : start + chunk]
            table = pq.read_table(
                path,
                columns=["seqn", "study_day", "clock_minute", "mims", "wear_state"],
                filters=[
                    ("seqn", "in", sub),
                    ("study_day", ">=", DAYS[0]),
                    ("study_day", "<=", DAYS[-1]),
                    ("wear_state", "in", list(states)),
                ],
            )
            if table.num_rows == 0:
                continue
            d = table.to_pandas()
            d["row"] = d["seqn"].map(index).astype(np.int32)
            d["d"] = d["study_day"].map(day_of).astype(np.int8)
            d["b"] = (d["clock_minute"] // 30).astype(np.int8)
            d["y"] = np.log1p(np.clip(d["mims"].to_numpy(dtype=np.float64), 0, None))
            grp = d.groupby(["row", "d", "b"], sort=False)["y"].agg(["size", "mean"])
            r = grp.index.get_level_values(0).to_numpy()
            dd = grp.index.get_level_values(1).to_numpy()
            bb = grp.index.get_level_values(2).to_numpy()
            Y[r, dd, bb] = grp["mean"].to_numpy(dtype=np.float32)
            counts[r, dd, bb] = grp["size"].to_numpy(dtype=np.int16)
            print(f"  {cyc} chunk {start}-{start + len(sub)} rows={len(d)}", flush=True)
    ok_bin = counts >= min_valid_minutes
    complete = ok_bin.all(axis=(1, 2))
    return Y, counts, ok_bin, complete


def build_nhanes_arrays(
    root,
    states: tuple[int, ...] = (1, 2),
    min_valid_minutes: int = MIN_VALID_MINUTES,
    tag: str = "",
    raw_root=None,
) -> dict:
    """Build one derived NHANES array and its manifest; returns the manifest."""
    root = Path(root)
    raw_root = Path(raw_root) if raw_root is not None else source_root()
    out = root / "data" / "derived"
    out.mkdir(parents=True, exist_ok=True)
    p = load_person(root, raw_root)
    elig = day_eligibility(root, p)
    print(
        "in_cohort:",
        len(elig),
        "eligible before minute completeness:",
        int(elig.eligible.sum()),
    )
    elig = elig[elig.eligible].reset_index(drop=True)
    Y, counts, ok_bin, complete = build_arrays(
        root, elig.seqn.tolist(), states, min_valid_minutes=min_valid_minutes
    )
    print("minute arrays built:", Y.shape, "complete 7x48:", int(complete.sum()))
    keep = complete
    meta = elig.loc[keep].reset_index(drop=True)
    Yk = Y[keep]
    counts_k = counts[keep]
    np.savez_compressed(
        out / f"nhanes_rmfd{tag}.npz",
        Y=Yk.astype(np.float32),
        counts=counts_k.astype(np.int16),
        seqn=meta["seqn"].to_numpy(dtype=np.int64),
        cycle=meta["cycle"].to_numpy(dtype="U1"),
        age=meta["age"].to_numpy(dtype=np.float32),
        sex=meta["sex"].to_numpy(dtype=np.int8),
        bmi=meta["bmi"].to_numpy(dtype=np.float32),
        edu=meta["edu"].to_numpy(dtype=np.float32),
        pir=meta["pir"].to_numpy(dtype=np.float32),
        srh_hours=meta["srh_hours"].to_numpy(dtype=np.float32),
        phq9=meta["phq9"].to_numpy(dtype=np.float32),
        phq9_n_missing_items=meta["phq9_n_missing_items"].to_numpy(dtype=np.int8),
        wt_mec_4yr=meta["wt_mec_4yr"].to_numpy(dtype=np.float64),
        strata=meta["strata"].to_numpy(dtype=np.int16),
        psu=meta["psu"].to_numpy(dtype=np.int8),
        weekday=meta["pam_start_weekday"].to_numpy(dtype=np.int8),
    )
    meta.to_csv(out / f"nhanes_rmfd_meta{tag}.csv", index=False)
    manifest = {
        "processed_dir": "data/processed",
        "raw_dpq_source": "NHANES_SOURCE_ROOT/data/raw/nhanes",
        "source_files": [
            "data/processed/person.parquet",
            "data/processed/paxday_daily.parquet",
            "data/processed/minute_G.parquet",
            "data/processed/minute_H.parquet",
            "data/raw/nhanes/DPQ_G.xpt",
            "data/raw/nhanes/DPQ_H.xpt",
        ],
        "valid_wear_states": list(states),
        "days": DAYS,
        "bins_per_day": BINS_PER_DAY,
        "bin_minutes": 30,
        "min_valid_minutes_per_bin": min_valid_minutes,
        "min_daily_wake_minutes": MIN_WAKE_MINUTES,
        "response": "mean over valid minutes of log1p(MIMS) per 30-min bin",
        "cohort_in_cohort": int(len(p)),
        "eligible_before_minute_completeness": int(len(elig)),
        "complete_7x48": int(keep.sum()),
        "by_cycle": meta["cycle"].value_counts().to_dict(),
        "Y_mean": float(np.mean(Yk)),
        "Y_sd": float(np.std(Yk)),
        "Y_min": float(np.min(Yk)),
        "Y_max": float(np.max(Yk)),
        "phq9_mean": float(meta["phq9"].mean()),
        "phq9_sd": float(meta["phq9"].std()),
        "age_mean": float(meta["age"].mean()),
        "age_sd": float(meta["age"].std()),
        "bmi_mean": float(meta["bmi"].mean()),
        "sex_counts": meta["sex"].value_counts().to_dict(),
    }
    (out / f"nhanes_rmfd_manifest{tag}.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest
