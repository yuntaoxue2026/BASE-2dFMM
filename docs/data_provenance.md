# NHANES data provenance

This document describes where the NHANES illustration data come from, how the
analysis-ready arrays were built, what was audited, and what the repository
does not contain.

## 1. Sources

The illustration uses two NHANES cycles:

| Cycle | Years | Role |
| --- | --- | --- |
| G | 2011-2012 | person, day and minute tables |
| H | 2013-2014 | person, day and minute tables |

Two kinds of source files are involved.

**Official CDC XPT files** (downloaded from the NHANES website): `DEMO`,
`SLQ`, `BMX`, `PAXHD`, `PAXDAY` and `DPQ` for both cycles, expected under
`$NHANES_SOURCE_ROOT/data/raw/nhanes/{NAME}_{G,H}.xpt`. The local audit also
hashed `PAQ`, `SMQ` and `ALQ`, which are not read by the scripts in this
repository.

**Minute-level physical activity data** (`PAXMIN_G.xpt`, 8,125,196,000 bytes,
and `PAXMIN_H.xpt`, 9,351,691,760 bytes). These two official files were not
downloaded or reconstructed in full. Instead the analysis uses a public
per-person CSV mirror:

- repository: <https://github.com/o-mdr/nhanes-pam-csv-data>
- commit: `4aa390eca64076790b19a223eab06853dc3533bf` (2021-10-31)
- content: 14,693 CSV files, one per participant with `PAXSTS = 1`
  (6,917 in `study-g`, 7,776 in `study-h`), 16 columns matching the official
  `PAXMIN` XPT layout
- distribution: 27 7z volumes (`data.7z.001` to `data.7z.027`), 2.4 GB
  compressed, about 15.7 GB extracted; every volume's SHA-256 matches the
  upstream `sha256sum.txt` (`data/provenance/mirror_sha256sum.txt`,
  `data/provenance/mirror_manifest.json`, retrieved 2026-11-11)
- known difference: row counts differ from the official `PAXMIN` XPT files by
  -62 rows (cycle G) and -21 rows (cycle H), about 0.00008%, as recorded in
  the mirror documentation

The mirror is derived from CDC PAM records. It is not a copy of the official
XPT files, and the repository does not claim a full reconstruction from the
official minute files. Section 6 describes the limited official checks that
were performed.

## 2. Expected source layout

Only the optional rebuild and audit scripts need `NHANES_SOURCE_ROOT`:

```text
$NHANES_SOURCE_ROOT/
├── data/raw/nhanes/
│   ├── DEMO_G.xpt, SLQ_G.xpt, BMX_G.xpt, PAXHD_G.xpt, PAXDAY_G.xpt, DPQ_G.xpt
│   ├── DEMO_H.xpt, SLQ_H.xpt, BMX_H.xpt, PAXHD_H.xpt, PAXDAY_H.xpt, DPQ_H.xpt
│   └── (optionally PAQ, SMQ, ALQ XPT files)
├── data/raw/paxmin/
│   ├── data.7z.001 ... data.7z.027
│   └── extracted/data/
│       ├── study-g/<seqn>.csv      (6,917 files)
│       └── study-h/<seqn>.csv      (7,776 files)
└── data/processed/                 (optional archived copy for compare_provenance)
```

Intermediate tables built by the upstream scripts are written to the
repository's own `data/processed/`, which is ignored by git.

## 3. Reconstruction chain

| Step | Script | Inputs | Outputs |
| --- | --- | --- | --- |
| Person table | `scripts/nhanes_upstream/build_person.py` | DEMO, SLQ, BMX, PAXHD XPT | `data/processed/person.parquet`, `results/provenance/audit_person_flow.json` |
| Day audit | `scripts/nhanes_upstream/audit_paxday.py` | PAXDAY XPT | `results/provenance/audit_paxday.json` |
| Minute table | `scripts/nhanes_upstream/build_minute.py` | mirror CSVs, PAXDAY XPT | `data/processed/minute_G.parquet`, `minute_H.parquet`, `results/provenance/audit_minute_build.json` |
| Analysis arrays | `scripts/build_nhanes_arrays.py` | `data/processed/*`, DPQ XPT | `data/derived/nhanes_rmfd*.npz`, `*_meta.csv`, manifests |

**Person table.** Adults aged 18 or older with a PAM status; the modelling
cohort requires `PAXSTS = 1` and `SLD010H` in `[2, 12]`. The value 12 is the
"12 hours or more" top code and is kept with an `srh_capped` flag. Missing BMI
is not an exclusion criterion. The four-year weight is `WTMEC2YR / 2`. The
cohort contains 10,039 participants (G 4,916; H 5,123); 6,008 are eligible
before the minute-completeness requirement.

**Day audit.** Checks that `PAXDAY` person-days are contiguous, that
`PAXTMD` equals the summed valid minutes, and that `PAXMSTD`/`PAXTMD` chain
consistently across days. This establishes `PAXMSTD` as the clock time of the
first sample of the day.

**Minute table.** Clock time is restored as

```text
sample offset = (PAXSSNMP - PAXSSNDP) / 4800
clock minute  = (PAXMSTD + sample offset) mod 1440
```

where 4800 is 80 Hz times 60 seconds. For every person-day the clock offsets
relative to the day start must be exactly `0, 1, ..., n-1` with `n = PAXTMD`;
the audit recorded 0 orphan days, 0 non-integer offsets and 0 grid mismatches.
Output: 55,601,339 rows for G and 58,330,592 rows for H.

**Analysis arrays.** From the processed tables and the DPQ items:

- cohort: `in_cohort == True`;
- days: study days 2 to 8 (seven complete days; days 1 and 9 are partial by
  design);
- bins: 48 clock bins of 30 minutes per day;
- response: mean of `log1p(MIMS)` over valid minutes in a bin; a bin is valid
  when it has at least the threshold number of valid minutes;
- complete array: all 7 x 48 bins valid;
- eligibility: cohort member, seven days with `total_min == 1440`, minimum
  daily wake time at least 600 minutes, complete PHQ-9, and non-missing
  age, sex and BMI.

Two definitions are archived:

| Dataset | Wear states | Min valid minutes per bin | Subjects | Cycle G | Cycle H |
| --- | --- | --- | --- | --- | --- |
| main (`nhanes_rmfd.npz`) | 1, 2 | 20 | 3,088 | 1,519 | 1,569 |
| sensitivity (`nhanes_rmfd_sens.npz`) | 1, 2, 4 | 10 | 4,525 | 2,174 | 2,351 |

The main definition is the pre-specified primary one; the sensitivity
definition relaxes both the wear-state and the bin-validity rules. Both arrays
have shape `(n, 7, 48)` for `Y`, plus `counts`, identifiers, cycle, age, sex,
BMI, education, income-to-poverty ratio, sleep-hours item, PHQ-9 score,
four-year weight, stratum, PSU and weekday. The companion `*_meta.csv` files
keep the full person metadata, including the eligibility flow columns.

## 4. Archived derived files

`data/derived/` holds the arrays and manifests used by the matched
comparison. SHA-256 values refer to the files as distributed:

| File | Contents | SHA-256 |
| --- | --- | --- |
| `nhanes_rmfd.npz` | main arrays, `Y` shape (3088, 7, 48), 16 arrays | `bf70f5fbefeb2016d17d10d03f5feb07e307e9a050c69b1c290d4c1b82225f21` |
| `nhanes_rmfd_sens.npz` | sensitivity arrays, `Y` shape (4525, 7, 48), 16 arrays | `20bcefbb6092b1434ec545606964da2514785b7ef9b602bc2e6976c47b3441e6` |
| `nhanes_rmfd_meta.csv` | main metadata, 3,088 rows, 32 columns | `52b57d7da6e5fb6e43fa9cd94ea5cdfda211cb0fb1f8c41988f5239d91e41caf` |
| `nhanes_rmfd_meta_sens.csv` | sensitivity metadata, 4,525 rows, 32 columns | `037825a68575233e9e72f4a4d81e38a3fafb921099ee63d3d6ff48a55baa5b65` |
| `nhanes_rmfd_manifest.json` | counts, filters and summary statistics (main) | `c28bdededc4e74cd82b47a5e6d64c9b2a55da1e09633cb8318c95f2115d64e4d` |
| `nhanes_rmfd_manifest_sens.json` | counts, filters and summary statistics (sensitivity) | `082ca37de0c343d58598aeee8cde35e497afb7993d8392983b534e58a7d83ac3` |

Verify with:

```bash
shasum -a 256 data/derived/*
```

The manifests record the processed table names and the raw DPQ location as
paths relative to the source layout; no machine-specific absolute path is
stored.

## 5. Mirror and input checks

- `data/provenance/mirror_manifest.json` and `mirror_sha256sum.txt`: source
  repository, mirror proxy, retrieval time, and SHA-256 of the 27 archive
  volumes. `results/provenance/archive_hash_check.json` records that all 27
  match.
- `results/provenance/input_sha256.csv`: SHA-256 and size of 14,738 local
  input files (18 XPT files, the 27 archive volumes, and 14,693 extracted
  mirror CSVs). The paths are relative to `NHANES_SOURCE_ROOT`. Produced by
  `scripts/audit/hash_inputs.py`.
- `results/provenance/chain_comparison.json`: comparison of a full rebuild
  against an archived copy of the processed tables and derived arrays:
  person 11,977 rows, person-day 130,186 rows, minute G and H identical in all
  fields, and all fields of the main and sensitivity arrays equal. Produced by
  `scripts/audit/compare_provenance.py --archive-derived DIR`.

## 6. Limited official raw agreement

Two checks compare the mirror with the official CDC `PAXMIN` files using
HTTP range requests, without downloading the full files:

- **Header segments.** The first 1 MiB of `PAXMIN_G.xpt` and `PAXMIN_H.xpt`
  was parsed, and the first 8,000 records of the first subject in each file
  (subject 62161 for G, 73557 for H) were compared with the corresponding
  mirror rows. All nine fields (`SEQN`, `PAXDAYM`, `PAXDAYWM`, `PAXSSNMP`,
  `PAXTSM`, `PAXMTSM`, `PAXPREDM`, `PAXTRANM`, `PAXQFM`) have maximum
  absolute difference 0. Recorded in
  `results/provenance/raw_segment_comparison.json`.
- **Selected subjects.** Short record ranges (256 records each) were fetched
  at offsets derived from the official `PAXDAY` cumulative sample counts for
  two subjects per cycle (G 65450 and 68710; H 76973 and 80303), and 200
  records per subject were compared with the mirror. All nine fields have
  maximum absolute difference 0. Recorded in
  `results/provenance/official_selected_samples.json`.

These checks confirm that the mirror matches the official files on the tested
segments. They are not a full reconstruction from the official minute files.
The scripts are `scripts/audit/fetch_official_samples.py` (network access to
`ftp.cdc.gov`) and `scripts/audit/check_raw_segments.py`.

## 7. Scope and limitations

- The repository does not redistribute the raw NHANES files, the mirror
  archives, or the extracted CSV files; these total about 18 GB. Only the
  derived arrays (about 10 MB) and provenance records are included.
- The minute-level chain is rebuilt from the third-party CSV mirror, not from
  the official `PAXMIN` XPT files. The paper's NHANES results therefore rest
  on: the archived derived arrays, the mirror-based reconstruction, and the
  limited official range checks in Section 6.
- The matched comparison in the paper uses the archived arrays in
  `data/derived/`; it does not need the source tree.
- `results/validation_report.json` records
  `official_full_minute_XPT_reconstructed: false` and
  `mirror_chain_reconstructed: true` so this distinction stays visible.

## 8. Rebuild and audit commands

```bash
export NHANES_SOURCE_ROOT=/path/to/nhanes_source

# Rebuild processed tables and analysis arrays (writes data/processed, data/derived)
python3 scripts/nhanes_upstream/build_person.py
python3 scripts/nhanes_upstream/audit_paxday.py
python3 scripts/nhanes_upstream/build_minute.py
python3 scripts/build_nhanes_arrays.py --states 1,2 --min-valid-minutes 20
python3 scripts/build_nhanes_arrays.py --states 1,2,4 --min-valid-minutes 10 --tag _sens

# Provenance audits
python3 scripts/audit/hash_inputs.py
python3 scripts/audit/compare_provenance.py --archive-derived /path/to/old/derived
python3 scripts/audit/fetch_official_samples.py    # needs network
python3 scripts/audit/check_raw_segments.py
```

`pyarrow` and `pyreadstat` are required for these steps
(`pip install -e ".[nhanes]"`).

## 9. Terms

NHANES data are public data released by the U.S. Centers for Disease Control
and Prevention. The minute mirror and the derived arrays remain subject to the
terms of their sources. The MIT License in this repository covers the code,
not the underlying data.
