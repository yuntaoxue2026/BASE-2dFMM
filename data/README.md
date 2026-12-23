# Data directory

The matched NHANES comparison runs from the archived analysis-ready arrays in
`derived/`. The original NHANES source files (about 18 GB) are not
redistributed.

## Contents

```text
data/
├── derived/
│   ├── nhanes_rmfd.npz              main arrays, 3,088 subjects
│   ├── nhanes_rmfd_sens.npz         sensitivity arrays, 4,525 subjects
│   ├── nhanes_rmfd_meta.csv         main subject metadata (3,088 x 32)
│   ├── nhanes_rmfd_meta_sens.csv    sensitivity metadata (4,525 x 32)
│   ├── nhanes_rmfd_manifest.json    filters, counts and summary statistics
│   └── nhanes_rmfd_manifest_sens.json
└── provenance/
    ├── mirror_manifest.json         mirror source and retrieval record
    └── mirror_sha256sum.txt         checksums of the 27 mirror volumes
```

Each `.npz` file contains `Y` of shape `(n, 7, 48)` (7 study days, 48
30-minute bins, mean `log1p(MIMS)` over valid minutes), `counts`, identifiers,
cycle, age, sex, BMI, education, income-to-poverty ratio, sleep hours, PHQ-9
score, four-year weight, stratum, PSU and weekday. Missing cells are `NaN`
(none in the retained complete arrays).

## Main and sensitivity definitions

| Dataset | Wear states | Min valid minutes per bin | Subjects |
| --- | --- | --- | --- |
| `nhanes_rmfd.npz` | 1, 2 | 20 | 3,088 |
| `nhanes_rmfd_sens.npz` | 1, 2, 4 | 10 | 4,525 |

## Checksums

```bash
shasum -a 256 data/derived/*
```

| File | SHA-256 |
| --- | --- |
| `nhanes_rmfd.npz` | `bf70f5fbefeb2016d17d10d03f5feb07e307e9a050c69b1c290d4c1b82225f21` |
| `nhanes_rmfd_sens.npz` | `20bcefbb6092b1434ec545606964da2514785b7ef9b602bc2e6976c47b3441e6` |
| `nhanes_rmfd_meta.csv` | `52b57d7da6e5fb6e43fa9cd94ea5cdfda211cb0fb1f8c41988f5239d91e41caf` |
| `nhanes_rmfd_meta_sens.csv` | `037825a68575233e9e72f4a4d81e38a3fafb921099ee63d3d6ff48a55baa5b65` |
| `nhanes_rmfd_manifest.json` | `c28bdededc4e74cd82b47a5e6d64c9b2a55da1e09633cb8318c95f2115d64e4d` |
| `nhanes_rmfd_manifest_sens.json` | `082ca37de0c343d58598aeee8cde35e497afb7993d8392983b534e58a7d83ac3` |

## Using the arrays

```bash
python3 scripts/prepare_nhanes_compare.py
Rscript R/run_nhanes_gcv.R .
python3 scripts/summarize_nhanes_compare.py
```

See [docs/reproducibility.md](../docs/reproducibility.md) for the full sequence.

## Rebuilding from source

The arrays were built from official CDC XPT files and the public minute-level
CSV mirror `o-mdr/nhanes-pam-csv-data` (commit
`4aa390eca64076790b19a223eab06853dc3533bf`). To rebuild them, set
`NHANES_SOURCE_ROOT` to a directory laid out as described in
[docs/data_provenance.md](../docs/data_provenance.md) and run the scripts in
`scripts/nhanes_upstream/` followed by `scripts/build_nhanes_arrays.py`.

`data/processed/` and `data/raw/` are ignored by git; only the derived arrays
and provenance records are tracked.

## Terms

NHANES data are public data from the U.S. Centers for Disease Control and
Prevention. The mirror and derived arrays remain subject to their source
terms. The repository's MIT License covers the code, not the data.
