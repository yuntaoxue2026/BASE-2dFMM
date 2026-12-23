# BASE: Block-wise Adaptive Smoothing in a Structural Eigenbasis

Code, configuration and archived results for the paper

> **Structure-Adaptive Smoothing in a Structural Eigenbasis for Two-Dimensional
> Functional Mixed-Effects Models**
> Yuntao Xue, Faculty of Science, The Chinese University of Hong Kong
> Preprint: <https://doi.org/10.21203/rs.3.rs-12161663/v1>

BASE estimates the fixed-effect coefficient surface of a scalar covariate in
repeated functional data. It keeps the day-average direction, rotates day
contrasts into the eigenbasis of the residual marginal covariance, and stacks
temporal smoothers within each block by a plug-in SURE criterion. Orthogonality
makes the squared error additive over blocks, so basis learning and
block-specific flexibility can be assessed separately.

The repository contains:

- the BASE implementation and simulation data-generating processes (`src/base2dfmm`);
- the paired comparison with the author-code GCV smoother (`fbps`, refund 0.1-40);
- the basis-learning / block-adaptation ablations (Helmert basis, global
  weights, shared contrast weights);
- the NHANES mirror-data illustration (array construction, PSU folds, matched
  comparison, provenance audits);
- archived result tables, figure PDFs/PNGs and validation reports;
- the scripts that regenerate every table and figure and verify the archive.

## Repository layout

```text
BASE-2dFMM/
├── config/                  seeds, grids, replicate counts, dictionary scales
│   ├── simulations.json
│   ├── nhanes.json
│   └── figures.json
├── src/base2dfmm/           Python package
│   ├── dgp.py               simulation model and controlled scenarios
│   ├── regression.py        pointwise partial regression and influence pieces
│   ├── smoothers.py         temporal smoother dictionary
│   ├── basis.py             structural eigenbasis
│   ├── base.py              block SURE, stacking, BASE and ablation controls
│   ├── simulation.py        the three simulation experiments
│   ├── nhanes_build.py      analysis-ready NHANES arrays
│   ├── nhanes_compare.py    PSU folds, matched comparison, summaries
│   ├── tables.py            summary CSVs, LaTeX tables, ablation figure
│   ├── figures.py           paired-ISE and surface-example figures
│   └── verification.py      saved-output and regeneration checks
├── scripts/                 command-line entry points (see below)
│   ├── audit/               optional NHANES provenance audit tools
│   └── nhanes_upstream/     rebuild person / day / minute tables from raw data
├── R/                       GCV fits with refund 0.1-40 and pinned author code
├── data/
│   ├── derived/             analysis-ready NHANES arrays and manifests
│   └── provenance/          mirror checksums and manifest
├── results/                 archived tables, figures, fold outputs, evidence
├── tests/                   pytest suite
├── docs/                    reproducibility guide, data provenance, claim map
├── vendor/                  pinned comparator commit and fbps signature record
├── CITATION.cff, LICENSE, Makefile, pyproject.toml, requirements*.txt
└── .github/workflows/ci.yml
```

## Quick start

Python 3.13 is used for the reported results (3.10+ should work). R is only
needed to rerun the GCV comparator fits; the archived results and all Python
checks work without R.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e .
```

Verify the archived results (a few seconds, no R, no external data):

```bash
python3 scripts/verify_saved_results.py      # counts, pairings, folds, provenance
python3 scripts/validate_regeneration.py --no-write   # regenerates 10 BASE cases
python3 scripts/verify_figures.py            # figure summaries vs paired results
python3 -m pytest -q                         # unit + archive tests
```

`verify_saved_results.py` checks the 4,800 ablation runs, 500 paired GCV runs,
1,000 shared-contrast runs and 96 NHANES fold evaluations, including fold
isolation, summary arithmetic, equivalence records and provenance comparisons.
`validate_regeneration.py` re-simulates 10 BASE cases from the DGP and checks
the stored ISEs to `1e-10`, re-checks the fixed-operator risk identity and the
rotation invariance of the shared-contrast control.

## Reproducing the paper

All paths are relative to the repository root. `--root PATH` is accepted by
every Python script. Run `make verify` or the commands below.

| Step | Command | Output |
| --- | --- | --- |
| Paired GCV inputs and BASE fits | `python3 scripts/run_cao_study.py` | `results/cao/inputs/`, `results/cao/cao_input_manifest.csv` |
| Pinned comparator and GCV fits | `python3 scripts/fetch_cao_source.py` then `Rscript R/run_cao_gcv.R .` | `results/cao/cao_paired_replicates.csv`, `cao_equivalence.csv` |
| Ablation (basis and block weights) | `python3 scripts/run_ablation_study.py` | `results/ablation/ablation_*.csv` |
| Shared-contrast control | `python3 scripts/run_shared_contrast.py` | `results/ablation/fair_global_replicates.csv` |
| Tables and ablation figure | `python3 scripts/build_tables.py` | `results/tables/*.tex`, `results/ablation/fair_global_paired.csv`, `results/figures/ablation.*` |
| Surface examples | `python3 scripts/prepare_surface_examples.py` then `Rscript R/fit_surface_examples.R .` | `results/surface_examples/` |
| Figures | `python3 scripts/make_figures.py` and `python3 scripts/export_figure_pngs.py` | `results/figures/*.pdf|png`, `results/figures/png600/` |

The R steps need `refund` 0.1-40 and the pinned author source:

```bash
Rscript R/install_dependencies.R .     # installs into ./Rlib; or set BASE_R_LIB
python3 scripts/fetch_cao_source.py    # verifies SHA-256 of vendor/2DFMM.R
Rscript R/run_cao_gcv.R .
```

The NHANES illustration uses the archived arrays in `data/derived/` by default:

```bash
python3 scripts/prepare_nhanes_compare.py          # PSU folds and BASE fits
Rscript R/run_nhanes_gcv.R .                       # GCV fits on the same folds
python3 scripts/summarize_nhanes_compare.py        # paired and summary tables
python3 scripts/export_nhanes_equivalence.py       # fold inputs for equivalence check
Rscript R/check_nhanes_equivalence.R .             # official pipeline agreement
```

Rebuilding the derived arrays from the original NHANES files is optional and
requires `NHANES_SOURCE_ROOT`; see [docs/data_provenance.md](docs/data_provenance.md).

Set single-threaded BLAS for comparable timings:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

## Main results (archived)

Paired comparison with the author-code GCV fixed-effect smoother
(`n = 80`, `S = 10`, `T = 48`, 100 paired replicates per truth):

| Truth | BASE mean ISE | GCV mean ISE | Difference | Win rate | Reduction |
| --- | --- | --- | --- | --- | --- |
| Time only | 0.04035 | 0.07701 | -0.03666 | 0.99 | 47.6% |
| Day only | 0.03266 | 0.08270 | -0.05003 | 1.00 | 60.5% |
| Additive | 0.05522 | 0.08905 | -0.03383 | 0.95 | 38.0% |
| Low rank | 0.05905 | 0.07613 | -0.01708 | 0.83 | 22.4% |
| Localized full | 0.06237 | 0.08048 | -0.01811 | 0.76 | 22.5% |

Against a fixed Helmert basis, the learned basis helps most for day-only and
low-rank surfaces and loses slightly for time-only; against one shared contrast
weight vector, block-specific decisions win for four truths and lose all 200
time-only pairs (the shared weight is better there). See
`results/tables/*.tex` and the claim map in
[docs/claim_traceability.csv](docs/claim_traceability.csv).

## Data

- **NHANES**: public data from CDC (2011–2012 and 2013–2014 cycles). The
  minute-level source is the public CSV mirror
  <https://github.com/o-mdr/nhanes-pam-csv-data> (commit
  `4aa390eca64076790b19a223eab06853dc3533bf`), not a full local copy of the
  official PAXMIN XPT files.
- `data/derived/` holds the analysis-ready arrays (3,088 subjects for the main
  definition and 4,525 for the relaxed sensitivity definition) so the matched
  comparison can be reproduced without rebuilding 17 GB of source data.
- `results/provenance/` holds checksums, reconstruction audits and the limited
  official-range comparisons.
- Large upstream files are not redistributed; see
  [docs/data_provenance.md](docs/data_provenance.md) and
  [data/README.md](data/README.md).

## Environment

Reported results used an Apple M2 (macOS 14.5), Python 3.13.2, NumPy 2.2.4,
SciPy 1.17.1, pandas 3.0.3, matplotlib 3.10.9, and R 4.4.2 with refund 0.1-40
and fdapace/dplyr/Matrix/mvtnorm. Exact Python pins are in `requirements.txt`;
the recorded environment is in `results/environment.json` and
`results/runtime_metadata.json`. Newer NumPy/SciPy versions reproduce the
archived ISEs to about `1e-14`; the checks use tolerances of `1e-10`.

## Tests and validation

- `tests/test_dgp.py`, `test_regression.py`, `test_basis.py`,
  `test_smoothers.py`, `test_base.py`: unit tests for the simulation model,
  pointwise regression, orthonormal basis and loss decomposition, smoother
  dictionary, SURE stacking, rotation invariance and weighted fits.
- `tests/test_config.py`: configuration values, PSU fold assignment and the
  archived NHANES arrays.
- `tests/test_saved_results.py`: archive consistency and figure verification.
- `tests/test_regeneration.py`: marked `slow`; regenerates 10 BASE cases.

CI runs the verification scripts and pytest on Python 3.13
(`.github/workflows/ci.yml`).

## Citation and license

If you use this code, please cite the preprint (see `CITATION.cff`):

```bibtex
@misc{xue2026base,
  author = {Xue, Yuntao},
  title  = {Structure-Adaptive Smoothing in a Structural Eigenbasis for
            Two-Dimensional Functional Mixed-Effects Models},
  year   = {2026},
  doi    = {10.21203/rs.3.rs-12161663/v1}
}
```

Code is released under the MIT License (`LICENSE`). NHANES data are public;
the minute mirror and derived arrays remain subject to their source terms. The
pinned third-party comparator source is not redistributed.

## Contact

Yuntao Xue — <yuntao325@outlook.com>
