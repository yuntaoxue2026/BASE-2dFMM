# Reproducibility guide

This guide lists every experiment behind the paper, the command that reruns
it, the files it reads and writes, and how the output was checked against the
archive. All commands are run from the repository root; every Python script
also accepts `--root PATH`.

## What can be rerun with what

| Experiment | Paper item | Archived inputs | Python | R |
| --- | --- | --- | --- | --- |
| Paired GCV comparison | Table 1, Figure 1 | config only | inputs and BASE fits | `fbps` fits |
| Basis / block ablation | Table 2, Figure 3 | config only | all three methods | no |
| Shared-contrast control | Table 3 | ablation BASE rows | all fits | no |
| Surface examples | Figure 2 | paired replicates | selection and plotting | `fbps` fits |
| NHANES matched comparison | Tables 4 and 5 | `data/derived/` arrays | folds, BASE, summaries | `fbps` fits |
| NHANES rebuild and audits | Section 6.1 | external source tree | upstream + audit scripts | no |

The archived result tables, figure files and validation reports are already in
`results/`. R is only needed for the comparator fits; all verification scripts
and the unit tests run on Python alone.

## 1. Environment

Reported results used Python 3.13.2, NumPy 2.2.4, SciPy 1.17.1, pandas 3.0.3,
matplotlib 3.10.9 (recorded in `results/environment.json`) and R 4.4.2 with
refund 0.1-40, fdapace, dplyr, Matrix and mvtnorm.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e .
```

`requirements.txt` pins the reported Python versions; `requirements-dev.txt`
adds pytest. The optional extras `nhanes` (pyarrow, pyreadstat) and `figures`
(pymupdf) cover array rebuilding and PNG export.

For comparable timings, pin BLAS to one thread before running anything:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

Newer NumPy/SciPy versions reproduce the archived ISEs to roughly `1e-14`; all
archive checks use a `1e-10` tolerance. Bitwise identity across platforms or
BLAS builds is not claimed.

R packages are installed into `./Rlib` (override with `BASE_R_LIB`):

```bash
Rscript R/install_dependencies.R .
```

## 2. Seeds and configuration

Every seed, grid, replicate count and dictionary setting lives in `config/`:

| File | Key | Contents |
| --- | --- | --- |
| `config/simulations.json` | `cao` | n=100 (train 80), S=10, T=48, 100 reps, 5 truths |
| | `ablation` | n=80, S=7, T=24, 200 reps, 8 scenarios, controlled spectra |
| | `shared_contrast` | same grid, seeds and truths as the first five ablation scenarios |
| | `dictionary` | sigma_t in {0.5, 0.8, 1.0, 1.3, 1.8, 2.5}, constant candidate, zero candidate in contrast blocks |
| | `optimizer` | SLSQP, maxiter 100 (200 for the global-weight control), ftol 1e-12, min-score fallback |
| | `checks` | Monte Carlo seed 623, 20,000 draws, holdout check settings |
| `config/nhanes.json` | | 3 repeats, 2 folds, seed base 20261220, 4 targets, main and sensitivity definitions |
| `config/figures.json` | | fixed surface replicate 0, seeds, jitter seed 4871, PNG DPI |

Seed formulas (implemented in `src/base2dfmm/simulation.py`):

- Paired GCV study: `20261217 + 100003 * k + 97 * r`, where `k` is the index of
  the truth in `t_only, s_only, additive, low_rank, full_2d` and `r = 0..99`.
- Ablation: `20261218 + 100003 * min(k, 5) + 97 * r`, where `k` is the index of
  the scenario in `t_only, s_only, additive, low_rank, full_2d, aligned,
  misaligned, weak_gap` and `r = 0..199`. The last three scenarios are the
  controlled-spectrum cases (spectrum `3, 1.4, 0.7, 0.35, 0.15, 0.05`; for
  `weak_gap` a near-flat spectrum `linspace(1.05, 0.95, 6) * 5.65 / 6`; truth
  energy 1; extra noise sd 0.5).
- Shared-contrast control: same seeds as the corresponding ablation replicate,
  so the BASE rows of `ablation_replicates.csv` are reused directly.
- NHANES folds: `20261220 + rep` with `rep = 0, 1, 2`; whole PSUs are assigned
  to folds within stratum, balancing PSU counts.
- Surface examples: replicate 0 of `t_only`, `additive`, `full_2d`
  (seeds 20261217, 20461223, 20661229), fixed before looking at outcomes.

## 3. Paired comparison with the GCV smoother

```bash
python3 scripts/run_cao_study.py
python3 scripts/fetch_cao_source.py
Rscript R/run_cao_gcv.R .
python3 scripts/build_tables.py
```

1. `run_cao_study.py` simulates the 500 paired data sets (5 truths x 100
   replicates), fits BASE, and writes the raw training slopes, truths, the
   full-pipeline smoke input and the manifest to `results/cao/inputs/` and
   `results/cao/cao_input_manifest.csv`. The full-pipeline smoke input
   (`smoke_Y.csv`, `smoke_x.csv`) is a single `fmm2d` call used for the
   equivalence record.
2. `fetch_cao_source.py` downloads `2DFMM.R` from the pinned commit
   `63e8f38a2c04e2231765c60a5078ddab62f3c822` into `vendor/2DFMM.R` and checks
   its SHA-256 (`8fd04ac0...4f2`). If GitHub is unreachable, pass a local copy
   with `--source PATH`; the same hash check applies. The file is not
   redistributed in this repository.
3. `R/run_cao_gcv.R` checks that `refund` is 0.1-40 and that `fbps` uses GCV,
   verifies `fbps(t(r), knots=c(12,7))` against the full author pipeline
   (`fmm2d`, recorded in `results/cao/cao_equivalence.csv`), then fits the 500
   replicates and writes `results/cao/cao_paired_replicates.csv` and
   `R_session.txt`.
4. `build_tables.py` recomputes `results/cao/cao_summary.csv` and
   `results/tables/cao.tex` from the paired CSV.

Archived summary (`results/cao/cao_summary.csv`): mean ISE reduction 22-61%
across the five truths, BASE lower in 76-100 of 100 pairs.

## 4. Ablation and shared-contrast control

```bash
python3 scripts/run_ablation_study.py
python3 scripts/run_shared_contrast.py
python3 scripts/build_tables.py
```

- `run_ablation_study.py` fits BASE, a fixed Helmert basis with the same
  stacking rule, and BASE with one global weight vector (`BASE_global`) on
  8 scenarios x 200 paired replicates. It writes
  `results/ablation/ablation_replicates.csv` (4,800 rows),
  `ablation_paired.csv` and `ablation_summary.csv`.
- `run_shared_contrast.py` refits one shared weight vector for all contrast
  blocks on the first five scenarios and writes
  `results/ablation/fair_global_replicates.csv` (1,000 rows).
  `summarize_shared_contrast` (called by `build_tables.py`) writes
  `fair_global_paired.csv`.

Win rates count a replicate as a BASE win only when the paired difference
`ISE_BASE - ISE_comparator` is below `-1e-12`; absolute differences at or below
`1e-12` are ties. This matters for time-only truths, where BASE and the fixed
comparators produce the same fitted surface up to solver noise (some archived
differences are exactly 0, others about `1e-7`). With this rule the archived
`t_only` / Helmert win rate is 71/200 = 0.355, matching `basis.tex` and the
manuscript.

`--scenarios weak_gap` reruns a single scenario; `--reps N` runs fewer
replicates. Partial runs should use `--root` pointing at a scratch copy of the
repository (the scripts read `config/` and write under `results/` relative to
the root) so the archived files are not overwritten.

## 5. Tables and figures

```bash
python3 scripts/build_tables.py
python3 scripts/prepare_surface_examples.py
Rscript R/fit_surface_examples.R .
python3 scripts/make_figures.py
python3 scripts/export_figure_pngs.py
```

- `build_tables.py` writes `results/tables/{cao,basis,shared,nhanes,timing}.tex`,
  `results/cao/cao_summary.csv`, `results/ablation/fair_global_paired.csv`,
  `results/nhanes/matched_timing.csv` and the ablation figure
  (`results/figures/ablation.pdf|png`).
- `prepare_surface_examples.py` reconstructs replicate 0 of the three fixed
  truths with BASE and exports raw slopes for R
  (`results/surface_examples/*.npz`, `*_raw.csv`, `examples_manifest.csv`,
  `selection_rule.json`). `R/fit_surface_examples.R` fits the same training
  samples with `fbps(t(r), knots=c(12,7))` and writes `*_cao.csv`.
- `make_figures.py` draws Figure 1 (paired ISE distributions with paired mean
  intervals, from `results/cao/cao_paired_replicates.csv`, no new Monte Carlo)
  and Figure 2 (true, fitted and signed-error surfaces), checks the plotted
  metrics against the archived ISEs (`results/figure_validation.json`,
  `results/surface_examples/validated_metrics.csv`), and writes
  `results/tables/paired_ise_plot_summary.csv`.
- `export_figure_pngs.py` converts the PDFs to 600 dpi PNGs under
  `results/figures/png600/` and writes `conversion_manifest.json`.

## 6. NHANES matched comparison

Uses the archived arrays in `data/derived/` (3,088 subjects main; 4,525
sensitivity). No external data or `NHANES_SOURCE_ROOT` is needed.

```bash
python3 scripts/prepare_nhanes_compare.py
Rscript R/run_nhanes_gcv.R .
python3 scripts/summarize_nhanes_compare.py
python3 scripts/export_nhanes_equivalence.py
Rscript R/check_nhanes_equivalence.R .
python3 scripts/build_tables.py
```

- `prepare_nhanes_compare.py` assigns PSU folds for 3 repeats x 2 folds x 2
  datasets, fits BASE on every fold (weighted and unweighted, 4 targets),
  writes fold inputs and arrays to `results/nhanes/folds/`, and writes
  `results/nhanes/nhanes_folds.csv` and `nhanes_compare_manifest.csv`. The
  score is the mean squared discrepancy between the training final surface
  and the raw holdout slope. Use `--smoke` for one repeat, one target, one
  weight setting.
- `R/run_nhanes_gcv.R` fits the same training folds with `fbps` (knots
  `min(round(T/4), 35)` by `min(round(n_train/1.5), 35)`) and writes
  `folds/*_cao.csv` and `nhanes_compare_timed.csv`.
- `summarize_nhanes_compare.py` writes `nhanes_paired.csv` (96 paired folds)
  and `nhanes_summary.csv`.
- `export_nhanes_equivalence.py` exports the covariates and response of the
  `main_0_0_0_0` training fold. `R/check_nhanes_equivalence.R` fits the
  four-covariate model `fmm2d(Y ~ x + age + bmi + sex)` with the pinned author
  code and records the maximum difference from the `fbps` surface in
  `nhanes_official_equivalence.csv`.
- Timings are stage clocks: BASE fixed stage, GCV fixed stage, and the common
  regression stage are recorded separately; no end-to-end speed ratio is
  reported. Use single-threaded BLAS for comparable numbers.

## 7. Rebuilding the NHANES arrays (optional)

Requires the external source tree described in
[docs/data_provenance.md](data_provenance.md) and `NHANES_SOURCE_ROOT`.

```bash
export NHANES_SOURCE_ROOT=/path/to/nhanes_source
python3 scripts/nhanes_upstream/build_person.py
python3 scripts/nhanes_upstream/audit_paxday.py
python3 scripts/nhanes_upstream/build_minute.py
python3 scripts/build_nhanes_arrays.py --states 1,2 --min-valid-minutes 20
python3 scripts/build_nhanes_arrays.py --states 1,2,4 --min-valid-minutes 10 --tag _sens
```

This writes `data/processed/*.parquet` (not tracked), refreshes the manifests
under `results/provenance/`, and overwrites `data/derived/nhanes_rmfd*.npz`.
The upstream minute build reads about 166 million mirror rows; intermediate
parquet files total about 280 MB.

## 8. Provenance audits (optional)

Also require `NHANES_SOURCE_ROOT`; `fetch_official_samples.py` additionally
needs network access to `ftp.cdc.gov`.

```bash
python3 scripts/audit/hash_inputs.py
python3 scripts/audit/compare_provenance.py --archive-derived /path/to/old/derived
python3 scripts/audit/fetch_official_samples.py
python3 scripts/audit/check_raw_segments.py
```

Outputs are `results/provenance/input_sha256.csv`,
`chain_comparison.json`, `official_selected_samples.json` and
`raw_segment_comparison.json`. See
[docs/data_provenance.md](data_provenance.md) for what each audit covers and
what it does not.

## 9. Validation and tolerances

```bash
python3 scripts/verify_saved_results.py
python3 scripts/validate_regeneration.py --no-write
python3 scripts/verify_figures.py
python3 -m pytest -q
```

- `verify_saved_results.py` checks row counts (4,800 ablation, 500 paired GCV,
  1,000 shared contrast, 96 NHANES), replicate pairing, summary arithmetic,
  fold isolation (no subject or PSU in both folds), equivalence records,
  provenance comparisons and the saved summary tables. Writes
  `results/validation_report.json`.
- `validate_regeneration.py` regenerates the 10 BASE cases (5 truths x
  replicates 0 and 79), checks ISEs against `cao_paired_replicates.csv` to
  `1e-10`, reruns the deterministic algebra and Monte Carlo checks
  (`results/checks.json`), checks rotation invariance of the shared-contrast
  control and re-checks fold isolation. `--no-write` leaves
  `results/checks.json` and `results/retained_checks.json` untouched.
- `verify_figures.py` checks the figure summaries and example arrays against
  the paired results.
- `pytest` runs the unit tests and archive checks; `tests/test_regeneration.py`
  is marked `slow`.

Validation performed when this repository was assembled, in an environment
with Python 3.13.12, NumPy 2.5.5, SciPy 1.18.1 and pandas 3.1.2:

| Check | Result |
| --- | --- |
| Saved-output verification | PASS |
| Regeneration of 10 BASE cases | max ISE error about `3e-15` |
| Shared-contrast rotation check | error about `7e-16` |
| Full re-run, paired GCV study (500 rows) | max ISE difference `1.1e-13` |
| Full re-run, ablation (4,800 rows) | max ISE difference `7.8e-15` |
| Full re-run, shared contrast (1,000 rows) | max ISE difference `1.1e-14` |
| Regenerated tables | `cao.tex`, `shared.tex`, `nhanes.tex`, `timing.tex` identical; `basis.tex` identical after the tie rule above |
| Regenerated summary CSVs | last-digit float differences about `1e-16` |
| Smoke test, NHANES fold and summaries | discrepancies agree to about `1e-16` |

The three simulation experiments took about 40 seconds in total on an Apple
M2 with single-threaded BLAS. R comparator steps and the NHANES rebuild are
not included in that figure.

## 10. Script to output map

| Script | Main outputs |
| --- | --- |
| `scripts/run_cao_study.py` | `results/cao/inputs/*`, `results/cao/cao_input_manifest.csv` |
| `scripts/fetch_cao_source.py` | `vendor/2DFMM.R` |
| `R/run_cao_gcv.R` | `results/cao/cao_paired_replicates.csv`, `cao_equivalence.csv` |
| `scripts/run_ablation_study.py` | `results/ablation/ablation_*.csv` |
| `scripts/run_shared_contrast.py` | `results/ablation/fair_global_replicates.csv` |
| `scripts/build_tables.py` | `results/tables/*.tex`, summary CSVs, ablation figure |
| `scripts/prepare_surface_examples.py` | `results/surface_examples/*` (BASE and raw slopes) |
| `R/fit_surface_examples.R` | `results/surface_examples/*_cao.csv` |
| `scripts/make_figures.py` | `results/figures/paired_ise.*`, `surface_examples.*`, validation files |
| `scripts/export_figure_pngs.py` | `results/figures/png600/*` |
| `scripts/prepare_nhanes_compare.py` | `results/nhanes/folds/*`, fold and manifest CSVs |
| `R/run_nhanes_gcv.R` | `results/nhanes/folds/*_cao.csv`, `nhanes_compare_timed.csv` |
| `scripts/summarize_nhanes_compare.py` | `results/nhanes/nhanes_paired.csv`, `nhanes_summary.csv` |
| `scripts/export_nhanes_equivalence.py` | `results/nhanes/folds/equivalence_*.csv` |
| `R/check_nhanes_equivalence.R` | `results/nhanes/nhanes_official_equivalence.csv` |
| `scripts/build_nhanes_arrays.py` | `data/derived/nhanes_rmfd*` |
| `scripts/nhanes_upstream/*.py` | `data/processed/*`, `results/provenance/audit_*.json` |
| `scripts/audit/*.py` | `results/provenance/*` audit files |
| `scripts/verify_saved_results.py` | `results/validation_report.json` |
| `scripts/validate_regeneration.py` | `results/checks.json`, `results/retained_checks.json` |
| `scripts/verify_figures.py` | `results/figure_validation.json` |

## 11. Troubleshooting

- **`Set NHANES_SOURCE_ROOT ...`**: only the optional rebuild and audit scripts
  need it; the matched comparison works from `data/derived/`.
- **`fetch_cao_source.py` times out**: GitHub is unreachable. Download
  `2DFMM.R` at the pinned commit manually or copy it from a machine with
  access and run `python3 scripts/fetch_cao_source.py --source /path/to/2DFMM.R`.
- **R cannot find `refund`**: run `Rscript R/install_dependencies.R .` or set
  `BASE_R_LIB` to a library containing refund 0.1-40. The scripts stop if the
  installed refund version or the `fbps` selection argument differs.
- **Small differences in summary CSVs**: last-digit floating-point differences
  from different pandas/BLAS versions are expected; ISE-level agreement is
  around `1e-13` or better. Win rates can change only if a paired difference
  sits at the `1e-12` tie boundary.
- **Overwriting archived results**: every script writes relative to `--root`.
  For a trial run, copy `config/` and the needed inputs to a scratch directory
  and pass `--root` there.
