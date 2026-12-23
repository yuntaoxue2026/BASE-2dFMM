"""Saved-output verification and regeneration checks.

``verify_saved_results`` checks the archived result files (row counts, pairings,
score arithmetic, folds, provenance comparisons, equivalence records).
``validate_regeneration`` re-runs a small deterministic subset from the DGP.
``verify_figures`` checks the figure summaries against the paired results.
None of these reconstructs all inputs or re-runs the full GCV experiment.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import helmert

from .base import fit_block_adaptive, fit_shared_contrast
from .basis import structural_basis
from .config import load_config
from .dgp import generate_data
from .regression import raw_slope_influence
from .simulation import run_checks


def verify_saved_results(root) -> dict:
    """Validate the archived result tables and write ``results/validation_report.json``."""
    root = Path(root)
    R = root / "results"
    a = pd.read_csv(R / "ablation/ablation_replicates.csv")
    c = pd.read_csv(R / "cao/cao_paired_replicates.csv")
    f = pd.read_csv(R / "ablation/fair_global_replicates.csv")
    n = pd.read_csv(R / "nhanes/nhanes_paired.csv")
    assert len(a) == 4800 and len(c) == 500 and len(f) == 1000 and len(n) == 96
    assert a.ise.notna().all() and c.cao_ise.notna().all() and n.cao_discrepancy.notna().all()
    for _, g in a.groupby(["scenario", "rep"]):
        assert g.seed.nunique() == 1 and g.method.nunique() == 3
    m = n.base_discrepancy - n.cao_discrepancy
    assert np.max(abs(m - n.paired_difference)) < 1e-12
    fold = pd.read_csv(R / "nhanes/nhanes_folds.csv")
    assert fold.groupby(["dataset", "rep", "strata", "psu"]).fold.nunique().max() == 1
    for _, r in n.iterrows():
        z = np.load(R / "nhanes/folds" / f"{r.key}.npz")
        assert not set(z["seqn_train"]) & set(z["seqn_hold"])
    chain = json.loads((R / "provenance/chain_comparison.json").read_text())
    assert chain["minute_G"]["all_fields_equal"] and chain["minute_H"]["all_fields_equal"]
    assert not chain["person"]["mismatched_fields"] and not chain["paxday_daily"]["mismatched_fields"]
    assert all(chain["analysis_main"].values()) and all(chain["_sens"].values())
    assert all(json.loads((R / "provenance/archive_hash_check.json").read_text()).values())
    for name in ["raw_segment_comparison.json", "official_selected_samples.json"]:
        for row in json.loads((R / "provenance" / name).read_text()):
            assert max(row["max_abs_difference"].values()) == 0
    assert pd.read_csv(R / "nhanes/nhanes_official_equivalence.csv").max_surface_error.iloc[0] < 1e-8
    assert pd.read_csv(R / "cao/cao_equivalence.csv").max_difference.iloc[0] < 1e-8
    # Regenerate selected paired summaries as a useful saved-output check.
    z = pd.read_csv(R / "ablation/fair_global_paired.csv")
    for scenario, g in f.groupby("scenario"):
        b = a[(a.scenario == scenario) & (a.method == "BASE")]
        j = b.merge(g, on=["scenario", "rep", "seed"], suffixes=("_base", "_shared"))
        delta = j.ise_base - j.ise_shared
        row = z[z.scenario == scenario].iloc[0]
        assert abs(delta.mean() - row.difference) < 1e-12
    report = dict(
        status="PASS",
        scope="saved-output validation; not a fresh full experiment or raw-input reconstruction",
        counts=dict(ablation=len(a), cao=len(c), shared=len(f), nhanes=len(n)),
        official_full_minute_XPT_reconstructed=False,
        mirror_chain_reconstructed=True,
        retired_inference_experiments_required=False,
    )
    (R / "validation_report.json").write_text(json.dumps(report, indent=2))
    return report


def validate_regeneration(root, write_report: bool = True) -> dict:
    """Regenerate 10 BASE cases and check fold isolation and rotation invariance."""
    root = Path(root)
    cfg = load_config(root)["simulations"]
    spec = cfg["cao"]
    checks_out = run_checks(root, write=write_report)
    evidence = []
    c = pd.read_csv(root / "results/cao/cao_paired_replicates.csv")
    for k, t in enumerate(spec["truths"]):
        for rep in [0, 79]:
            seed = (
                spec["seed_base"]
                + spec["seed_truth_step"] * k
                + spec["seed_rep_step"] * rep
            )
            d = generate_data(
                spec["n_total"], spec["S"], spec["T"], t, spec["covariance"], seed
            )
            n_train = spec["n_train"]
            r, e, w = raw_slope_influence(
                d["Y"][:n_train], d["x"][:n_train], d["Z"][:n_train]
            )
            U = structural_basis(e)[0]
            f = fit_block_adaptive(r, e, w, U, method="stack")[0]
            old = c[(c.truth == t) & (c.rep == rep)].iloc[0]
            err = abs(np.mean((f - d["beta"]) ** 2) - old.base_ise)
            assert err < 1e-10
            evidence.append(dict(truth=t, rep=rep, seed=seed, base_ise_error=float(err)))
    d = generate_data(80, 7, 24, "full_2d", "nonseparable", 621)
    r, e, w = raw_slope_influence(d["Y"], d["x"], d["Z"])
    U = structural_basis(e)[0]
    H = np.column_stack([np.ones(7) / np.sqrt(7), helmert(7).T])
    err = np.max(abs(fit_shared_contrast(r, e, w, U) - fit_shared_contrast(r, e, w, H)))
    assert err < 1e-6
    retained = dict(
        regenerated_base_checks=evidence,
        contrast_shared_rotation_error=float(err),
    )
    if write_report:
        (root / "results/retained_checks.json").write_text(json.dumps(retained, indent=2))
    m = pd.read_csv(root / "results/nhanes/nhanes_paired.csv")
    assert len(m) == 96 and m.key.nunique() == 96
    folds = pd.read_csv(root / "results/nhanes/nhanes_folds.csv")
    assert folds.groupby(["dataset", "rep", "strata", "psu"]).fold.nunique().max() == 1
    for _, row in m.iterrows():
        z = np.load(root / "results/nhanes/folds" / f"{row.key}.npz")
        assert not set(z["seqn_train"]) & set(z["seqn_hold"])
    return dict(checks=checks_out, retained=retained, nhanes_pairs=len(m))


def verify_figures(root) -> str:
    """Check figure summaries and example arrays against the archived paired results."""
    root = Path(root)
    d = pd.read_csv(root / "results/cao/cao_paired_replicates.csv")
    summary = pd.read_csv(root / "results/tables/paired_ise_plot_summary.csv")
    assert len(summary) == 5 and len(d) == 500
    for _, row in summary.iterrows():
        g = d[d.truth == row.truth]
        delta = g.base_ise - g.cao_ise
        assert abs(row.difference - delta.mean()) < 1e-12
        assert abs(row.mcse - delta.std(ddof=1) / np.sqrt(100)) < 1e-12
        assert abs(row.win - np.mean(delta < 0)) < 1e-12
    m = pd.read_csv(root / "results/surface_examples/examples_manifest.csv")
    assert m.rep.eq(0).all() and m.truth.tolist() == ["t_only", "additive", "full_2d"]
    for _, row in m.iterrows():
        z = np.load(root / f"results/surface_examples/{row.truth}.npz")
        cao = np.loadtxt(
            root / f"results/surface_examples/{row.truth}_cao.csv", delimiter=","
        )
        g = d[(d.truth == row.truth) & (d.rep == 0)].iloc[0]
        assert abs(np.mean((z["BASE"] - z["truth"]) ** 2) - g.base_ise) < 1e-10
        assert abs(np.mean((cao - z["truth"]) ** 2) - g.cao_ise) < 1e-8
    assert all(
        (root / f"results/figures/{name}.pdf").exists()
        for name in ["paired_ise", "surface_examples", "ablation"]
    )
    return (
        "PASS: all 500 paired figure records, five summaries, three fixed-replicate "
        "examples, and displayed BASE/GCV ISEs."
    )
