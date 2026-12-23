"""Simulation experiments reported in the paper.

Three experiments share the same data-generating model and dictionary:

* ``run_cao_study``          -- paired comparison with the author-code GCV
                                fixed-effect smoother (Table 1, Figure 1, 2).
* ``run_ablation_study``     -- learned basis vs fixed Helmert contrasts and
                                block-specific vs global weights (Table 2, 3).
* ``run_shared_contrast_study`` -- BASE mean block with one weight vector
                                shared by all contrast blocks (Table 3).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.linalg
from scipy.linalg import helmert

from .base import block_sure, fit_block_adaptive, fit_block_global, fit_shared_contrast
from .basis import structural_basis
from .config import load_config
from .dgp import (
    TRUTHS,
    generate_controlled_data,
    generate_data,
)
from .regression import raw_slope_influence
from .smoothers import smoother_matrices


def _cao_seed(spec: dict, truth_index: int, rep: int) -> int:
    return (
        spec["seed_base"]
        + spec["seed_truth_step"] * truth_index
        + spec["seed_rep_step"] * rep
    )


def run_checks(root, write: bool = True) -> dict:
    """Run deterministic checks of the loss decomposition and risk identity.

    Writes ``results/checks.json`` when ``write`` is true.  The Monte Carlo
    check uses 20,000 draws from the known covariance at a fixed operator.
    """
    root = Path(root)
    cfg = load_config(root)["simulations"]["checks"]
    S, T = 4, 9
    rng = np.random.default_rng(cfg["seed"])
    U = np.linalg.qr(rng.normal(size=(S, S)))[0]
    m = S * T
    C = rng.normal(size=(m, m))
    C = C @ C.T / m
    beta = rng.normal(size=m)
    Ls = [smoother_matrices(T)["smooth_1.0"] for j in range(S)]
    Q = np.kron(U, np.eye(T))
    D = scipy.linalg.block_diag(*Ls)
    A = Q @ D @ Q.T
    r = beta + rng.multivariate_normal(np.zeros(m), C)
    R = (Q.T @ r).reshape(S, T)
    V = Q.T @ C @ Q
    block = np.mean(
        [
            block_sure(R[j], V[j * T : (j + 1) * T, j * T : (j + 1) * T], Ls[j])[0]
            for j in range(S)
        ]
    )
    global_sure = np.mean((A @ r - r) ** 2) + (
        2 * np.trace(A @ C) - np.trace(C)
    ) / m
    z = rng.multivariate_normal(np.zeros(m), C, size=cfg["mc_reps"]) + beta
    risk = np.mean((z @ A.T - beta) ** 2, axis=1)
    sure = np.mean((z @ A.T - z) ** 2, axis=1) + (
        2 * np.trace(A @ C) - np.trace(C)
    ) / m
    diff = sure - risk
    se = diff.std(ddof=1) / np.sqrt(len(diff))

    d = generate_data(
        cfg["holdout_n"],
        cfg["holdout_S"],
        cfg["holdout_T"],
        "full_2d",
        "nonseparable",
        cfg["holdout_seed"],
    )
    rr, e, w = raw_slope_influence(d["Y"], d["x"], d["Z"])
    orth = float(np.max(np.abs(np.einsum("i,ist->st", w, e))))
    train = np.arange(cfg["holdout_n_train"])
    hold = np.arange(cfg["holdout_n_train"], cfg["holdout_n"])
    assert not set(train) & set(hold)

    def trained(Y):
        rt, et, wt = raw_slope_influence(Y[train], d["x"][train], d["Z"][train])
        Ut = structural_basis(et)[0]
        return fit_block_adaptive(rt, et, wt, Ut, method="stack")[0]

    before = trained(d["Y"])
    changed = d["Y"].copy()
    changed[hold] += 1e5
    isolation = float(np.max(abs(before - trained(changed))))
    ev = {
        k: [float(np.linalg.eigvalsh(v).min()), float(np.linalg.eigvalsh(v).max())]
        for k, v in smoother_matrices(48).items()
    }
    assert abs(block - global_sure) < 1e-10
    assert abs(diff.mean()) < 5 * se
    assert orth < 1e-10
    assert isolation == 0
    out = dict(
        global_block_error=float(abs(block - global_sure)),
        fixed_operator_mc_difference=float(diff.mean()),
        mcse=float(se),
        mc_reps=len(diff),
        full_residual_orthogonality=orth,
        holdout_perturbation_train_change=isolation,
        smoother_eigenvalue_ranges=ev,
    )
    if write:
        (root / "results").mkdir(parents=True, exist_ok=True)
        (root / "results" / "checks.json").write_text(json.dumps(out, indent=2))
    return out


def run_cao_study(root, reps: int | None = None, verbose: bool = True) -> pd.DataFrame:
    """Generate paired inputs and BASE fits for the GCV comparison.

    Writes one raw-slope CSV and one truth CSV per (truth, replicate) under
    ``results/cao/inputs`` and the manifest ``results/cao/cao_input_manifest.csv``.
    The R script ``R/run_cao_gcv.R`` consumes these files and writes
    ``results/cao/cao_paired_replicates.csv``.
    """
    root = Path(root)
    cfg = load_config(root)["simulations"]
    spec = cfg["cao"]
    reps = spec["replicates"] if reps is None else reps
    out = root / "results" / "cao" / "inputs"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, truth in enumerate(spec["truths"]):
        for rep in range(reps):
            seed = _cao_seed(spec, k, rep)
            d = generate_data(
                spec["n_total"], spec["S"], spec["T"], truth, spec["covariance"], seed
            )
            Y = d["Y"][: spec["n_train"]]
            x = d["x"][: spec["n_train"]]
            Z = d["Z"][: spec["n_train"]]
            r, e, w = raw_slope_influence(Y, x, Z)
            U = structural_basis(e)[0]
            start = time.perf_counter()
            b = fit_block_adaptive(r, e, w, U, method="stack")[0]
            elapsed = time.perf_counter() - start
            key = f"{truth}_{rep}"
            np.savetxt(out / (key + ".csv"), r, delimiter=",")
            np.savetxt(out / (key + "_truth.csv"), d["beta"], delimiter=",")
            if k == 0 and rep == 0:
                np.savetxt(out / "smoke_Y.csv", Y.reshape(800, 48), delimiter=",")
                np.savetxt(out / "smoke_x.csv", np.repeat(x, 10), delimiter=",")
            rows.append(
                dict(
                    key=key,
                    truth=truth,
                    rep=rep,
                    seed=seed,
                    base_ise=float(np.mean((b - d["beta"]) ** 2)),
                    base_seconds=elapsed,
                )
            )
        if verbose:
            print(f"{truth}: {reps} replicates prepared", flush=True)
    manifest = pd.DataFrame(rows)
    manifest.to_csv(root / "results" / "cao" / "cao_input_manifest.csv", index=False)
    return manifest


def summarize_ablation(df: pd.DataFrame) -> pd.DataFrame:
    """Paired summaries of BASE against Helmert and the global-weight control."""
    paired = []
    for scenario, g in df.groupby("scenario"):
        p = g.pivot(index="rep", columns="method", values="ise")
        for comp in ["Helmert", "BASE_global"]:
            delta = p.BASE - p[comp]
            paired.append(
                dict(
                    scenario=scenario,
                    comparator=comp,
                    n=len(p),
                    base_mean=p.BASE.mean(),
                    comparator_mean=p[comp].mean(),
                    paired_difference=delta.mean(),
                    mcse=delta.std(ddof=1) / np.sqrt(len(p)),
                    # Time-only truths give identical ISEs for BASE and the
                    # fixed-basis comparators up to floating-point noise; a
                    # difference within 1e-12 is a tie, not a win or a loss.
                    base_win_rate=np.mean(delta < -1e-12),
                )
            )
    return pd.DataFrame(paired)


def run_ablation_study(
    root,
    reps: int | None = None,
    scenarios: list[str] | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Run the basis-learning / block-adaptation ablation.

    With the default configuration this writes ``ablation_replicates.csv``,
    ``ablation_paired.csv`` and ``ablation_summary.csv`` under
    ``results/ablation``.  A subset of scenarios writes
    ``ablation_<tag>_replicates.csv`` and ``ablation_<tag>_paired.csv``.
    """
    root = Path(root)
    cfg = load_config(root)["simulations"]
    spec = cfg["ablation"]
    reps = spec["replicates"] if reps is None else reps
    out = root / "results" / "ablation"
    out.mkdir(parents=True, exist_ok=True)
    H = np.column_stack([np.ones(spec["S"]) / np.sqrt(spec["S"]), helmert(spec["S"]).T])
    all_scenarios = list(spec["scenarios"])
    selected = all_scenarios if scenarios is None else list(scenarios)
    rows = []
    for scenario in selected:
        k = all_scenarios.index(scenario)
        for rep in range(reps):
            seed = (
                spec["seed_base"]
                + spec["seed_truth_step"] * min(k, spec["seed_truth_cap"])
                + spec["seed_rep_step"] * rep
            )
            if scenario in TRUTHS:
                d = generate_data(
                    spec["n"], spec["S"], spec["T"], scenario, spec["covariance"], seed
                )
            else:
                d = generate_controlled_data(
                    spec["n"], spec["S"], spec["T"], scenario, seed
                )
            r, e, w = raw_slope_influence(d["Y"], d["x"], d["Z"])
            U = structural_basis(e)[0]
            for method, basis in [("BASE", U), ("Helmert", H), ("BASE_global", U)]:
                start = time.perf_counter()
                if method == "BASE_global":
                    fitted = fit_block_global(r, e, w, basis)[0]
                else:
                    fitted = fit_block_adaptive(r, e, w, basis, method="stack")[0]
                rows.append(
                    dict(
                        scenario=scenario,
                        rep=rep,
                        seed=seed,
                        method=method,
                        ise=float(np.mean((fitted - d["beta"]) ** 2)),
                        fixed_surface_seconds=time.perf_counter() - start,
                    )
                )
        if verbose:
            print(f"{scenario}: complete ({reps} replicates)", flush=True)
    df = pd.DataFrame(rows)
    if scenarios is None:
        df.to_csv(out / "ablation_replicates.csv", index=False)
        paired = summarize_ablation(df)
        paired.to_csv(out / "ablation_paired.csv", index=False)
        df.groupby(["scenario", "method"]).agg(
            ise=("ise", "mean"), seconds=("fixed_surface_seconds", "mean")
        ).to_csv(out / "ablation_summary.csv")
    else:
        tag = "_".join(selected)
        df.to_csv(out / f"ablation_{tag}_replicates.csv", index=False)
        summarize_ablation(df).to_csv(out / f"ablation_{tag}_paired.csv", index=False)
    return df


def run_shared_contrast_study(
    root, reps: int | None = None, verbose: bool = True
) -> pd.DataFrame:
    """Run the shared-contrast-weights control (one weight vector, all contrasts)."""
    root = Path(root)
    cfg = load_config(root)["simulations"]
    spec = cfg["shared_contrast"]
    reps = spec["replicates"] if reps is None else reps
    out = root / "results" / "ablation"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, truth in enumerate(spec["truths"]):
        for rep in range(reps):
            seed = (
                spec["seed_base"]
                + spec["seed_truth_step"] * k
                + spec["seed_rep_step"] * rep
            )
            d = generate_data(
                spec["n"], spec["S"], spec["T"], truth, spec["covariance"], seed
            )
            r, e, w = raw_slope_influence(d["Y"], d["x"], d["Z"])
            U = structural_basis(e)[0]
            f = fit_shared_contrast(r, e, w, U)
            rows.append(
                dict(
                    scenario=truth,
                    rep=rep,
                    seed=seed,
                    method="contrast_shared",
                    ise=float(np.mean((f - d["beta"]) ** 2)),
                )
            )
        if verbose:
            print(f"{truth}: complete ({reps} replicates)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "fair_global_replicates.csv", index=False)
    return df


def summarize_shared_contrast(root) -> pd.DataFrame:
    """Paired BASE-minus-shared-contrast summary written to CSV."""
    root = Path(root)
    out = root / "results" / "ablation"
    raw_f = pd.read_csv(out / "fair_global_replicates.csv")
    raw_a = pd.read_csv(out / "ablation_replicates.csv")
    merged = raw_a[raw_a.method == "BASE"].merge(
        raw_f, on=["scenario", "rep", "seed"], suffixes=("_base", "_shared")
    )
    frows = []
    for scenario, g in merged.groupby("scenario"):
        delta = g.ise_base - g.ise_shared
        frows.append(
            dict(
                scenario=scenario,
                n=len(g),
                base_mean=g.ise_base.mean(),
                shared_mean=g.ise_shared.mean(),
                difference=delta.mean(),
                mcse=delta.std(ddof=1) / np.sqrt(len(g)),
                # On time-only truths both estimators coincide up to solver
                # noise; |difference| <= 1e-12 is counted as a tie, not a win.
                win=np.mean(delta < -1e-12),
            )
        )
    f = pd.DataFrame(frows)
    f.to_csv(out / "fair_global_paired.csv", index=False)
    return f
