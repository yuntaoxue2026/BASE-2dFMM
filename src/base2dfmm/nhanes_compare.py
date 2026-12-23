"""Matched NHANES comparison: PSU folds, BASE fits and paired summaries.

The primary score compares the training final surface with the same raw
holdout slope.  R (``R/run_nhanes_gcv.R``) never inspects holdout data while
tuning.  Survey-weighted GCV is an explicit extension of the author-code
fixed-effect step.  IID HC0-subtracted scores are retained as diagnostics only.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from .base import fit_block_adaptive
from .basis import structural_basis
from .config import load_config
from .regression import weighted_slope_influence


def assign_psu_folds(strata, psu, seed: int, n_folds: int = 2) -> np.ndarray:
    """Assign whole PSUs to folds, balancing PSU counts within each stratum.

    Parameters
    ----------
    strata, psu : array-like
        Survey stratum and primary sampling unit codes per subject.
    seed : int
        Seed for ``numpy.random.default_rng``.
    n_folds : int
        Number of folds (the paper uses two).
    """
    strata = np.asarray(strata)
    psu = np.asarray(psu)
    rng = np.random.default_rng(seed)
    fold = np.full(len(strata), -1)
    for stratum in np.unique(strata):
        psus = np.unique(psu[strata == stratum])
        rng.shuffle(psus)
        for j, unit in enumerate(psus):
            fold[(strata == stratum) & (psu == unit)] = j % n_folds
    return fold


def prepare_comparison(root, smoke: bool = False) -> pd.DataFrame:
    """Write fold assignments, BASE fits and R inputs for the matched comparison."""
    root = Path(root)
    cfg = load_config(root)["nhanes"]
    out = root / "results" / "nhanes" / "folds"
    out.mkdir(parents=True, exist_ok=True)
    repeats = 1 if smoke else cfg["repeats"]
    n_targets = 1 if smoke else len(cfg["targets"])
    rows = []
    foldrows = []
    for tag in ["", "_sens"]:
        d = np.load(root / f"data/derived/nhanes_rmfd{tag}.npz")
        Y = d["Y"].astype(float)
        n = len(Y)
        values = [np.asarray(d[k], float) for k in cfg["target_columns"]]
        for rep in range(repeats):
            fold = assign_psu_folds(d["strata"], d["psu"], cfg["seed_base"] + rep, cfg["folds"])
            for i in range(n):
                foldrows.append(
                    dict(
                        dataset=tag or "main",
                        rep=rep,
                        seqn=int(d["seqn"][i]),
                        strata=int(d["strata"][i]),
                        psu=int(d["psu"][i]),
                        fold=int(fold[i]),
                    )
                )
            for weighted in [False, True]:
                v = d["wt_mec_4yr"] if weighted else np.ones(n)
                for target in range(n_targets):
                    for f in [0, 1]:
                        tr = fold != f
                        ho = ~tr
                        assert not set(zip(d["strata"][tr], d["psu"][tr])) & set(
                            zip(d["strata"][ho], d["psu"][ho])
                        )
                        vs = [(a - a[tr].mean()) / a[tr].std() for a in values]
                        x = vs[target]
                        Z = np.column_stack(
                            [np.ones(n)]
                            + [vs[j] for j in range(len(values)) if j != target]
                        )
                        start = time.perf_counter()
                        r, e, w = weighted_slope_influence(
                            Y[tr], x[tr], Z[tr], v[tr]
                        )
                        shared = time.perf_counter() - start
                        start = time.perf_counter()
                        U = structural_basis(
                            e * np.sqrt(v[tr] / v[tr].mean())[:, None, None]
                        )[0]
                        fit, info = fit_block_adaptive(r, e, w, U, method="stack")
                        base_sec = time.perf_counter() - start
                        rh, eh, wh = weighted_slope_influence(
                            Y[ho], x[ho], Z[ho], v[ho]
                        )
                        noise_trace = np.sum(wh**2 * np.mean(eh**2, axis=(1, 2)))
                        key = f"{tag or 'main'}_{rep}_{int(weighted)}_{target}_{f}"
                        np.savetxt(out / (key + "_train.csv"), r, delimiter=",")
                        np.savez_compressed(
                            out / (key + ".npz"),
                            base=fit,
                            hold=rh,
                            seqn_train=d["seqn"][tr],
                            seqn_hold=d["seqn"][ho],
                        )
                        rows.append(
                            dict(
                                key=key,
                                dataset=tag or "main",
                                rep=rep,
                                weighted=weighted,
                                target=cfg["targets"][target],
                                fold=f,
                                n_train=int(tr.sum()),
                                n_hold=int(ho.sum()),
                                base_discrepancy=float(np.mean((fit - rh) ** 2)),
                                hold_iid_hc0_trace=float(noise_trace),
                                regression_seconds=shared,
                                base_fixed_stage_seconds=base_sec,
                                seed=cfg["seed_base"] + rep,
                            )
                        )
            print(tag or "main", rep, "prepared", flush=True)
    manifest = pd.DataFrame(rows)
    manifest.to_csv(root / "results/nhanes/nhanes_compare_manifest.csv", index=False)
    pd.DataFrame(foldrows).to_csv(root / "results/nhanes/nhanes_folds.csv", index=False)
    return manifest


def summarize_comparison(root) -> pd.DataFrame:
    """Combine BASE and GCV fold results into paired and summary tables."""
    root = Path(root)
    m = pd.read_csv(root / "results/nhanes/nhanes_compare_timed.csv")
    out = root / "results/nhanes/folds"
    for i, r in m.iterrows():
        cao = np.loadtxt(out / (r.key + "_cao.csv"), delimiter=",")
        z = np.load(out / (r.key + ".npz"))
        m.loc[i, "cao_discrepancy"] = np.mean((cao - z["hold"]) ** 2)
        m.loc[i, "base_corrected_validation"] = (
            r.base_discrepancy - r.hold_iid_hc0_trace
        )
        m.loc[i, "cao_corrected_validation"] = (
            m.loc[i, "cao_discrepancy"] - r.hold_iid_hc0_trace
        )
    m["paired_difference"] = m.base_discrepancy - m.cao_discrepancy
    m.to_csv(root / "results/nhanes/nhanes_paired.csv", index=False)
    s = []
    for (dataset, weighted, target), g in m.groupby(["dataset", "weighted", "target"]):
        s.append(
            dict(
                dataset=dataset,
                weighted=weighted,
                target=target,
                fold_evaluations=len(g),
                base_discrepancy=g.base_discrepancy.mean(),
                cao_discrepancy=g.cao_discrepancy.mean(),
                paired_difference=g.paired_difference.mean(),
                base_lower_folds=int((g.paired_difference < 0).sum()),
                base_fixed_stage_seconds=g.base_fixed_stage_seconds.mean(),
                cao_fixed_stage_seconds=g.cao_fixed_stage_seconds.mean(),
                common_regression_seconds=g.regression_seconds.mean(),
            )
        )
    summary = pd.DataFrame(s)
    summary.to_csv(root / "results/nhanes/nhanes_summary.csv", index=False)
    return summary


def export_equivalence_inputs(root) -> None:
    """Export one NHANES training fold for the official-pipeline equivalence check."""
    root = Path(root)
    d = np.load(root / "data/derived/nhanes_rmfd.npz")
    fold = pd.read_csv(root / "results/nhanes/nhanes_folds.csv")
    fold = fold[(fold.dataset == "main") & (fold.rep == 0)]
    tr = ~np.isin(d["seqn"], fold.loc[fold.fold == 0, "seqn"])
    vs = [np.asarray(d[k], float) for k in ["phq9", "age", "bmi", "sex"]]
    vs = [(a - a[tr].mean()) / a[tr].std() for a in vs]
    out = root / "results/nhanes/folds"
    out.mkdir(parents=True, exist_ok=True)
    np.savetxt(out / "equivalence_Y.csv", d["Y"][tr].reshape(-1, 48), delimiter=",")
    np.savetxt(
        out / "equivalence_X.csv",
        np.repeat(np.column_stack(vs)[tr], 7, axis=0),
        delimiter=",",
    )
