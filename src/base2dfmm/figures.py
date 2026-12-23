"""Figures for the paired comparison and the fixed-replicate surface examples.

``prepare_surface_examples`` reconstructs replicate 0 of three preselected
truths (time-only, additive, localized full) with BASE and exports the raw
slope surfaces for the R GCV fit.  ``make_result_figures`` draws all figures
from archived inputs without re-running any experiment.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter

from .base import fit_block_adaptive
from .basis import structural_basis
from .config import load_config
from .dgp import generate_data
from .regression import raw_slope_influence

TRUTH_LABELS = ["Time only", "Day only", "Additive", "Low rank", "Localized full"]


def prepare_surface_examples(root) -> pd.DataFrame:
    """Reconstruct replicate 0 for the three fixed, preselected illustrations."""
    root = Path(root)
    cfg = load_config(root)
    spec = cfg["simulations"]["cao"]
    fig_cfg = cfg["figures"]
    truths = list(spec["truths"])
    rep = fig_cfg["surface_rep"]
    out = root / "results/surface_examples"
    out.mkdir(parents=True, exist_ok=True)
    stored = pd.read_csv(root / "results/cao/cao_paired_replicates.csv")
    rows = []
    for truth in fig_cfg["surface_truths"]:
        k = truths.index(truth)
        seed = (
            spec["seed_base"]
            + spec["seed_truth_step"] * k
            + spec["seed_rep_step"] * rep
        )
        d = generate_data(
            spec["n_total"], spec["S"], spec["T"], truth, spec["covariance"], seed
        )
        n_train = spec["n_train"]
        raw, e, w = raw_slope_influence(
            d["Y"][:n_train], d["x"][:n_train], d["Z"][:n_train]
        )
        U = structural_basis(e)[0]
        base = fit_block_adaptive(raw, e, w, U, method="stack")[0]
        ref = stored[(stored.truth == truth) & (stored.rep == rep)].iloc[0]
        ise = float(np.mean((base - d["beta"]) ** 2))
        assert abs(ise - ref.base_ise) < 1e-10
        np.savez_compressed(
            out / (truth + ".npz"),
            truth=d["beta"],
            BASE=base,
            raw=raw,
            s=d["s"],
            t=d["t"],
        )
        np.savetxt(out / (truth + "_raw.csv"), raw, delimiter=",")
        rows.append(
            dict(
                truth=truth,
                rep=rep,
                seed=seed,
                base_ise=ise,
                stored_base_ise=float(ref.base_ise),
                stored_cao_ise=float(ref.cao_ise),
            )
        )
    manifest = pd.DataFrame(rows)
    manifest.to_csv(out / "examples_manifest.csv", index=False)
    (out / "selection_rule.json").write_text(
        json.dumps(
            dict(
                selection=(
                    "replicate 0 for three preselected truth structures; "
                    "not selected by method performance"
                ),
                truths=fig_cfg["surface_truths"],
                n_total=spec["n_total"],
                n_train=spec["n_train"],
                S=spec["S"],
                T=spec["T"],
            ),
            indent=2,
        )
    )
    print("Prepared three fixed-replicate examples; BASE ISEs match archived paired results.")
    return manifest


def make_result_figures(root) -> None:
    """Draw the paired-ISE and surface-example figures from archived inputs."""
    root = Path(root)
    cfg = load_config(root)["figures"]
    out = root / "results/figures"
    out.mkdir(parents=True, exist_ok=True)
    examples = root / "results/surface_examples"
    reps = cfg["replicates_per_truth"]
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    truths = ["t_only", "s_only", "additive", "low_rank", "full_2d"]
    labels = TRUTH_LABELS
    d = pd.read_csv(root / "results/cao/cao_paired_replicates.csv")
    rng = np.random.default_rng(cfg["matplotlib_jitter_seed"])
    blue = "#21618c"
    orange = "#c66a20"
    summ = []
    fig, axs = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.85),
        gridspec_kw={"width_ratios": [1.2, 1]},
        layout="constrained",
        sharey=True,
    )
    for j, truth in enumerate(truths):
        g = d[d.truth == truth].sort_values("rep")
        assert len(g) == reps
        delta = g.base_ise.to_numpy() - g.cao_ise.to_numpy()
        mean = float(delta.mean())
        se = float(delta.std(ddof=1) / np.sqrt(len(delta)))
        win = float(np.mean(delta < 0))
        summ.append(
            dict(
                truth=truth,
                n=reps,
                base_mean=g.base_ise.mean(),
                cao_mean=g.cao_ise.mean(),
                difference=mean,
                mcse=se,
                win=win,
            )
        )
        for values, offset, color in [
            (g.base_ise, -0.16, blue),
            (g.cao_ise, 0.16, orange),
        ]:
            pos = j + offset
            axs[0].boxplot(
                [values],
                positions=[pos],
                orientation="horizontal",
                widths=0.23,
                showfliers=False,
                manage_ticks=False,
                patch_artist=True,
                boxprops={"facecolor": color, "alpha": 0.32, "edgecolor": color},
                medianprops={"color": color, "linewidth": 1.4},
                whiskerprops={"color": color},
                capprops={"color": color},
            )
            axs[0].scatter(
                values,
                pos + rng.uniform(-0.055, 0.055, len(values)),
                s=5,
                c=color,
                alpha=0.38,
                linewidths=0,
            )
        axs[1].errorbar(mean, j, xerr=1.96 * se, fmt="o", color=blue, capsize=3, markersize=5)
        axs[1].annotate(
            f"{win:.0%} paired wins",
            (mean, j),
            xytext=(0, -14),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            color="0.3",
        )
    axs[0].set_xscale("log")
    axs[0].set_yticks(range(5), labels)
    axs[0].set_ylim(4.55, -0.6)
    axs[0].set_xlabel("Integrated squared error (log scale)")
    axs[0].set_title("(a) Replicate ISE distributions", loc="left")
    axs[0].legend(
        handles=[
            Line2D([0], [0], color=blue, lw=3, label="BASE"),
            Line2D([0], [0], color=orange, lw=3, label="Cao GCV"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        ncol=2,
        frameon=False,
        fontsize=8,
    )
    axs[1].axvline(0, color="0.5", ls="--", lw=0.8)
    axs[1].set_xlim(-0.058, 0.003)
    axs[1].set_xlabel("Paired ISE difference (BASE minus GCV)")
    axs[1].set_title("(b) Paired mean differences", loc="left")
    axs[1].tick_params(axis="y", left=False)
    for ax in axs:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="0.9", lw=0.5)
        ax.set_axisbelow(True)
    fig.savefig(out / "paired_ise.pdf")
    fig.savefig(out / "paired_ise.png", dpi=cfg["png_dpi"])
    plt.close(fig)
    pd.DataFrame(summ).to_csv(root / "results/tables/paired_ise_plot_summary.csv", index=False)

    manifest = pd.read_csv(examples / "examples_manifest.csv")
    records = []
    fig = plt.figure(figsize=(7.4, 5.5))
    gs = fig.add_gridspec(
        3,
        8,
        width_ratios=[1, 1, 1, 0.055, 0.18, 1, 1, 0.055],
        left=0.085,
        right=0.935,
        bottom=0.09,
        top=0.92,
        hspace=0.32,
        wspace=0.13,
    )
    for row, truth in enumerate(["t_only", "additive", "full_2d"]):
        z = np.load(examples / (truth + ".npz"))
        beta = z["truth"]
        base = z["BASE"]
        cao = np.loadtxt(examples / (truth + "_cao.csv"), delimiter=",")
        ref = manifest[manifest.truth == truth].iloc[0]
        bi = float(np.mean((base - beta) ** 2))
        ci = float(np.mean((cao - beta) ** 2))
        assert abs(bi - ref.stored_base_ise) < 1e-10
        assert abs(ci - ref.stored_cao_ise) < 1e-8
        records.append(
            dict(
                truth=truth,
                rep=int(ref.rep),
                seed=int(ref.seed),
                base_ise=bi,
                cao_ise=ci,
                max_base_match_error=abs(bi - ref.stored_base_ise),
                max_cao_match_error=abs(ci - ref.stored_cao_ise),
            )
        )
        vmax = max(np.max(abs(x)) for x in [beta, base, cao])
        emax = max(np.max(abs(base - beta)), np.max(abs(cao - beta)))
        panels = [
            (0, beta, "Truth", vmax),
            (1, base, "BASE", vmax),
            (2, cao, "Cao GCV", vmax),
            (5, base - beta, "BASE error", emax),
            (6, cao - beta, "GCV error", emax),
        ]
        for col, surface, title, limit in panels:
            ax = fig.add_subplot(gs[row, col])
            im = ax.imshow(
                surface,
                origin="lower",
                aspect="auto",
                interpolation="nearest",
                extent=[0, 1, 0.5, 10.5],
                vmin=-limit,
                vmax=limit,
                cmap="RdBu_r",
            )
            ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
            ax.set_yticks([1, 5, 10])
            ax.tick_params(length=2, labelsize=9)
            if col == 0:
                ax.set_ylabel(
                    ["(a) Time only", "(b) Additive", "(c) Localized full"][row]
                    + "\nDay",
                    fontsize=10,
                )
            else:
                ax.tick_params(labelleft=False)
            if row == 0:
                ax.set_title(title, pad=8)
            if row == 2:
                ax.set_xlabel("Time", fontsize=10)
            else:
                ax.tick_params(labelbottom=False)
            if col in [1, 2]:
                ax.text(
                    0.04,
                    0.055,
                    f"ISE={bi if col == 1 else ci:.4f}",
                    transform=ax.transAxes,
                    fontsize=8.5,
                    bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=1.5),
                )
            if col == 2:
                cb = fig.colorbar(im, cax=fig.add_subplot(gs[row, 3]), ticks=[-limit, 0, limit])
                cb.ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
                cb.ax.tick_params(labelsize=8.5, length=2)
            if col == 6:
                cb = fig.colorbar(im, cax=fig.add_subplot(gs[row, 7]), ticks=[-limit, 0, limit])
                cb.ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
                cb.ax.tick_params(labelsize=8.5, length=2)
    fig.savefig(out / "surface_examples.pdf")
    fig.savefig(out / "surface_examples.png", dpi=cfg["png_dpi"])
    plt.close(fig)
    pd.DataFrame(records).to_csv(examples / "validated_metrics.csv", index=False)
    (root / "results/figure_validation.json").write_text(
        json.dumps(
            dict(
                paired_replicates=len(d),
                surface_selection="replicate 0, fixed before exporting surfaces",
                surface_examples=records,
                coefficient_colors="shared within each row across truth and both methods",
                signed_error_colors="shared within each row across both methods",
                all_matches_passed=True,
            ),
            indent=2,
        )
    )
    print("Both figures generated; all plotted example ISEs match the archived paired experiment.")


def export_figure_pngs(root, dpi: int | None = None) -> list[dict]:
    """Render the three figure PDFs at journal resolution (600 dpi)."""
    import pymupdf

    root = Path(root)
    cfg = load_config(root)["figures"]
    dpi = cfg["journal_png_dpi"] if dpi is None else dpi
    src = root / "results/figures"
    dst = src / "png600"
    dst.mkdir(parents=True, exist_ok=True)
    records = []
    for old, new in [
        ("paired_ise", "Figure_1_paired_ise"),
        ("surface_examples", "Figure_2_surface_examples"),
        ("ablation", "Figure_3_ablation"),
    ]:
        with pymupdf.open(src / (old + ".pdf")) as doc:
            assert len(doc) == 1
            pix = doc[0].get_pixmap(dpi=dpi, alpha=False)
            target = dst / (new + ".png")
            pix.save(target)
            records.append(
                dict(
                    file=target.name,
                    source=f"results/figures/{old}.pdf",
                    pixels=[pix.width, pix.height],
                    dpi=dpi,
                    bytes=target.stat().st_size,
                )
            )
    (dst / "conversion_manifest.json").write_text(json.dumps(records, indent=2))
    return records
