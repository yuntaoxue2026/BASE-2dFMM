"""Regenerate summary CSVs, LaTeX tables and the ablation figure from results."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .simulation import summarize_shared_contrast


def _esc(x) -> str:
    return str(x).replace("_", r"\_")


def _write_table(directory: Path, name: str, headers, rows) -> None:
    s = (
        "\\begin{tabular}{"
        + ("l" * len(headers))
        + "}\\toprule\n"
        + " & ".join(headers)
        + r"\\\midrule"
        + "\n"
    )
    for row in rows:
        s += " & ".join(map(str, row)) + r"\\" + "\n"
    s += r"\bottomrule\end{tabular}" + "\n"
    (directory / (name + ".tex")).write_text(s)


def build_tables(root) -> None:
    """Write ``results/tables/*.tex`` and summary CSVs from archived results."""
    root = Path(root)
    R = root / "results"
    T = R / "tables"
    T.mkdir(parents=True, exist_ok=True)
    (R / "figures").mkdir(parents=True, exist_ok=True)

    c = pd.read_csv(R / "cao/cao_paired_replicates.csv")
    rows = []
    summary = []
    for truth, g in c.groupby("truth"):
        d = g.base_ise - g.cao_ise
        q = dict(
            truth=truth,
            n=len(g),
            base=g.base_ise.mean(),
            cao=g.cao_ise.mean(),
            difference=d.mean(),
            mcse=d.std(ddof=1) / len(g) ** 0.5,
            win=(d < 0).mean(),
            reduction=1 - g.base_ise.mean() / g.cao_ise.mean(),
        )
        summary.append(q)
        rows.append(
            [
                _esc(truth),
                f'{q["base"]:.5f}',
                f'{q["cao"]:.5f}',
                f'{q["difference"]:.5f}',
                f'{q["mcse"]:.5f}',
                f'{q["win"]:.2f}',
            ]
        )
    pd.DataFrame(summary).to_csv(R / "cao/cao_summary.csv", index=False)
    _write_table(
        T, "cao", ["Truth", "BASE", "GCV", "Difference", "MCSE", "Win"], rows
    )

    a = pd.read_csv(R / "ablation/ablation_paired.csv")
    a = a[a.comparator == "Helmert"]
    _write_table(
        T,
        "basis",
        ["Scenario", "BASE", "Helmert", "Difference", "MCSE", "Win"],
        [
            [
                _esc(q.scenario),
                f"{q.base_mean:.5f}",
                f"{q.comparator_mean:.5f}",
                f"{q.paired_difference:.5f}",
                f"{q.mcse:.5f}",
                f"{q.base_win_rate:.3f}",
            ]
            for _, q in a.iterrows()
        ],
    )

    f = summarize_shared_contrast(root)
    _write_table(
        T,
        "shared",
        ["Truth", "BASE", "Shared contrasts", "Difference", "MCSE", "Win"],
        [
            [
                _esc(q.scenario),
                f"{q.base_mean:.5f}",
                f"{q.shared_mean:.5f}",
                f"{q.difference:.5f}",
                f"{q.mcse:.5f}",
                f"{q.win:.3f}",
            ]
            for _, q in f.iterrows()
        ],
    )

    n = pd.read_csv(R / "nhanes/nhanes_summary.csv")
    _write_table(
        T,
        "nhanes",
        ["Cohort", "Weighted", "Target", "BASE", "GCV", "Difference", "Lower folds"],
        [
            [
                _esc(q.dataset).replace(r"\_sens", "sens"),
                str(q.weighted),
                q.target,
                f"{q.base_discrepancy * 1e4:.2f}",
                f"{q.cao_discrepancy * 1e4:.2f}",
                f"{q.paired_difference * 1e4:.2f}",
                f"{q.base_lower_folds}/6",
            ]
            for _, q in n.iterrows()
        ],
    )
    timing = n.groupby("dataset")[
        ["base_fixed_stage_seconds", "cao_fixed_stage_seconds", "common_regression_seconds"]
    ].agg(["min", "max"])
    timing.to_csv(R / "nhanes/matched_timing.csv")
    _write_table(
        T,
        "timing",
        ["Cohort", "Common regression", "BASE stage", "GCV stage"],
        [
            [_esc(index).replace(r"\_sens", "sens")]
            + [
                f'{row[(key, "min")] * 1000:.1f}--{row[(key, "max")] * 1000:.1f}'
                for key in [
                    "common_regression_seconds",
                    "base_fixed_stage_seconds",
                    "cao_fixed_stage_seconds",
                ]
            ]
            for index, row in timing.iterrows()
        ],
    )

    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10})
    labels = {
        "t_only": "Time only",
        "s_only": "Day only",
        "additive": "Additive",
        "low_rank": "Low rank",
        "full_2d": "Full 2D",
        "aligned": "Aligned",
        "misaligned": "Mixed directions",
        "weak_gap": "Weak gaps",
    }
    truth_order = list(labels)[:5]
    basis = a.set_index("scenario").loc[list(labels)].reset_index()
    shared = f.set_index("scenario").loc[truth_order].reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for ax, data, mean, title in [
        (axes[0], basis, "paired_difference", "BASE vs fixed Helmert basis"),
        (axes[1], shared, "difference", "BASE vs shared contrast weights"),
    ]:
        ax.errorbar(
            data[mean],
            range(len(data)),
            xerr=1.96 * data.mcse,
            fmt="o",
            color="#205479",
            capsize=2,
            markersize=4,
        )
        ax.set_yticks(range(len(data)), [labels[name] for name in data.scenario])
        ax.invert_yaxis()
        ax.set_title(title)
        ax.axvline(0, color="0.45", linewidth=1)
        ax.set_xlabel("Paired ISE difference (BASE minus comparator)")
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(R / "figures/ablation.pdf")
    fig.savefig(R / "figures/ablation.png", dpi=160)
    plt.close(fig)
    print("tables and ablation figure generated")
