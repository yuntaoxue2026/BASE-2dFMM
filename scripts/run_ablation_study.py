#!/usr/bin/env python3
"""Run the basis-learning and block-adaptation ablation."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from base2dfmm.simulation import run_ablation_study  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--reps", type=int, default=None)
    p.add_argument(
        "--scenarios",
        type=str,
        default=None,
        help="Comma-separated subset, e.g. weak_gap. Default: all eight scenarios.",
    )
    args = p.parse_args()
    scenarios = args.scenarios.split(",") if args.scenarios else None
    run_ablation_study(args.root, reps=args.reps, scenarios=scenarios)


if __name__ == "__main__":
    main()
