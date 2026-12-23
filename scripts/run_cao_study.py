#!/usr/bin/env python3
"""Prepare paired simulation inputs and BASE fits for the GCV comparison."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from base2dfmm.simulation import run_cao_study  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--reps", type=int, default=None)
    args = p.parse_args()
    run_cao_study(args.root, reps=args.reps)


if __name__ == "__main__":
    main()
