#!/usr/bin/env python3
"""Prepare PSU folds, BASE fits and R inputs for the matched NHANES comparison."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from base2dfmm.nhanes_compare import prepare_comparison  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    prepare_comparison(args.root, smoke=args.smoke)


if __name__ == "__main__":
    main()
