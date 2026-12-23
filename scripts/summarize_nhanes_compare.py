#!/usr/bin/env python3
"""Summarize matched NHANES comparison after the R GCV runs."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from base2dfmm.nhanes_compare import summarize_comparison  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()
    print(summarize_comparison(args.root).to_string(index=False))


if __name__ == "__main__":
    main()
