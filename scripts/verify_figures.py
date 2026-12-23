#!/usr/bin/env python3
"""Verify figure summaries and example arrays against archived paired results."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from base2dfmm.verification import verify_figures  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()
    print(verify_figures(args.root))


if __name__ == "__main__":
    main()
