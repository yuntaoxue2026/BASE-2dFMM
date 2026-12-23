#!/usr/bin/env python3
"""Reconstruct replicate 0 of the three fixed surface illustrations."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from base2dfmm.figures import prepare_surface_examples  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()
    prepare_surface_examples(args.root)


if __name__ == "__main__":
    main()
