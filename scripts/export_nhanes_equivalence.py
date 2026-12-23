#!/usr/bin/env python3
"""Export one NHANES training fold for the official-pipeline equivalence check."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from base2dfmm.nhanes_compare import export_equivalence_inputs  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()
    export_equivalence_inputs(args.root)


if __name__ == "__main__":
    main()
