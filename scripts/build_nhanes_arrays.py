#!/usr/bin/env python3
"""Build the analysis-ready NHANES array from processed upstream tables."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from base2dfmm.nhanes_build import build_nhanes_arrays  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--states", type=str, default="1,2")
    p.add_argument("--min-valid-minutes", type=int, default=20)
    p.add_argument("--tag", type=str, default="")
    args = p.parse_args()
    states = tuple(int(x) for x in args.states.split(","))
    manifest = build_nhanes_arrays(
        args.root,
        states=states,
        min_valid_minutes=args.min_valid_minutes,
        tag=args.tag,
    )
    print(manifest, flush=True)


if __name__ == "__main__":
    main()
