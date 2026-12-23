#!/usr/bin/env python3
"""Regenerate a deterministic subset of results and check them against the archive."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from base2dfmm.verification import validate_regeneration  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument(
        "--no-write",
        action="store_true",
        help="Do not overwrite results/checks.json and results/retained_checks.json.",
    )
    args = p.parse_args()
    report = validate_regeneration(args.root, write_report=not args.no_write)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
