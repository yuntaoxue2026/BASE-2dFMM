#!/usr/bin/env python3
"""Check archived results: counts, pairings, folds, provenance, equivalence."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from base2dfmm.verification import verify_saved_results  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()
    print(json.dumps(verify_saved_results(args.root), indent=2))


if __name__ == "__main__":
    main()
