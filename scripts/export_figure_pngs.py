#!/usr/bin/env python3
"""Render the three figure PDFs as 600-dpi PNGs for journal submission."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from base2dfmm.figures import export_figure_pngs  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--dpi", type=int, default=None)
    args = p.parse_args()
    for record in export_figure_pngs(args.root, dpi=args.dpi):
        print(record)


if __name__ == "__main__":
    main()
