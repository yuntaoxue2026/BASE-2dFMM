#!/usr/bin/env python3
"""Fetch the pinned Cao comparator source after verifying its SHA-256 checksum."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "63e8f38a2c04e2231765c60a5078ddab62f3c822"
URL = f"https://raw.githubusercontent.com/Cheng-0621/2dFMM/{COMMIT}/2DFMM.R"
SHA256 = "8fd04ac0089699155e1a45ecc18303464cd429d708d82fac0bf2295a5596e4f2"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--source", type=Path, help="Use a local copy of the pinned source.")
    args = parser.parse_args()
    root = args.root.resolve()
    destination = root / "vendor" / "2DFMM.R"

    if args.source:
        data = args.source.read_bytes()
    else:
        with urlopen(URL, timeout=30) as response:
            data = response.read()

    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"Cao source checksum mismatch: {digest}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)
    print(f"Verified Cao comparator: {destination.relative_to(root)}")


if __name__ == "__main__":
    main()
