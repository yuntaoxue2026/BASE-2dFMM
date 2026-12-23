"""Configuration loading.

All experiment settings (seeds, grids, replicate counts, dictionary scales)
live in the JSON files under ``config/`` at the repository root.
"""

from __future__ import annotations

import json
from pathlib import Path

CONFIG_FILES = ("simulations", "nhanes", "figures")


def load_config(root) -> dict:
    """Return ``{"simulations": ..., "nhanes": ..., "figures": ...}``."""
    root = Path(root)
    out = {}
    for name in CONFIG_FILES:
        path = root / "config" / f"{name}.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing configuration file: {path}")
        out[name] = json.loads(path.read_text(encoding="utf-8"))
    return out
