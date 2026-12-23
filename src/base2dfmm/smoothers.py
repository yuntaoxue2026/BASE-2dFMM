"""Temporal smoother dictionary used by BASE.

The dictionary contains the constant projection ``1 1' / T`` and Gaussian
filters at grid-unit scales ``SIGMA_T_GRID``.  Each Gaussian smoother is
applied to the identity matrix with SciPy's ``gaussian_filter1d`` (reflect
boundaries, truncated kernel) and symmetrized.  These matrices are not
generally positive contractions; no result requires their spectrum to lie in
[0, 1].
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

SIGMA_T_GRID = (0.5, 0.8, 1.0, 1.3, 1.8, 2.5)


def smoother_matrices(
    T: int, sigma_grid=SIGMA_T_GRID
) -> dict[str, np.ndarray]:
    """Return ``name -> (T, T) linear smoother`` for the candidate dictionary."""
    mats: dict[str, np.ndarray] = {}
    I = np.eye(T)
    mats["const"] = np.ones((T, T)) / T
    for sig in sigma_grid:
        G = gaussian_filter1d(I, sig, axis=0, mode="reflect")
        # Symmetrize tiny numerical asymmetry.
        G = 0.5 * (G + G.T)
        mats[f"smooth_{sig}"] = G
    return mats
