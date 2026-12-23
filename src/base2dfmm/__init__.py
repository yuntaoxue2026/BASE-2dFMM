"""BASE: block-wise adaptive smoothing in a structural eigenbasis.

Reference
---------
Yuntao Xue (2026). *Structure-Adaptive Smoothing in a Structural Eigenbasis
for Two-Dimensional Functional Mixed-Effects Models.*
https://doi.org/10.21203/rs.3.rs-12161663/v1
"""

from .base import (
    block_sure,
    fit_block_adaptive,
    fit_block_global,
    fit_shared_contrast,
    stack_block,
)
from .basis import structural_basis
from .config import load_config
from .dgp import (
    CONTROLLED_SCENARIOS,
    TRUTHS,
    generate_controlled_data,
    generate_data,
    grids,
    true_surface,
)
from .regression import raw_slope_influence, weighted_slope_influence
from .smoothers import SIGMA_T_GRID, smoother_matrices

__version__ = "1.0.0"

__all__ = [
    "CONTROLLED_SCENARIOS",
    "SIGMA_T_GRID",
    "TRUTHS",
    "__version__",
    "block_sure",
    "fit_block_adaptive",
    "fit_block_global",
    "fit_shared_contrast",
    "generate_controlled_data",
    "generate_data",
    "grids",
    "load_config",
    "raw_slope_influence",
    "smoother_matrices",
    "stack_block",
    "structural_basis",
    "true_surface",
    "weighted_slope_influence",
]
