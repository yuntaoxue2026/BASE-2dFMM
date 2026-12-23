"""Structural eigenbasis of the day axis.

``U = [u_0, u_1, ..., u_{S-1}]`` keeps the day-average direction
``u_0 = 1 / sqrt(S)`` and rotates the orthogonal complement into the
eigenvectors of the zero-mean block of the residual marginal covariance.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import null_space


def structural_basis(
    R: np.ndarray, sigma2: float | None = None, fve: float = 0.99
) -> tuple[np.ndarray, float, np.ndarray]:
    """Orthonormal day basis with ``u_0 = 1 / sqrt(S)`` and contrast eigenvectors.

    Parameters
    ----------
    R : ndarray, shape (n, S, T)
        Residual surfaces; ``R[i]`` is the full-model fitted residual of
        subject ``i``.  In weighted fits the caller passes residuals scaled by
        ``sqrt(v_i / mean(v))`` so that ``C`` is the weighted marginal
        covariance.
    sigma2 : float, optional
        Scalar white-noise variance subtracted before diagonalization.  By
        default it is estimated from fourth differences along time.
    fve : float
        Kept for API compatibility; all ``S - 1`` contrast directions are
        retained.

    Returns
    -------
    U : ndarray, shape (S, S)
        Orthogonal matrix whose columns are the structural directions.
    sigma2 : float
        White-noise estimate used in the correction.
    evals : ndarray, shape (S - 1,)
        Ordered eigenvalues of the cleaned zero-mean covariance block.
    """
    R = np.asarray(R, dtype=float)
    n, S, T = R.shape
    C_W = np.einsum("nst,nut->su", R, R) / (n * T)
    if sigma2 is None:
        if T >= 5:
            d4 = (
                R[:, :, 4:]
                - 4.0 * R[:, :, 3:-1]
                + 6.0 * R[:, :, 2:-2]
                - 4.0 * R[:, :, 1:-3]
                + R[:, :, :-4]
            )
            sigma2 = float(np.mean(d4**2) / 70.0)
        else:
            sigma2 = float(np.var(R) * 0.1)
    sigma2 = max(sigma2, 1e-8)
    C_clean = C_W - sigma2 * np.eye(S)
    u0 = np.ones(S) / np.sqrt(S)
    Z = null_space(u0[None, :])  # (S, S-1) orthonormal zero-mean basis
    C_perp = Z.T @ C_clean @ Z
    C_perp = 0.5 * (C_perp + C_perp.T)
    evals, evecs = np.linalg.eigh(C_perp)
    order = np.argsort(evals)[::-1]
    evals = np.clip(evals[order], 0.0, None)
    evecs = evecs[:, order]
    U = np.column_stack([u0, Z @ evecs])
    return U, sigma2, evals
