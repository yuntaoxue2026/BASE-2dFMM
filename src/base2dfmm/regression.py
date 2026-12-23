"""Pointwise partial regression of repeated functional data on a scalar covariate.

Both functions return the raw slope surface ``r(s, t)``, the full-model
residual surfaces ``e_i(s, t)`` and the regression weights ``a_i`` used by the
sandwich covariance and by the SURE criterion.
"""

from __future__ import annotations

import numpy as np


def raw_slope_influence(
    Y: np.ndarray, x: np.ndarray, Z: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ordinary (unweighted) pointwise partial-OLS slope and influence pieces.

    Parameters
    ----------
    Y : ndarray, shape (n, S, T)
        Repeated functional responses.
    x : ndarray, shape (n,)
        Target scalar covariate.
    Z : ndarray, shape (n, p)
        Nuisance design (normally an intercept column, optionally covariates).

    Returns
    -------
    r : ndarray, shape (S, T)
        Raw partial-OLS slope surface.
    e : ndarray, shape (n, S, T)
        Full-model fitted residuals, ``Y_i - Z_i' gamma_hat - x_i r``.
    w : ndarray, shape (n,)
        Weights ``a_i = x_res_i / sum_j x_res_j^2`` such that
        ``sum_i w_i e_i = 0`` and the exact error is
        ``r - beta = sum_i w_i * (true subject error_i)``.
    """
    Y = np.asarray(Y, dtype=float)
    x = np.asarray(x, dtype=float)
    Z = np.asarray(Z, dtype=float)
    n = len(Y)
    ztz_inv = np.linalg.pinv(Z.T @ Z)
    x_res = x - Z @ (ztz_inv @ (Z.T @ x))
    Y_coef = ztz_inv @ Z.T @ Y.reshape(n, -1)
    Y_res = Y - (Z @ Y_coef).reshape(Y.shape)
    denom = float(x_res @ x_res)
    if denom <= np.finfo(float).eps:
        raise ValueError("Target covariate is collinear with nuisance design.")
    r = np.einsum("i,ist->st", x_res, Y_res) / denom
    nuisance_fit = (Z @ Y_coef).reshape(Y.shape)
    e = Y - nuisance_fit - x_res[:, None, None] * r[None, :, :]
    w = x_res / denom
    return r, e, w


def weighted_slope_influence(
    Y: np.ndarray, x: np.ndarray, Z: np.ndarray, v: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weighted pointwise partial regression used in the NHANES illustration.

    With ``v_i = 1`` this equals :func:`raw_slope_influence`.  The survey
    weights enter as regression weights only; they are not a design-based
    variance estimator.
    """
    Y = np.asarray(Y, dtype=float)
    x = np.asarray(x, dtype=float)
    Z = np.asarray(Z, dtype=float)
    v = np.asarray(v, dtype=float)
    G = np.linalg.pinv(Z.T @ (v[:, None] * Z))
    xr = x - Z @ G @ (Z.T @ (v * x))
    w = v * xr / np.sum(v * xr * xr)
    r = np.einsum("i,ist->st", w, Y)
    adj = Y - x[:, None, None] * r
    gamma = G @ Z.T @ (v[:, None] * adj.reshape(len(Y), -1))
    e = adj - (Z @ gamma).reshape(Y.shape)
    assert np.max(abs(np.einsum("i,ist->st", w, e))) < 1e-9
    return r, e, w
