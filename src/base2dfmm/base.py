"""BASE: block-wise adaptive smoothing in the structural eigenbasis.

In the structural basis ``R = U' r`` the squared error splits exactly over the
``S`` blocks.  For each block ``j`` BASE minimizes the block SURE

    R_j(L) = ||(L - I) R_j||^2 / T + (2 tr(L Omega_j) - tr(Omega_j)) / T

over the simplex of the temporal smoother dictionary, using the sandwich
covariance ``Omega_j = sum_i a_i^2 (U_j' e_i)(U_j' e_i)'``.  Contrast blocks
(``j >= 1``) additionally allow the zero operator.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg
from scipy.optimize import minimize

from .smoothers import SIGMA_T_GRID, smoother_matrices


def block_sure(
    R_j: np.ndarray, Omega_j: np.ndarray, L: np.ndarray
) -> tuple[float, float, float, float]:
    """Block SURE for one linear smoother matrix ``L`` of shape (T, T)."""
    T = len(R_j)
    fit = float(np.mean((L @ R_j - R_j) ** 2))
    tr_lomega = float(np.sum(L * Omega_j) / T)
    tr_omega = float(np.trace(Omega_j) / T)
    return fit + 2.0 * tr_lomega - tr_omega, fit, tr_lomega, tr_omega


def _simplex_weights(H: np.ndarray, b: np.ndarray, maxiter: int = 100) -> np.ndarray:
    """Minimize ``w' H w - 2 b' w`` over the probability simplex (SLSQP)."""
    K = len(b)

    def obj(w):
        return float(w @ H @ w - 2.0 * b @ w)

    def grad(w):
        return 2.0 * (H @ w - b)

    res = minimize(
        obj,
        np.full(K, 1.0 / K),
        jac=grad,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * K,
        constraints={
            "type": "eq",
            "fun": lambda w: w.sum() - 1.0,
            "jac": lambda w: np.ones(K),
        },
        options={"maxiter": maxiter, "ftol": 1e-12},
    )
    if res.success and np.isfinite(res.x).all():
        w = np.clip(res.x, 0.0, 1.0)
        return w / w.sum()
    return None


def stack_block(
    R_j: np.ndarray,
    Omega_j: np.ndarray,
    candidates: list[tuple[str, np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, list[str], float]:
    """SURE-optimal convex combination of candidates for one block.

    Parameters
    ----------
    R_j : ndarray, shape (T,)
        Block of the raw slope surface.
    Omega_j : ndarray, shape (T, T)
        Sandwich covariance of the block.
    candidates : list of (name, L, L @ R_j)
        Candidate smoother matrices and their fits.

    Returns
    -------
    fitted : ndarray, shape (T,)
        Stacked block fit.
    w : ndarray, shape (K,)
        Convex weights.
    names : list of str
        Candidate names in weight order.
    sure : float
        Value of the block SURE at ``w``.
    """
    T = len(R_j)
    names = [c[0] for c in candidates]
    A = np.column_stack([c[2] for c in candidates])  # (T, K)
    tr = np.array([float(np.sum(c[1] * Omega_j) / T) for c in candidates])
    tr_omega = float(np.trace(Omega_j) / T)
    H = (A.T @ A) / T
    b = (A.T @ R_j) / T - tr
    K = len(candidates)
    w = _simplex_weights(H, b)
    if w is None:
        # Transparent fallback: the dictionary candidate with the smallest score.
        scores = np.array([block_sure(R_j, Omega_j, c[1])[0] for c in candidates])
        w = np.zeros(K)
        w[int(np.argmin(scores))] = 1.0
    fitted = A @ w
    sure = float(w @ H @ w - 2.0 * b @ w + np.mean(R_j**2) - tr_omega)
    return fitted, w, names, sure


def fit_block_adaptive(
    r: np.ndarray,
    e: np.ndarray,
    w: np.ndarray,
    U: np.ndarray,
    sigma_grid=SIGMA_T_GRID,
    method: str = "stack",
) -> tuple[np.ndarray, list[dict]]:
    """Block-wise adaptive smoothing (BASE) in the day basis ``U``.

    Parameters
    ----------
    r : ndarray, shape (S, T)
        Raw partial-OLS slope surface.
    e : ndarray, shape (n, S, T)
        Full-model residual surfaces.
    w : ndarray, shape (n,)
        Regression weights from the pointwise fit.
    U : ndarray, shape (S, S)
        Orthogonal day basis, e.g. from :func:`base2dfmm.basis.structural_basis`.
    sigma_grid : sequence of float
        Gaussian bandwidths in the dictionary.
    method : {"stack", "select"}
        ``stack`` uses convex SURE weights per block; ``select`` keeps the
        single minimum-SURE candidate per block.

    Returns
    -------
    surface : ndarray, shape (S, T)
        Fitted coefficient surface ``U @ B``.
    info : list of dict
        Per-block tuning information (weights or choice and SURE value).
    """
    r = np.asarray(r, dtype=float)
    S, T = r.shape
    w2 = w**2
    R = U.T @ r  # (S, T)
    E = np.einsum("nst,sj->njt", e, U)  # (n, S, T)
    mats = smoother_matrices(T, sigma_grid)
    zero = np.zeros((T, T))
    B = np.empty((S, T))
    info: list[dict] = []
    for j in range(S):
        R_j = R[j]
        E_j = E[:, j, :]
        Omega_j = (E_j * w2[:, None]).T @ E_j
        Omega_j = 0.5 * (Omega_j + Omega_j.T)
        cand_names: list[str] = []
        cand_L: list[np.ndarray] = []
        if j >= 1:
            cand_names.append("zero")
            cand_L.append(zero)
        cand_names.append("const")
        cand_L.append(mats["const"])
        for sig in sigma_grid:
            cand_names.append(f"smooth_{sig}")
            cand_L.append(mats[f"smooth_{sig}"])
        if method == "select":
            best = None
            for name, L in zip(cand_names, cand_L):
                sure, fit, tr_l, tr_o = block_sure(R_j, Omega_j, L)
                if best is None or sure < best[0]:
                    best = (sure, name, L @ R_j, fit)
            B[j] = best[2]
            info.append({"block": j, "choice": best[1], "sure": best[0]})
        elif method == "stack":
            cands = [(name, L, L @ R_j) for name, L in zip(cand_names, cand_L)]
            fitted, weights, names, sure = stack_block(R_j, Omega_j, cands)
            B[j] = fitted
            info.append(
                {
                    "block": j,
                    "weights": dict(zip(names, weights.tolist())),
                    "sure": sure,
                }
            )
        else:
            raise ValueError(method)
    surface = U @ B
    return surface, info


def fit_block_global(
    r: np.ndarray,
    e: np.ndarray,
    w: np.ndarray,
    U: np.ndarray,
    sigma_grid=SIGMA_T_GRID,
) -> tuple[np.ndarray, dict]:
    """Ablation: structural basis with ONE global operator shared by all blocks.

    Keeps the learned basis ``U`` and the BASE dictionary, but forces a single
    weight vector across the ``S`` blocks, chosen by the total block SURE.
    """
    r = np.asarray(r, dtype=float)
    S, T = r.shape
    w2 = w**2
    R = U.T @ r
    E = np.einsum("nst,sj->njt", e, U)
    mats = smoother_matrices(T, sigma_grid)
    names = ["zero", "const"] + [f"smooth_{s}" for s in sigma_grid]
    Ls = [np.zeros((T, T)), mats["const"]] + [mats[f"smooth_{s}"] for s in sigma_grid]
    K = len(names)
    H = np.zeros((K, K))
    b = np.zeros(K)
    const = 0.0
    for j in range(S):
        R_j = R[j]
        E_j = E[:, j, :]
        Omega_j = (E_j * w2[:, None]).T @ E_j
        Omega_j = 0.5 * (Omega_j + Omega_j.T)
        A = np.column_stack([L @ R_j for L in Ls])
        tr = np.array([float(np.sum(L * Omega_j) / T) for L in Ls])
        H += (A.T @ A) / T
        b += (A.T @ R_j) / T - tr
        const += float(np.mean(R_j**2)) - float(np.trace(Omega_j) / T)

    wv = _simplex_weights(H, b, maxiter=200)
    if wv is None:
        vals = np.array([float(H[k, k] - 2.0 * b[k]) for k in range(K)])
        wv = np.zeros(K)
        wv[int(np.argmin(vals))] = 1.0
    B = np.empty((S, T))
    for j in range(S):
        B[j] = sum(wk * (L @ R[j]) for wk, L in zip(wv, Ls))
    surface = U @ B
    return surface, {
        "weights": dict(zip(names, wv.tolist())),
        "sure": float(wv @ H @ wv - 2.0 * b @ wv) + const,
    }


def fit_shared_contrast(
    r: np.ndarray,
    e: np.ndarray,
    w: np.ndarray,
    U: np.ndarray,
    sigma_grid=SIGMA_T_GRID,
) -> np.ndarray:
    """Ablation: BASE mean block, one shared weight vector for all contrasts.

    The day-average block keeps the BASE stack (constant and smooth candidates).
    All ``S - 1`` contrast blocks share one convex weight vector chosen by the
    sum of their block SUREs over the zero/constant/smooth dictionary.
    """
    R = U.T @ r
    E = np.einsum("nst,sj->njt", e, U)
    T = r.shape[1]
    mats = smoother_matrices(T, sigma_grid)
    names = list(mats)
    O = [(ej * (w * w)[:, None]).T @ ej for ej in E.transpose(1, 0, 2)]
    b0, _, _, _ = stack_block(
        R[0], O[0], [(k, mats[k], mats[k] @ R[0]) for k in names]
    )
    names = ["zero"] + names
    mats["zero"] = np.zeros((T, T))
    # Replicate the shared-weight objective as concatenated contrast curves
    # with a block-diagonal covariance.
    rr = R[1:].ravel()
    omega = scipy.linalg.block_diag(*O[1:])
    cands = []
    for k in names:
        L = scipy.linalg.block_diag(*[mats[k]] * (len(R) - 1))
        cands.append((k, L, L @ rr))
    bb, _, _, _ = stack_block(rr, omega, cands)
    return U @ np.vstack([b0, bb.reshape(len(R) - 1, T)])
