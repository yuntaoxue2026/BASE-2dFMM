import numpy as np
import pytest
from scipy.linalg import helmert

from base2dfmm.base import (
    block_sure,
    fit_block_adaptive,
    fit_block_global,
    fit_shared_contrast,
    stack_block,
)
from base2dfmm.basis import structural_basis
from base2dfmm.dgp import generate_data
from base2dfmm.regression import raw_slope_influence
from base2dfmm.smoothers import smoother_matrices


def _fit(truth="additive", seed=11, n=60, S=5, T=12):
    d = generate_data(n, S, T, truth, "nonseparable", seed)
    r, e, w = raw_slope_influence(d["Y"], d["x"], d["Z"])
    U = structural_basis(e)[0]
    return d, r, e, w, U


def test_block_sure_matches_definition():
    rng = np.random.default_rng(0)
    T = 8
    R_j = rng.normal(size=T)
    E = rng.normal(size=(30, T))
    Omega = E.T @ E
    L = smoother_matrices(T)["smooth_1.0"]
    sure, fit, tr_l, tr_o = block_sure(R_j, Omega, L)
    assert np.isclose(fit, np.mean((L @ R_j - R_j) ** 2))
    assert np.isclose(tr_l, np.trace(L @ Omega) / T)
    assert np.isclose(tr_o, np.trace(Omega) / T)
    assert np.isclose(sure, fit + 2 * tr_l - tr_o)


def test_stack_block_returns_simplex_and_consistent_sure():
    rng = np.random.default_rng(1)
    T = 10
    R_j = rng.normal(size=T)
    E = rng.normal(size=(25, T))
    Omega = E.T @ E
    mats = smoother_matrices(T)
    names = ["zero", "const", "smooth_1.0", "smooth_1.8"]
    Ls = [np.zeros((T, T)), mats["const"], mats["smooth_1.0"], mats["smooth_1.8"]]
    cands = [(k, L, L @ R_j) for k, L in zip(names, Ls)]
    fitted, w, out_names, sure = stack_block(R_j, Omega, cands)
    assert out_names == names
    assert np.all(w >= -1e-12) and np.isclose(w.sum(), 1.0)
    L_mix = sum(wk * L for wk, L in zip(w, Ls))
    assert np.allclose(fitted, L_mix @ R_j, atol=1e-12)
    assert np.isclose(sure, block_sure(R_j, Omega, L_mix)[0], atol=1e-10)
    single = min(block_sure(R_j, Omega, L)[0] for L in Ls)
    assert sure <= single + 1e-8


def test_fit_block_adaptive_stack_matches_block_construction():
    d, r, e, w, U = _fit()
    surface, info = fit_block_adaptive(r, e, w, U, method="stack")
    S, T = r.shape
    assert surface.shape == (S, T)
    assert len(info) == S
    mats = smoother_matrices(T)
    B = U.T @ surface
    for j, block in enumerate(info):
        weights = block["weights"]
        assert np.isclose(sum(weights.values()), 1.0)
        L = np.zeros((T, T))
        for name, wk in weights.items():
            L += wk * (np.zeros((T, T)) if name == "zero" else mats[name])
        assert np.allclose(B[j], L @ (U.T @ r)[j], atol=1e-9)
    # Block 0 never uses the zero operator.
    assert "zero" not in info[0]["weights"]


def test_fit_block_adaptive_select_and_global():
    d, r, e, w, U = _fit(seed=12)
    surface, info = fit_block_adaptive(r, e, w, U, method="select")
    assert surface.shape == r.shape
    assert all("choice" in block for block in info)
    gsurface, ginfo = fit_block_global(r, e, w, U)
    assert gsurface.shape == r.shape
    weights = np.array(list(ginfo["weights"].values()))
    assert np.all(weights >= -1e-12) and np.isclose(weights.sum(), 1.0)
    with pytest.raises(ValueError):
        fit_block_adaptive(r, e, w, U, method="unknown")


def test_shared_contrast_is_rotation_invariant():
    d = generate_data(80, 7, 24, "full_2d", "nonseparable", 621)
    r, e, w = raw_slope_influence(d["Y"], d["x"], d["Z"])
    U = structural_basis(e)[0]
    H = np.column_stack([np.ones(7) / np.sqrt(7), helmert(7).T])
    err = np.max(abs(fit_shared_contrast(r, e, w, U) - fit_shared_contrast(r, e, w, H)))
    assert err < 1e-6


def test_fit_handles_weighted_inputs():
    d = generate_data(50, 5, 12, "t_only", "nonseparable", 5)
    rng = np.random.default_rng(6)
    v = rng.uniform(0.5, 2.0, size=50)
    from base2dfmm.regression import weighted_slope_influence

    r, e, w = weighted_slope_influence(d["Y"], d["x"], d["Z"], v)
    U = structural_basis(e * np.sqrt(v / v.mean())[:, None, None])[0]
    surface, info = fit_block_adaptive(r, e, w, U, method="stack")
    assert surface.shape == (5, 12)
    assert np.isfinite(surface).all()
