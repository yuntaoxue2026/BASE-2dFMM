import numpy as np
import pytest

from base2dfmm.regression import raw_slope_influence, weighted_slope_influence


def _toy(seed=0, n=40, S=4, T=6):
    rng = np.random.default_rng(seed)
    Z = np.column_stack([np.ones(n), rng.normal(size=n)])
    x = rng.normal(size=n)
    gamma = rng.normal(size=(2, S, T))
    beta = rng.normal(size=(S, T))
    Y = np.einsum("ir,rst->ist", Z, gamma) + x[:, None, None] * beta
    return Y, x, Z, beta


def test_unweighted_recovers_signal_without_noise():
    Y, x, Z, beta = _toy()
    r, e, w = raw_slope_influence(Y, x, Z)
    assert np.allclose(r, beta, atol=1e-10)
    assert np.allclose(e, 0.0, atol=1e-10)
    assert np.allclose(w, (x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]) / np.sum(
        (x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]) ** 2
    ))


def test_residual_orthogonality_and_influence():
    Y, x, Z, _ = _toy(seed=1)
    Y = Y + np.random.default_rng(2).normal(scale=0.1, size=Y.shape)
    r, e, w = raw_slope_influence(Y, x, Z)
    # Full-model residuals are orthogonal to the nuisance design and x.
    assert np.max(np.abs(np.einsum("ir,ist->rst", Z, e))) < 1e-10
    assert np.max(np.abs(np.einsum("i,ist->st", x, e))) < 1e-10
    # Weighted residual contributions cancel.
    assert np.max(np.abs(np.einsum("i,ist->st", w, e))) < 1e-10


def test_weighted_with_ones_equals_unweighted():
    Y, x, Z, _ = _toy(seed=3)
    Y = Y + np.random.default_rng(4).normal(scale=0.2, size=Y.shape)
    r1, e1, w1 = raw_slope_influence(Y, x, Z)
    r2, e2, w2 = weighted_slope_influence(Y, x, Z, np.ones(len(Y)))
    assert np.allclose(r1, r2, atol=1e-12)
    assert np.allclose(e1, e2, atol=1e-12)
    assert np.allclose(w1, w2, atol=1e-12)


def test_weighted_orthogonality():
    Y, x, Z, _ = _toy(seed=5)
    v = np.random.default_rng(6).uniform(0.5, 2.0, size=len(Y))
    r, e, w = weighted_slope_influence(Y, x, Z, v)
    assert np.max(np.abs(np.einsum("i,ist->st", w, e))) < 1e-9
    assert np.max(np.abs(np.einsum("ir,ist->rst", Z * v[:, None], e))) < 1e-9
    assert np.max(np.abs(np.einsum("i,ist->st", v * x, e))) < 1e-9


def test_collinear_covariate_raises():
    Y, x, Z, _ = _toy(seed=7)
    with pytest.raises(ValueError):
        raw_slope_influence(Y, Z[:, 0], Z)
