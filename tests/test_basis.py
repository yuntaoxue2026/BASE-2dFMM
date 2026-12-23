import numpy as np

from base2dfmm.basis import structural_basis


def test_structural_basis_is_orthonormal_with_mean_direction():
    rng = np.random.default_rng(0)
    R = rng.normal(size=(30, 6, 12))
    U, sigma2, evals = structural_basis(R)
    assert U.shape == (6, 6)
    assert np.allclose(U.T @ U, np.eye(6), atol=1e-12)
    assert np.allclose(U[:, 0], np.ones(6) / np.sqrt(6))
    # Contrast columns are orthogonal to the day-average direction.
    assert np.max(np.abs(U[:, 1:].sum(axis=0))) < 1e-12
    assert sigma2 > 0
    assert evals.shape == (5,)
    assert np.all(np.diff(evals) <= 1e-12) and np.all(evals >= 0)


def test_structural_basis_diagonalizes_contrast_block():
    rng = np.random.default_rng(1)
    R = rng.normal(size=(40, 5, 8))
    U, _, evals = structural_basis(R, sigma2=0.0)
    n, S, T = R.shape
    C = np.einsum("nst,nut->su", R, R) / (n * T)
    D = U.T @ C @ U
    # The zero-mean block is diagonal with the reported eigenvalues.
    assert np.allclose(D[1:, 1:], np.diag(evals), atol=1e-10)
    # The day-average variance is preserved.
    assert np.isclose(D[0, 0], (np.ones(S) / np.sqrt(S)) @ C @ (np.ones(S) / np.sqrt(S)), atol=1e-12)


def test_loss_decomposition_is_exact_for_any_orthogonal_basis():
    rng = np.random.default_rng(2)
    S, T = 7, 13
    U = np.linalg.qr(rng.normal(size=(S, S)))[0]
    beta = rng.normal(size=(S, T))
    B = rng.normal(size=(S, T))
    hat = U @ B
    lhs = np.sum((hat - beta) ** 2) / (S * T)
    target = U.T @ beta
    rhs = np.mean([np.sum((B[j] - target[j]) ** 2) / T for j in range(S)])
    assert np.isclose(lhs, rhs, atol=1e-13)
