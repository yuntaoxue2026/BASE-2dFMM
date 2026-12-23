import numpy as np

from base2dfmm.smoothers import SIGMA_T_GRID, smoother_matrices


def test_dictionary_shapes_and_symmetry():
    T = 24
    mats = smoother_matrices(T)
    expected = ["const"] + [f"smooth_{s}" for s in SIGMA_T_GRID]
    assert list(mats) == expected
    for name, L in mats.items():
        assert L.shape == (T, T)
        assert np.allclose(L, L.T, atol=1e-14)
        # Each smoother reproduces constant curves.
        assert np.allclose(L @ np.ones(T), np.ones(T), atol=1e-12)


def test_const_is_averaging_projection():
    T = 10
    P = smoother_matrices(T)["const"]
    assert np.allclose(P, np.ones((T, T)) / T)
    assert np.allclose(P @ P, P)
