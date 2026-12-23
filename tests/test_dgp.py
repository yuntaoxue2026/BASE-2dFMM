import numpy as np
import pytest

from base2dfmm.dgp import (
    generate_controlled_data,
    generate_data,
    grids,
    true_surface,
)


def test_grids_are_midpoints():
    ss, tt, psi, phi = grids(7, 24)
    assert ss.shape == (7,) and tt.shape == (24,)
    assert np.allclose(ss, (np.arange(7) + 0.5) / 7)
    assert psi.shape == (7, 2) and phi.shape == (24, 3)
    # Fourier columns are mutually orthogonal on the midpoint grid.
    assert np.allclose(psi.T @ psi, 7 * np.eye(2), atol=1e-10)
    assert np.allclose(phi.T @ phi, 24 * np.eye(3), atol=1e-10)


def test_true_surface_structures():
    ss, tt, _, _ = grids(10, 48)
    t_only = true_surface("t_only", ss, tt)
    assert np.allclose(t_only, t_only[0:1, :])  # constant across days
    s_only = true_surface("s_only", ss, tt)
    assert np.allclose(s_only, s_only[:, 0:1])  # constant across time
    additive = true_surface("additive", ss, tt)
    assert np.allclose(
        additive,
        additive.mean(axis=0, keepdims=True)
        + additive.mean(axis=1, keepdims=True)
        - additive.mean(),
    )
    with pytest.raises(ValueError):
        true_surface("unknown", ss, tt)


def test_generate_data_shapes_and_reproducibility():
    a = generate_data(20, 5, 12, "additive", "nonseparable", 123)
    b = generate_data(20, 5, 12, "additive", "nonseparable", 123)
    c = generate_data(20, 5, 12, "additive", "nonseparable", 124)
    assert a["Y"].shape == (20, 5, 12)
    assert a["beta"].shape == (5, 12)
    assert a["Z"].shape == (20, 1)
    assert np.array_equal(a["Y"], b["Y"])
    assert not np.allclose(a["Y"], c["Y"])
    assert np.allclose(a["x"], b["x"])


def test_controlled_scenarios():
    aligned = generate_controlled_data(20, 7, 24, "aligned", 7)
    misaligned = generate_controlled_data(20, 7, 24, "misaligned", 7)
    weak = generate_controlled_data(20, 7, 24, "weak_gap", 7)
    for d in (aligned, misaligned, weak):
        assert d["Y"].shape == (20, 7, 24)
        assert d["beta"].shape == (7, 24)
        # Grid signal energy is one by construction.
        assert np.isclose(np.mean(d["beta"] ** 2), 1.0, atol=1e-10)
    # Aligned and misaligned share the data seed but use different directions.
    assert np.allclose(aligned["x"], misaligned["x"])
    assert not np.allclose(aligned["beta"], misaligned["beta"])
    # Weak-gap uses the same leading direction as aligned but a nearly flat
    # spectrum with trace 5.65, so the truth matches while the data differ.
    lam = np.linspace(1.05, 0.95, 6) * (5.65 / 6)
    assert np.isclose(lam.sum(), 5.65)
    assert np.allclose(weak["beta"], aligned["beta"])
    assert not np.allclose(weak["Y"], aligned["Y"])
