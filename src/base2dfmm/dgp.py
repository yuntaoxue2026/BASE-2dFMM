"""Data-generating processes for the paired simulation experiments.

The model is a two-dimensional functional mixed-effects model observed on a
common ``S x T`` grid (day ``s`` by time-within-day ``t``)::

    Y_i(s, t) = mu(s, t) + x_i * beta(s, t) + x_i * b_i(s)
                + eta_i(s, t) + xi_i(t) + eps_i(s, t).

The five coefficient truths (``t_only``, ``s_only``, ``additive``,
``low_rank``, ``full_2d``) and the three controlled contrast scenarios
(``aligned``, ``misaligned``, ``weak_gap``) follow Online Resource 1.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import helmert

TRUTHS = ("t_only", "s_only", "additive", "low_rank", "full_2d")
CONTROLLED_SCENARIOS = ("aligned", "misaligned", "weak_gap")

# Residual contrast spectra used by the controlled scenarios.
CONTROLLED_SPECTRUM = (3.0, 1.4, 0.7, 0.35, 0.15, 0.05)
WEAK_GAP_SPECTRUM_TOTAL = 5.65


def grids(s: int, t: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Midpoint grids on [0, 1] and the Fourier bases used by the DGP."""
    ss = np.linspace(0, 1, s, endpoint=False) + 0.5 / s
    tt = np.linspace(0, 1, t, endpoint=False) + 0.5 / t
    psi = np.column_stack(
        [np.sqrt(2) * np.sin(2 * np.pi * ss), np.sqrt(2) * np.cos(2 * np.pi * ss)]
    )
    phi = np.column_stack(
        [
            np.sqrt(2) * np.sin(2 * np.pi * tt),
            np.sqrt(2) * np.cos(2 * np.pi * tt),
            np.sqrt(2) * np.sin(4 * np.pi * tt),
        ]
    )
    return ss, tt, psi, phi


def true_surface(name: str, s: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Evaluate one of the five coefficient surfaces on the grid (s, t)."""
    ss, tt = np.meshgrid(s, t, indexing="ij")
    if name == "t_only":
        return 0.8 * np.sin(2 * np.pi * tt) + 0.35 * np.cos(4 * np.pi * tt)
    if name == "s_only":
        return 0.8 * np.cos(2 * np.pi * ss) - 0.3 * np.sin(4 * np.pi * ss)
    if name == "additive":
        return 0.65 * np.sin(2 * np.pi * tt) + 0.5 * np.cos(2 * np.pi * ss)
    if name == "low_rank":
        return (0.55 + np.sin(2 * np.pi * tt)) * (0.45 + np.cos(2 * np.pi * ss))
    if name in {"full_2d", "full_weak", "full_strong"}:
        interaction_scale = {"full_weak": 0.5, "full_2d": 1.0, "full_strong": 2.0}[name]
        bump1 = 1.2 * np.exp(-((ss - 0.28) ** 2 / 0.018 + (tt - 0.68) ** 2 / 0.012))
        bump2 = 0.9 * np.exp(-((ss - 0.72) ** 2 / 0.025 + (tt - 0.28) ** 2 / 0.018))
        return (
            0.45 * np.sin(2 * np.pi * tt)
            + 0.35 * np.cos(2 * np.pi * ss)
            + interaction_scale * (bump1 - bump2)
        )
    raise ValueError(name)


def generate_data(
    n: int,
    s: int,
    t: int,
    truth: str,
    covariance: str,
    seed: int,
    intercept_eigs=(1.0, 0.45, 0.2),
    random_slope_const: float = 0.5,
    noise_scale: float = 0.5,
) -> dict:
    """Simulate one data set of the paired simulation model.

    Parameters
    ----------
    n, s, t : int
        Number of subjects, days and time points per day.
    truth : str
        One of ``t_only``, ``s_only``, ``additive``, ``low_rank``, ``full_2d``.
    covariance : {"separable", "nonseparable"}
        Error covariance of the random functional effect ``eta``.
    seed : int
        Seed for ``numpy.random.default_rng``.
    intercept_eigs : sequence of float or None
        Eigenvalues of the subject-level random intercept ``xi_i(t)`` that is
        constant across days.  ``None`` removes this component.
    random_slope_const : float
        Loading of the constant direction in the random slope ``b_i(s)``.
    noise_scale : float
        Standard deviation of the white measurement noise.

    Returns
    -------
    dict with keys ``Y`` (n, S, T), ``x`` (n,), ``Z`` (n, 1), ``beta`` (S, T),
    ``population_mean`` (n, S, T), ``s``, ``t`` and ``dgp``.
    """
    rng = np.random.default_rng(seed)
    ss, tt, psi, phi = grids(s, t)
    beta = true_surface(truth, ss, tt)
    mu = (
        0.5 * np.sin(2 * np.pi * tt)[None, :]
        + 0.3 * np.cos(2 * np.pi * ss)[:, None]
        + 0.2
    )
    x = rng.normal(size=n)

    if covariance == "separable":
        eigenvalues = np.outer(np.array([1.0, 0.5]), np.array([1.0, 0.45, 0.2]))
    elif covariance == "nonseparable":
        eigenvalues = np.array([[1.0, 0.15, 0.5], [0.25, 0.8, 0.1]])
    else:
        raise ValueError(covariance)
    scores = rng.normal(size=(n, 2, 3))
    eta = np.einsum(
        "njk,sj,tk->nst",
        scores * np.sqrt(eigenvalues)[None, :, :],
        psi,
        phi,
        optimize=True,
    )

    # Subject-level random intercept: a daily profile constant across days.
    if intercept_eigs is not None:
        lam0 = np.asarray(intercept_eigs, dtype=float)
        z0 = rng.normal(size=(n, len(lam0)))
        xi = np.einsum("nk,tk->nt", z0 * np.sqrt(lam0)[None, :], phi, optimize=True)
        random_intercept = np.broadcast_to(xi[:, None, :], (n, s, t))
    else:
        random_intercept = np.zeros((n, s, t))

    # Random slope in x: optional constant (non-zero-mean) component in s.
    slope_scores = rng.normal(size=(n, 3))
    random_slope = np.einsum(
        "nj,sj->ns",
        slope_scores * np.array([random_slope_const, 0.6, 0.3]),
        np.column_stack([np.ones(s), psi]),
        optimize=True,
    )

    noise = rng.normal(scale=noise_scale, size=(n, s, t))
    population_mean = mu[None, :, :] + x[:, None, None] * beta[None, :, :]
    Y = (
        population_mean
        + x[:, None, None] * random_slope[:, :, None]
        + eta
        + random_intercept
        + noise
    )
    return {
        "Y": Y,
        "x": x,
        "Z": np.ones((n, 1)),
        "beta": beta,
        "population_mean": population_mean,
        "s": ss,
        "t": tt,
        "dgp": "v3",
    }


def generate_controlled_data(
    n: int,
    s: int,
    t: int,
    scenario: str,
    seed: int,
    covariance: str = "nonseparable",
) -> dict:
    """Simulate one of the controlled contrast scenarios.

    ``aligned`` and ``misaligned`` use the spectrum (3, 1.4, 0.7, 0.35, 0.15,
    0.05); ``weak_gap`` uses ``linspace(1.05, 0.95, 6) * 5.65 / 6`` so that the
    trace stays 5.65.  The truth is ``sqrt(S)`` times the normalized sine curve
    along the leading covariance direction (``aligned``), an equal mix of the
    leading and last directions (``misaligned``), or the leading direction
    (``weak_gap``).  Additional iid noise of standard deviation 0.5 is added.
    """
    if scenario not in CONTROLLED_SCENARIOS:
        raise ValueError(scenario)
    d = generate_data(n, s, t, "full_2d", covariance, seed)
    rng = np.random.default_rng(seed + 13)
    rotation = np.linalg.qr(rng.normal(size=(s - 1, s - 1)))[0]
    H = np.column_stack([np.ones(s) / np.sqrt(s), helmert(s).T])
    V = H[:, 1:] @ rotation
    if scenario == "weak_gap":
        lam = np.linspace(1.05, 0.95, 6) * (WEAK_GAP_SPECTRUM_TOTAL / 6)
    else:
        lam = np.array(CONTROLLED_SPECTRUM)
    f = np.sin(np.linspace(0, 2 * np.pi, t))
    f /= np.sqrt(np.mean(f * f))
    if scenario == "misaligned":
        direction = (V[:, 0] + V[:, -1]) / np.sqrt(2)
    else:
        direction = V[:, 0]
    truth = np.sqrt(s) * direction[:, None] * f
    noise = np.einsum(
        "nk,sk,t->nst", rng.normal(size=(n, s - 1)) * np.sqrt(lam), V, f
    ) + rng.normal(scale=0.5, size=(n, s, t))
    d["beta"] = truth
    d["Y"] = d["x"][:, None, None] * truth + noise
    return d
