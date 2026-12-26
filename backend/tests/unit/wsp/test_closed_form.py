"""FR-016.66 (WR-68): the closed-form no-LM solve matches a known solution to 1e-8.

Controls (FTASKS 32.4): drop gamma (the ill-conditioned fixture goes red); remove the acceptance
template row (``tests/docs/test_acceptance_templates.py`` goes red).
"""

from __future__ import annotations

import numpy as np
import pytest

from wsp.weight_ops.closed_form import ClosedFormError, objective, solve


def _kkt(j_tar: np.ndarray, delta: np.ndarray, j_side: np.ndarray, gamma: float) -> np.ndarray:
    """The reference: the full KKT system solved directly, an independent route to beta*."""
    k, n = j_tar.shape
    m = 2 * (j_side.T @ j_side + gamma * np.eye(n))
    top = np.hstack([m, j_tar.T])
    bottom = np.hstack([j_tar, np.zeros((k, k))])
    rhs = np.concatenate([np.zeros(n), delta])
    return np.linalg.solve(np.vstack([top, bottom]), rhs)[:n]


def test_a_synthetic_site_with_a_known_solution_matches_to_1e_8() -> None:
    # Known by construction: J_side = I, gamma = 1 -> beta* is the minimum-norm solution of
    # J_tar beta = delta, i.e. pinv(J_tar) @ delta.
    rng = np.random.default_rng(7)
    j_tar = rng.standard_normal((3, 12))
    delta = rng.standard_normal(3)
    beta = solve(j_tar, delta, np.eye(12), gamma=1.0)
    np.testing.assert_allclose(beta, np.linalg.pinv(j_tar) @ delta, rtol=0, atol=1e-8)
    np.testing.assert_allclose(j_tar @ beta, delta, rtol=0, atol=1e-8)


def test_a_general_site_matches_the_kkt_reference_and_meets_the_constraint() -> None:
    rng = np.random.default_rng(11)
    j_tar = rng.standard_normal((2, 20))
    j_side = rng.standard_normal((30, 20))
    delta = rng.standard_normal(2)
    beta = solve(j_tar, delta, j_side, gamma=1e-3)
    np.testing.assert_allclose(beta, _kkt(j_tar, delta, j_side, 1e-3), rtol=0, atol=1e-8)
    np.testing.assert_allclose(j_tar @ beta, delta, rtol=0, atol=1e-8)
    # beta* is the minimiser: any feasible perturbation (in J_tar's null space) costs more.
    null = np.linalg.svd(j_tar)[2][2:].T
    worse = beta + null @ rng.standard_normal(null.shape[1]) * 1e-2
    assert objective(j_side, worse, 1e-3) > objective(j_side, beta, 1e-3)


def test_an_ill_conditioned_site_needs_gamma() -> None:
    # J_side has fewer rows than parameters (rank 4 of 16): without gamma, M is singular.
    rng = np.random.default_rng(3)
    j_tar = rng.standard_normal((2, 16))
    j_side = rng.standard_normal((4, 16))
    delta = np.array([0.5, -1.0])
    beta = solve(j_tar, delta, j_side, gamma=1e-2)
    np.testing.assert_allclose(beta, _kkt(j_tar, delta, j_side, 1e-2), rtol=0, atol=1e-8)
    assert np.all(np.isfinite(beta))


@pytest.mark.parametrize("gamma", [0.0, -1.0])
def test_a_non_positive_gamma_is_refused(gamma: float) -> None:
    with pytest.raises(ClosedFormError, match="gamma"):
        solve(np.eye(2), np.ones(2), np.eye(2), gamma=gamma)


def test_conflicting_targets_and_bad_shapes_are_refused() -> None:
    with pytest.raises(ClosedFormError, match="dependent"):
        solve(np.array([[1.0, 0.0], [2.0, 0.0]]), np.ones(2), np.eye(2), gamma=1.0)
    with pytest.raises(ClosedFormError, match="columns"):
        solve(np.eye(2), np.ones(2), np.eye(3))
