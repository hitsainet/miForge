"""The no-language-model solve that acceptance compares an edit with (FR-016.66, WR-68, D34).

At a candidate's own site, the regularised constrained least-norm edit (arXiv 2612.11187, Eq. 3)::

    beta* = argmin_{J_tar beta = delta*}  ||J_side beta||^2 + gamma ||beta||^2

``J_tar`` (k x n) maps an edit to the target change it must make exactly (``delta*``, k);
``J_side`` (m x n) maps it to the side effects it should keep small; ``gamma > 0`` keeps the
quadratic form positive definite when ``J_side`` is rank-deficient (a site with fewer side rows
than parameters, the usual case). With ``M = J_side^T J_side + gamma I``, the Lagrange conditions
give ``beta* = M^-1 J_tar^T (J_tar M^-1 J_tar^T)^-1 delta*``.

Pure numpy, float64, deterministic. Used by acceptance records only: never offered to the editor
(the editor never sees it, so it cannot be the editor's solution in disguise). Nothing here reads or
writes weights.
"""

from __future__ import annotations

import numpy as np

#: The default regulariser: small against unit-scale Jacobians, large enough that ``M`` is
#: invertible in float64 when ``J_side`` has a null space.
GAMMA_DEFAULT = 1e-6


class ClosedFormError(ValueError):
    """The inputs do not define a solve (shapes, a non-positive gamma, a rank-deficient target)."""


def solve(
    j_tar: np.ndarray,
    delta: np.ndarray,
    j_side: np.ndarray,
    gamma: float = GAMMA_DEFAULT,
) -> np.ndarray:
    """``beta*`` for ``J_tar beta = delta`` minimising ``||J_side beta||^2 + gamma ||beta||^2``."""
    j_tar = np.atleast_2d(np.asarray(j_tar, dtype=np.float64))
    j_side = np.atleast_2d(np.asarray(j_side, dtype=np.float64))
    delta = np.asarray(delta, dtype=np.float64).reshape(-1)
    k, n = j_tar.shape
    if j_side.shape[1] != n:
        raise ClosedFormError(f"J_side has {j_side.shape[1]} columns; J_tar has {n}.")
    if delta.size != k:
        raise ClosedFormError(f"delta has {delta.size} entries; J_tar has {k} rows.")
    if not gamma > 0:
        raise ClosedFormError("gamma must be positive (it keeps the quadratic form invertible).")
    m = j_side.T @ j_side + gamma * np.eye(n)
    # M is symmetric positive definite: Cholesky, then two triangular-equivalent solves.
    chol = np.linalg.cholesky(m)
    m_inv_jt = np.linalg.solve(chol.T, np.linalg.solve(chol, j_tar.T))  # n x k
    schur = j_tar @ m_inv_jt  # k x k
    if np.linalg.matrix_rank(schur) < k:
        raise ClosedFormError("J_tar's rows are dependent: the target constraints conflict.")
    return m_inv_jt @ np.linalg.solve(schur, delta)


def objective(j_side: np.ndarray, beta: np.ndarray, gamma: float = GAMMA_DEFAULT) -> float:
    """``||J_side beta||^2 + gamma ||beta||^2``, for the acceptance row beside the editor's edit."""
    side = np.asarray(j_side, dtype=np.float64) @ np.asarray(beta, dtype=np.float64)
    return float(side @ side + gamma * float(np.asarray(beta, dtype=np.float64) @ beta))
