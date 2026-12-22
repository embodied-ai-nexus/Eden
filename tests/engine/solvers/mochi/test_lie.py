"""Unit tests for the 3x3 Lie-algebra and symmetric-projection helpers in ``eden.engine.solvers.mochi.lie``."""

import genesis as gs
import numpy as np
import pytest
import quadrants as qd

from eden.engine.solvers.mochi.lie import is_spd3, project_sym_above3, project_sym_psd3
from tests.support.asserts import assert_allclose


@qd.kernel
def _kernel_test_spd_and_project(
    S_in: qd.types.ndarray(dtype=qd.f64, ndim=2),
    F_in: qd.types.ndarray(dtype=qd.f64, ndim=2),
    out_spd: qd.types.ndarray(dtype=qd.i32, ndim=1),
    out_above: qd.types.ndarray(dtype=qd.f64, ndim=2),
    out_psd: qd.types.ndarray(dtype=qd.f64, ndim=2),
):
    S = qd.Matrix.zero(gs.qd_float, 3, 3)
    F = qd.Matrix.zero(gs.qd_float, 3, 3)
    for i, j in qd.static(qd.ndrange(3, 3)):
        S[i, j] = S_in[i, j]
        F[i, j] = F_in[i, j]
    out_spd[0] = 1 if is_spd3(S) else 0
    A = project_sym_above3(S, F)
    P = project_sym_psd3(S, 1e-12)
    for i, j in qd.static(qd.ndrange(3, 3)):
        out_above[i, j] = A[i, j]
        out_psd[i, j] = P[i, j]


def _eval_lie_ops(S: np.ndarray, F: np.ndarray):
    out_spd = np.zeros((1,), dtype=np.int32)
    out_above = np.zeros((3, 3), dtype=np.float64)
    out_psd = np.zeros((3, 3), dtype=np.float64)
    _kernel_test_spd_and_project(
        np.ascontiguousarray(S, dtype=np.float64),
        np.ascontiguousarray(F, dtype=np.float64),
        out_spd,
        out_above,
        out_psd,
    )
    return bool(out_spd[0]), out_above, out_psd


@pytest.mark.precision("64")
def test_is_spd3_and_project_sym_above3():
    F = np.diag([0.5, 1.0, 2.0])

    # Strictly above F: returned untouched.
    S_above = np.array([[2.0, 0.2, -0.1], [0.2, 3.0, 0.3], [-0.1, 0.3, 4.0]])
    spd, proj_above, proj_psd = _eval_lie_ops(S_above, F)
    assert spd
    assert_allclose(proj_above, S_above, tol=1e-15)
    assert_allclose(proj_psd, S_above, tol=1e-15)

    # Indefinite matrix (mimics rotational inertia Hessian beyond pi/2 spin per step):
    # project_sym_above3 raises S - F above a positive floor; project_sym_psd3 clamps negative eigenvalues to eps.
    S_indef = np.array([[-3.0, 0.5, 0.2], [0.5, 0.2, -0.4], [0.2, -0.4, 5.0]])
    spd, proj_above, proj_psd = _eval_lie_ops(S_indef, F)
    assert not spd
    assert_allclose(proj_above, proj_above.T, tol=1e-14)
    assert_allclose(proj_psd, proj_psd.T, tol=1e-14)
    eig_excess = np.linalg.eigvalsh(proj_above - F)
    assert (eig_excess > 0.0).all()
    eig_psd = np.linalg.eigvalsh(proj_psd)
    assert (eig_psd >= 1e-12 - 1e-15).all()
    # Eigenvalue already well above F is preserved cleanly when S and F share eigenvectors.
    S_diag = np.diag([-1.0, 0.5, 6.0])
    _, proj_diag, _ = _eval_lie_ops(S_diag, F)
    assert proj_diag[0, 0] > F[0, 0]
    assert proj_diag[1, 1] > F[1, 1]
    assert_allclose(proj_diag[2, 2], 6.0, tol=1e-13)
