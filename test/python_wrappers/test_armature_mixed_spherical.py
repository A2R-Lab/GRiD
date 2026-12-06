"""Standalone ABA with a skew scalar joint after a spherical block."""
import contextlib
import io

import numpy as np
import pytest

import grid_rbd
from RBDReference import RBDReference
from URDFParser import URDFParser
from test.test_armature_mixed_spherical import mixed_skew_path

pytestmark = pytest.mark.python_wrappers


@pytest.mark.parametrize("runtime", [False, True], ids=["baked", "runtime"])
def test_aba_mixed_spherical_skew_matches_reference(tmp_path, runtime):
    path = mixed_skew_path(tmp_path)
    with contextlib.redirect_stdout(io.StringIO()):
        ref = RBDReference(URDFParser().parse(str(path)))
    armature = np.array([.1, 0, 0, 0, .4], dtype=np.float32)
    ref.set_armature(armature)
    h = grid_rbd.register_robot(
        f"aba_mixed_skew_{runtime}", str(path), armature=armature,
        runtime_armature=runtime, algorithm_list=["aba"],
        enable_mujoco_kernels=False, max_batch_size=4,
    )
    try:
        rng = np.random.default_rng(1914)
        q = rng.uniform(-.4, .4, (4, h.num_joints)).astype(np.float32)
        q[:, 1:5] /= np.linalg.norm(q[:, 1:5], axis=1, keepdims=True)
        v, u = [rng.uniform(-.4, .4, (4, h.num_vel)).astype(np.float32)
                for _ in range(2)]
        expected = np.stack([ref.aba(qr.astype(float), vr.astype(float), ur.astype(float))
                             for qr, vr, ur in zip(q, v, u)])
        for threads in (1, 32, 128):
            h.set_threads_per_block(threads)
            np.testing.assert_allclose(h.aba(q, v, u), expected, rtol=2e-4, atol=2e-4)
    finally:
        h.close()


def test_first_order_dynamics_mixed_spherical_skew_match_reference(tmp_path):
    """Inverse and forward dynamics and their gradients on a ball joint followed
    by a skew scalar axis, built without any second-order algorithm."""
    path = mixed_skew_path(tmp_path)
    with contextlib.redirect_stdout(io.StringIO()):
        ref = RBDReference(URDFParser().parse(str(path)))
    h = grid_rbd.register_robot(
        "first_order_mixed_skew", str(path), dtype="float64", max_batch_size=4, enable_mujoco_kernels=False,
        algorithm_list=["inverse_dynamics", "forward_dynamics", "inverse_dynamics_gradient",
                        "forward_dynamics_gradient"])
    try:
        nv, gravity = h.num_vel, -4.7
        assert (h.num_joints, nv) == (6, 5)
        rng = np.random.default_rng(1207)
        neutral = np.array([0, 0, 0, 0, 1, 0], dtype=float)
        q = np.stack([ref.integrate(neutral, rng.normal(0, 0.5, nv)) for _ in range(4)])
        v, a, u = rng.normal(0, 0.6, (3, 4, nv))
        want_tau = np.stack([np.ravel(ref.inverse_dynamics(q[i], v[i], a[i], gravity=gravity)[0]) for i in range(4)])
        want_acc = np.stack([np.ravel(ref.forward_dynamics(q[i], v[i], u[i], gravity=gravity)) for i in range(4)])
        want_id = np.stack([np.asarray(ref.inverse_dynamics_gradient(q[i], v[i], a[i], gravity=gravity))
                            for i in range(4)])
        want_fd = np.stack([np.hstack(ref.forward_dynamics_gradient(q[i], v[i], u[i], gravity=gravity))
                            for i in range(4)])
        for threads in (1, 32, 128):
            h.set_threads_per_block(threads)
            np.testing.assert_allclose(h.inverse_dynamics(q, v, a, gravity=gravity), want_tau, rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(h.forward_dynamics(q, v, u, gravity=gravity), want_acc, rtol=1e-9, atol=1e-9)
            np.testing.assert_allclose(h.inverse_dynamics_gradient(q, v, a, gravity=gravity), want_id,
                                       rtol=1e-9, atol=1e-9)
            np.testing.assert_allclose(h.forward_dynamics_gradient(q, v, u, gravity=gravity), want_fd,
                                       rtol=1e-8, atol=1e-8)
        h.set_threads_per_block(0)
        # The skew axis matters: the cardinal fixture's axis gives other torques.
        with contextlib.redirect_stdout(io.StringIO()):
            cardinal = RBDReference(URDFParser().parse(str(_cardinal_path(tmp_path))))
        other = np.ravel(cardinal.inverse_dynamics(q[0], v[0], a[0], gravity=gravity)[0])
        assert np.max(np.abs(other - want_tau[0])) > 1e-2
        # Independent of the reference's analytic gradients: central differences of the
        # GPU values along a configuration tangent and a velocity direction.
        direction, eps = rng.normal(size=(4, 2 * nv)), 1e-6
        moved = lambda s: (np.stack([ref.integrate(q[i], s * eps * direction[i, :nv]) for i in range(4)]),
                           v + s * eps * direction[:, nv:])
        (qp, vp), (qm, vm) = moved(1), moved(-1)
        dtau = (h.inverse_dynamics(qp, vp, a, gravity=gravity) - h.inverse_dynamics(qm, vm, a, gravity=gravity)) / (2 * eps)
        dacc = (h.forward_dynamics(qp, vp, u, gravity=gravity) - h.forward_dynamics(qm, vm, u, gravity=gravity)) / (2 * eps)
        np.testing.assert_allclose(np.einsum("bij,bj->bi", h.inverse_dynamics_gradient(q, v, a, gravity=gravity), direction),
                                   dtau, rtol=2e-6, atol=2e-6)
        fd_grad = h.forward_dynamics_gradient(q, v, u, gravity=gravity)
        np.testing.assert_allclose(np.einsum("bij,bj->bi", fd_grad, direction), dacc,
                                   rtol=2e-6, atol=2e-6 * max(1.0, np.max(np.abs(fd_grad))))
    finally:
        h.close()


def _cardinal_path(tmp_path):
    from pathlib import Path
    source = Path(__file__).parents[2] / "external/URDFParser/tests/fixtures/mixed_spherical_arm.urdf"
    path = tmp_path / "cardinal.urdf"
    path.write_text(source.read_text())
    return path
