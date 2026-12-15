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


SECOND_ORDER = ["inverse_dynamics", "forward_dynamics", "inverse_dynamics_gradient", "forward_dynamics_gradient",
                "idsva_so_body_frame", "fdsva_so", "integrator", "integrator_gradient", "integrator_hessian"]


def second_order_mixed_skew_errors(tmp_path, report=None):
    """Second order on a ball joint followed by a skew scalar axis, against the
    reference at 1, 32 and 128 threads and against central differences of the
    library's own first-order gradients. ``report(name, error, scale)`` receives
    every maximum error; the assertions are the test."""
    report = report or (lambda *args: None)
    path = mixed_skew_path(tmp_path)
    with contextlib.redirect_stdout(io.StringIO()):
        ref = RBDReference(URDFParser().parse(str(path)))
        cardinal = RBDReference(URDFParser().parse(str(_cardinal_path(tmp_path))))
    h = grid_rbd.register_robot("second_order_mixed_skew", str(path), dtype="float64", max_batch_size=4,
                                enable_mujoco_kernels=False, algorithm_list=SECOND_ORDER)
    try:
        nv, gravity, dt, batch = h.num_vel, -4.7, 0.05, 4
        assert (h.num_joints, nv) == (6, 5)
        rng = np.random.default_rng(1208)
        neutral = np.array([0, 0, 0, 0, 1, 0], dtype=float)
        q = np.stack([ref.integrate(neutral, rng.normal(0, 0.5, nv)) for _ in range(batch)])
        v, a, u = rng.normal(0, 0.6, (3, batch, nv))
        x = np.concatenate((q, v), axis=1)
        rows = lambda fn: [np.stack(block) for block in zip(*(fn(i) for i in range(batch)))]
        want_id = rows(lambda i: [np.asarray(t) for t in ref.idsva_so(q[i], v[i], a[i], gravity=gravity)])
        want_fd = rows(lambda i: [np.asarray(t) for t in ref.fdsva_so(q[i], v[i], u[i], gravity=gravity)])
        schemes = ("euler", "semi_implicit_euler")
        want_step = {scheme: np.stack([np.asarray(ref.plant_step_hessian(q[i], v[i], u[i], dt, scheme, gravity=gravity))
                                       for i in range(batch)]) for scheme in schemes}
        # The skew axis matters: the cardinal fixture's axis gives another tensor.
        other = np.asarray(cardinal.idsva_so(q[0], v[0], a[0], gravity=gravity)[0])
        assert np.max(np.abs(other - want_id[0][0])) > 1e-2

        first = None
        for threads in (1, 32, 128):
            h.set_threads_per_block(threads)
            got_id = h.idsva_so(q, v, a, gravity=gravity)
            got_fd = h.fdsva_so(q, v, u, gravity=gravity)
            got_step = {scheme: h.plant_step_hessian(x, u, dt, integrator_type=scheme, gravity=gravity)
                        for scheme in schemes}
            for block, (got, want) in enumerate(zip(got_id, want_id)):
                report(f"idsva_so block {block} at {threads} threads", np.max(np.abs(got - want)), np.max(np.abs(want)))
                np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-10, err_msg=f"idsva_so block {block}, {threads} threads")
            for block, (got, want) in enumerate(zip(got_fd, want_fd)):
                report(f"fdsva_so block {block} at {threads} threads", np.max(np.abs(got - want)), np.max(np.abs(want)))
                np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9, err_msg=f"fdsva_so block {block}, {threads} threads")
            for scheme in schemes:
                report(f"plant_step_hessian {scheme} at {threads} threads",
                       np.max(np.abs(got_step[scheme] - want_step[scheme])), np.max(np.abs(want_step[scheme])))
                np.testing.assert_allclose(got_step[scheme], want_step[scheme], rtol=1e-9, atol=1e-9,
                                           err_msg=f"plant_step_hessian {scheme}, {threads} threads")
            # thread-count invariance: the same bits at every thread count
            flat = [np.array(t) for t in (*got_id, *got_fd, *got_step.values())]
            if first is None:
                first = flat
            for one, other_count in zip(first, flat):
                np.testing.assert_array_equal(one, other_count, err_msg=f"{threads} threads against 1 thread")
        h.set_threads_per_block(0)

        # Independent of the reference's second order: central differences of the
        # library's own first-order gradients along a configuration tangent and a
        # velocity direction (and an input direction for the step).
        eps = 1e-6
        dq, dv, du = rng.normal(size=(3, batch, nv))
        zero = np.zeros_like(dq)

        def difference(fn, dq_, dv_, du_=zero):
            moved = lambda s: fn(np.stack([ref.integrate(q[i], s * eps * dq_[i]) for i in range(batch)]),
                                 v + s * eps * dv_, u + s * eps * du_)
            return (moved(1) - moved(-1)) / (2 * eps)

        id_grad = lambda q_, v_, u_: h.inverse_dynamics_gradient(q_, v_, a, gravity=gravity)
        fd_grad = lambda q_, v_, u_: h.forward_dynamics_gradient(q_, v_, u_, gravity=gravity)
        got_id = h.idsva_so(q, v, a, gravity=gravity)
        got_fd = h.fdsva_so(q, v, u, gravity=gravity)
        # blocks: [0] d2/dq dq, [1] d(d/dv)/dq, [2] d2/dv dv; index [output, column, direction]
        for name, blocks, grad in (("idsva_so", got_id, id_grad), ("fdsva_so", got_fd, fd_grad)):
            along_q, along_v = difference(grad, dq, zero), difference(grad, zero, dv)
            for label, got, want in (
                    ("dqdq", np.einsum("bijk,bk->bij", blocks[0], dq), along_q[:, :, :nv]),
                    ("dvdq", np.einsum("bijk,bk->bij", blocks[1], dq), along_q[:, :, nv:]),
                    ("dvdv", np.einsum("bijk,bk->bij", blocks[2], dv), along_v[:, :, nv:])):
                scale = max(1.0, np.max(np.abs(blocks[0])))
                report(f"{name} {label} against central differences of the first-order gradient",
                       np.max(np.abs(got - want)), np.max(np.abs(want)))
                np.testing.assert_allclose(got, want, rtol=2e-6, atol=2e-6 * scale, err_msg=f"{name} {label}")
        # dM/dq (idsva_so block 3) against differences of the mass matrix read from inverse dynamics
        def mass(q_, v_, u_):
            bias = h.inverse_dynamics(q_, zero, zero, gravity=gravity)
            return np.stack([h.inverse_dynamics(q_, zero, np.broadcast_to(np.eye(nv)[k], (batch, nv)).copy(),
                                                gravity=gravity) - bias for k in range(nv)], axis=2)
        want = difference(mass, dq, zero)
        got = np.einsum("bijk,bk->bij", got_id[3], dq)
        report("idsva_so dM/dq against central differences of the mass matrix", np.max(np.abs(got - want)), np.max(np.abs(want)))
        np.testing.assert_allclose(got, want, rtol=2e-6, atol=2e-6)
        # fdsva_so block 3 (d(dqdd/du)/dq) against differences of the inverse mass matrix
        def inverse_mass(q_, v_, u_):
            free = h.forward_dynamics(q_, zero, zero, gravity=gravity)
            return np.stack([h.forward_dynamics(q_, zero, np.broadcast_to(np.eye(nv)[k], (batch, nv)).copy(),
                                                gravity=gravity) - free for k in range(nv)], axis=2)
        want = difference(inverse_mass, dq, zero)
        got = np.einsum("bijk,bk->bij", got_fd[3], dq)
        report("fdsva_so d(dqdd/du)/dq against central differences of the inverse mass matrix",
               np.max(np.abs(got - want)), np.max(np.abs(want)))
        np.testing.assert_allclose(got, want, rtol=2e-6, atol=2e-6 * max(1.0, np.max(np.abs(got_fd[3]))))
        for scheme in schemes:
            step = lambda q_, v_, u_: h.integrator_gradient(q_, v_, u_, dt, integrator_type=scheme, gravity=gravity)
            hess = h.plant_step_hessian(x, u, dt, integrator_type=scheme, gravity=gravity)
            got = np.einsum("boac,ba->boc", hess, np.concatenate((dq, dv, du), axis=1))
            want = difference(step, dq, dv, du)
            report(f"plant_step_hessian {scheme} against central differences of integrator_gradient",
                   np.max(np.abs(got - want)), np.max(np.abs(want)))
            np.testing.assert_allclose(got, want, rtol=2e-6, atol=2e-6 * max(1.0, np.max(np.abs(hess))),
                                       err_msg=scheme)
    finally:
        h.close()


def test_second_order_mixed_spherical_skew_matches_reference(tmp_path):
    second_order_mixed_skew_errors(tmp_path)


def _cardinal_path(tmp_path):
    from pathlib import Path
    source = Path(__file__).parents[2] / "external/URDFParser/tests/fixtures/mixed_spherical_arm.urdf"
    path = tmp_path / "cardinal.urdf"
    path.write_text(source.read_text())
    return path
