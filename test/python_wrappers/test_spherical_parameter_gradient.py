"""Inertial-parameter regressor and gradients with a ball joint inside the chain.

`mixed_spherical_arm` is revolute, ball, revolute: the ball joint has four
position coordinates and three velocity slots, so the handle's position width
exceeds its velocity width on a fixed base and the floating layout carries two
quaternion blocks. The regressor Y, the forward-dynamics parameter gradient
-Minv Y (with a batch of link wrenches, one shared wrench set and none), the
parameter-differentiable values and their vector-Jacobian products are compared
with RBDReference in double precision at a non-default gravity. The kernels the
family composes (mass matrix and its inverse, inverse and forward dynamics and
their state gradients) are compared directly as well: on the floating layout
they share the position and velocity slot maps the family depends on.
"""
from pathlib import Path

import grid_rbd
import numpy as np
import pytest


pytestmark = [pytest.mark.python_wrappers, pytest.mark.fp64_alpha]

GRAVITY = -2.3
BATCH = 4


@pytest.mark.parametrize("floating", [False, True], ids=["fixed", "floating"])
def test_spherical_parameter_gradients_match_reference(floating):
    import jax
    import jax.numpy as jnp
    import torch
    from URDFParser import URDFParser
    from RBDReference import RBDReference
    from grid_codegen.model_descriptor import descriptor_from_robot

    path = (Path(__file__).resolve().parents[2] / "external/URDFParser/tests/fixtures"
            / "mixed_spherical_arm.urdf")
    name = f"spherical_param_gradient_{int(floating)}"
    robot = URDFParser().parse(str(path), floating_base=floating)
    ref = RBDReference(robot)
    h = grid_rbd.register_robot(
        name, str(path), dtype="float64", max_batch_size=BATCH, floating_base=floating,
        enable_mujoco_kernels=False,
        algorithm_list=["inverse_dynamics", "forward_dynamics", "forward_dynamics_gradient",
                        "inverse_dynamics_gradient", "inverse_dynamics_regressor",
                        "forward_dynamics_parameter_gradient"])
    jh = grid_rbd.get_robot(name, backend="jax")
    th = grid_rbd.get_robot(name, backend="torch")
    nv, nb = h.num_vel, h.num_bodies
    assert h.num_joints == nv + (2 if floating else 1)  # one extra coordinate per quaternion

    rng = np.random.default_rng(1206)
    neutral = np.zeros(h.num_joints)
    for joint in descriptor_from_robot(robot)["configuration_layout"]:
        if joint["nq"] != joint["nv"]:
            neutral[joint["q_start"] + joint["nq"] - 1] = 1
    q = np.stack([ref.integrate(neutral, rng.normal(0, 0.6, nv)) for _ in range(BATCH)])
    v, a, u, weight = rng.normal(size=(4, BATCH, nv))
    force = rng.normal(size=(BATCH, nb, 6))
    pars = np.zeros((BATCH, 10 * nb))

    def close(actual, expected):
        np.testing.assert_allclose(np.asarray(actual), expected, rtol=1e-11, atol=1e-9)

    def gpu(x):
        return None if x is None else torch.as_tensor(x, device="cuda")

    tq, tv, ta, tu, tw = [gpu(x) for x in (q, v, a, u, weight)]

    # joint-torque regressor at a sampled acceleration, every surface, several block widths
    Y = np.stack([ref.inverse_dynamics_regressor(q[i], v[i], a[i], gravity=GRAVITY) for i in range(BATCH)])
    for threads in (1, 32, 128):
        h.set_threads_per_block(threads)
        close(h.inverse_dynamics_regressor(q, v, a, gravity=GRAVITY), Y)
    with jax.enable_x64():
        close(jh.inverse_dynamics_regressor(q, v, a, gravity=GRAVITY), Y)
    close(th.inverse_dynamics_regressor(tq, tv, ta, gravity=GRAVITY).cpu().numpy(), Y)

    # the composed kernels, directly
    M = np.stack([np.asarray(ref.crba(q[i])) for i in range(BATCH)])
    close(h.crba(q), M)
    close(h.minv(q), np.linalg.inv(M))
    for load in (force, None):
        rows = [None] * BATCH if load is None else load
        close(h.inverse_dynamics(q, v, a, gravity=GRAVITY, f_ext=load),
              np.stack([np.ravel(ref.inverse_dynamics(q[i], v[i], a[i], gravity=GRAVITY, f_ext=rows[i])[0])
                        for i in range(BATCH)]))
        close(h.forward_dynamics(q, v, u, gravity=GRAVITY, f_ext=load),
              np.stack([np.ravel(ref.forward_dynamics(q[i], v[i], u[i], gravity=GRAVITY, f_ext=rows[i]))
                        for i in range(BATCH)]))
        close(h.inverse_dynamics_gradient(q, v, a, gravity=GRAVITY, f_ext=load),
              np.stack([np.asarray(ref.inverse_dynamics_gradient(q[i], v[i], a[i], gravity=GRAVITY, f_ext=rows[i]))
                        for i in range(BATCH)]))
        close(h.forward_dynamics_gradient(q, v, u, gravity=GRAVITY, f_ext=load),
              np.stack([np.hstack(ref.forward_dynamics_gradient(q[i], v[i], u[i], gravity=GRAVITY, f_ext=rows[i]))
                        for i in range(BATCH)]))

    bias_regressor = np.stack([ref.inverse_dynamics_regressor(q[i], v[i], np.zeros(nv), gravity=GRAVITY)
                               for i in range(BATCH)])
    unloaded = None
    for load in (force, force[0], None):
        rows = [None] * BATCH if load is None else np.broadcast_to(load, force.shape)

        def refs(method):
            return np.stack([getattr(ref, method)(q[i], v[i], u[i], gravity=GRAVITY, f_ext=rows[i])
                             for i in range(BATCH)])

        d = refs("forward_dynamics_parameter_gradient")
        if load is None:
            unloaded = d
        qdd = refs("forward_dynamics")
        bias = np.stack([np.ravel(ref.inverse_dynamics(q[i], v[i], gravity=GRAVITY, f_ext=rows[i])[0])
                         for i in range(BATCH)])
        expected = [d, qdd, bias, np.einsum("bi,bij->bj", weight, d),
                    np.einsum("bi,bij->bj", weight, bias_regressor)]

        with jax.enable_x64():
            kwargs = dict(gravity=GRAVITY, f_ext=load)

            def jfd(p):
                return jh.forward_dynamics_wrt_params(q, v, u, p, **kwargs)

            def jid(p):
                return jh.inverse_dynamics_wrt_params(q, v, p, **kwargs)

            actual = [jh.forward_dynamics_parameter_gradient(q, v, u, **kwargs), jfd(pars), jid(pars),
                      jax.grad(lambda p: jnp.sum(jfd(p) * weight))(pars),
                      jax.grad(lambda p: jnp.sum(jid(p) * weight))(pars)]
            for got, want in zip(actual, expected):
                close(got, want)

        p = gpu(pars).requires_grad_()
        kwargs = dict(gravity=GRAVITY, f_ext=gpu(load))
        fd = th.forward_dynamics_wrt_params(tq, tv, tu, p, **kwargs)
        idb = th.inverse_dynamics_wrt_params(tq, tv, p, **kwargs)
        actual = [th.forward_dynamics_parameter_gradient(tq, tv, tu, **kwargs), fd, idb,
                  torch.autograd.grad((fd * tw).sum(), p)[0], torch.autograd.grad((idb * tw).sum(), p)[0]]
        for got, want in zip(actual, expected):
            close(got.detach().cpu().numpy(), want)
    # the wrench must change the gradient, or the loaded rows prove nothing
    loaded = np.stack([ref.forward_dynamics_parameter_gradient(q[i], v[i], u[i], gravity=GRAVITY, f_ext=force[i])
                       for i in range(BATCH)])
    assert np.max(np.abs(loaded - unloaded)) > 1e-3
