"""Tests for the thread-safe ``handle.mujoco`` view + the per-call output
convention override (no compiled .so needed — a bare handle exercises the
convention-resolution + forwarding logic directly).

The design contract: ``handle.mujoco.<method>(...)`` applies the mjx convention
PER CALL by forwarding an explicit ``_convention="mujoco"``; it never mutates the
handle's shared ``output_convention``, so concurrent pinocchio- and mujoco-mode
calls on the same handle cannot clobber each other.
"""
import threading

import pytest

from grid_rbd._handle import RobotHandle, _MujocoView


def _bare_handle(floating=True, convention="pinocchio"):
    h = RobotHandle.__new__(RobotHandle)
    h._meta = {"floating_base": floating}
    h._output_convention = convention
    return h


def test_per_call_override_does_not_mutate_shared_state():
    h = _bare_handle(floating=True, convention="pinocchio")
    assert h._mjx_active() is False                  # handle default = pinocchio
    assert h._mjx_active("mujoco") is True            # explicit per-call override
    assert h._output_convention == "pinocchio"        # override did NOT mutate the handle


def test_fixed_base_override_is_noop():
    h = _bare_handle(floating=False, convention="pinocchio")
    assert h._mjx_active("mujoco") is False            # no free-flyer ⇒ mjx is a no-op


def test_resolve_convention_validates():
    h = _bare_handle()
    assert h._resolve_convention() == "pinocchio"
    assert h._resolve_convention("mujoco") == "mujoco"
    with pytest.raises(ValueError):
        h._resolve_convention("bogus")


def test_mujoco_view_is_cached_and_exposes_value_methods():
    h = _bare_handle()
    v = h.mujoco
    assert isinstance(v, _MujocoView)
    assert h.mujoco is v                              # cached
    for m in ("inverse_dynamics", "forward_dynamics", "aba", "crba", "minv"):
        assert hasattr(v, m)
    # A4 roster unification (2026-09-09): the derivative / second-order / integrator
    # surface IS on the view too (MujocoDerivativeViewMixin), method-for-method with
    # the jax/torch views. They need a .so built with those algorithms to CALL, but
    # they are always present as attributes.
    for m in ("inverse_dynamics_gradient", "forward_dynamics_gradient", "idsva_so",
              "fdsva_so", "integrator", "integrator_gradient", "plant_step"):
        assert hasattr(v, m), m


def test_view_forwards_mujoco_convention():
    h = _bare_handle()
    seen = {}

    def fake_id(q, qd, qdd=None, *, gravity=-9.81, f_ext=None, wrench_convention=None, point=None, _convention=None):
        seen["conv"] = _convention
        seen["wrench"] = wrench_convention
        seen["point"] = point
        return "tau"

    h.inverse_dynamics = fake_id
    assert h.mujoco.inverse_dynamics(1, 2, 3) == "tau"
    assert seen["conv"] == "mujoco"
    # The view's external force is MuJoCo's xfrc_applied unless the caller selects the link layout.
    assert seen["wrench"] == "mujoco_world_com"
    h.mujoco.inverse_dynamics(1, 2, 3, wrench_convention="grid_link_origin")
    assert seen["wrench"] == "grid_link_origin"
    # The application point of a world-fixed load is forwarded; the default is the baked one.
    assert seen["point"] is None
    h.mujoco.inverse_dynamics(1, 2, 3, point="p")
    assert seen["point"] == "p"
    assert h._output_convention == "pinocchio"        # view never mutates the handle


def test_concurrent_pin_and_mujoco_calls_do_not_clobber():
    """A pinocchio-mode call and a mujoco-view call running concurrently on the same
    handle each observe their own convention (the override is per-call, not shared)."""
    h = _bare_handle(floating=True, convention="pinocchio")
    results = {}
    barrier = threading.Barrier(2)

    def record(tag, _convention):
        # both threads resolve at the same time; per-call override must be independent
        barrier.wait()
        results[tag] = h._mjx_active(_convention)

    t_pin = threading.Thread(target=record, args=("pin", None))
    t_mjx = threading.Thread(target=record, args=("mjx", "mujoco"))
    t_pin.start(); t_mjx.start(); t_pin.join(); t_mjx.join()
    assert results == {"pin": False, "mjx": True}
    assert h._output_convention == "pinocchio"


def test_every_forwarded_keyword_is_accepted_by_every_handle():
    """The view is shared by the numpy, jax and torch handles. A keyword it forwards
    must be a parameter of the same method on all three, and a method that takes an
    external force on the handle must take it on the view."""
    import inspect
    from grid_rbd import _surface_common
    from grid_rbd.jax import JaxRobotHandle
    from grid_rbd.torch import TorchRobotHandle

    checked = 0
    for cls in (_surface_common.MujocoViewBase, _surface_common.MujocoDerivativeViewMixin):
        for name, method in vars(cls).items():
            if name.startswith("_") or not inspect.isfunction(method):
                continue
            keywords = {p.name for p in inspect.signature(method).parameters.values()
                        if p.kind is inspect.Parameter.KEYWORD_ONLY}
            # a force may also be the positional operand of a view method (the adapters)
            named = set(inspect.signature(method).parameters)
            for handle in (RobotHandle, JaxRobotHandle, TorchRobotHandle):
                target = getattr(handle, name, None)
                if target is None:
                    continue
                accepted = set(inspect.signature(target).parameters)
                assert keywords <= accepted, (handle.__name__, name, keywords - accepted)
                for forced in ("f_ext", "wrench_convention", "point"):
                    assert (forced in accepted) == (forced in named), (handle.__name__, name, forced)
                checked += 1
    assert checked > 30


def _ball_descriptor():
    """The model descriptor of the fixed arm with a ball joint (nq 6, nv 5)."""
    import contextlib
    import io
    from pathlib import Path
    from URDFParser import URDFParser
    from grid_codegen.model_descriptor import descriptor_from_robot
    path = Path(__file__).resolve().parents[2] / "external/URDFParser/tests/fixtures/mixed_spherical_arm.urdf"
    with contextlib.redirect_stdout(io.StringIO()):
        return descriptor_from_robot(URDFParser().parse(str(path)))


def _recording_handle(descriptor, convention="pinocchio"):
    """A handle-shaped object over the shared mixin whose methods return what they were given."""
    import numpy as np
    from grid_rbd._surface_common import ConventionMixin

    class Recorder(ConventionMixin):
        num_joints, num_vel = descriptor["nq"], descriptor["nv"]
        floating_base = descriptor["floating_base"]
        model_descriptor = descriptor

        def __init__(self):
            self._output_convention = convention

        def value(self, q, *, _convention=None):
            return q

        def integrator(self, q, qd, *, _convention=None):
            return np.concatenate((np.asarray(q), np.asarray(qd)), axis=-1)

        def plant_step(self, x, *, _convention=None):
            return x

        def loaded(self, q, *, wrench_convention=None):
            return q

        def composed(self, q, *, _convention=None):
            # a method that calls another public method with the configuration it holds
            return self.value(q, _convention="mujoco")

        def quadratic_state_cost(self, x, x_des, Q, *, _convention=None):
            return x

        def standard_only(self, q):
            return q

    return Recorder()


def test_ball_quaternions_cross_the_boundary_in_mujoco_order():
    """Under the MuJoCo convention a fixed base with a ball joint reads wxyz and
    returns states in wxyz; the layout comes from the model descriptor."""
    import numpy as np
    from grid_rbd.conventions import q_from_mujoco, q_to_mujoco

    descriptor = _ball_descriptor()
    assert not descriptor["floating_base"]
    nq, nv = descriptor["nq"], descriptor["nv"]
    grid_q = np.arange(10.0, 10.0 + nq)
    qpos = q_to_mujoco(grid_q, descriptor=descriptor)
    assert not np.array_equal(qpos, grid_q)
    np.testing.assert_array_equal(q_from_mujoco(qpos, descriptor=descriptor), grid_q)
    qd = np.arange(nv, dtype=float)
    h = _recording_handle(descriptor)

    # the body of a method sees GRiD's order; a single row and a batch alike
    np.testing.assert_array_equal(h.value(qpos, _convention="mujoco"), grid_q)
    np.testing.assert_array_equal(h.value(q=qpos, _convention="mujoco"), grid_q)
    np.testing.assert_array_equal(h.value(np.stack((qpos, qpos)), _convention="mujoco"), np.stack((grid_q, grid_q)))
    np.testing.assert_array_equal(h.value(list(qpos), _convention="mujoco"), grid_q)
    # a returned state goes back to MuJoCo's order; the velocity part is untouched
    np.testing.assert_array_equal(h.integrator(qpos, qd, _convention="mujoco"), np.concatenate((qpos, qd)))
    state = np.concatenate((qpos, qd))
    np.testing.assert_array_equal(h.plant_step(state, _convention="mujoco"), state)
    # converted once, at the public boundary
    np.testing.assert_array_equal(h.composed(qpos, _convention="mujoco"), grid_q)
    # a coordinate-wise cost keeps the caller's order; a method without a convention is standard
    np.testing.assert_array_equal(h.quadratic_state_cost(state, state, state, _convention="mujoco"), state)
    np.testing.assert_array_equal(h.standard_only(qpos), qpos)
    # the standard convention is untouched, object identity included
    assert h.value(grid_q) is grid_q and h.loaded(grid_q) is grid_q
    assert h.integrator(grid_q, qd)[:nq].tolist() == grid_q.tolist()
    # the handle default selects the same boundary, also for a method that only takes the force selector
    m = _recording_handle(descriptor, convention="mujoco")
    np.testing.assert_array_equal(m.value(qpos), grid_q)
    np.testing.assert_array_equal(m.loaded(qpos), grid_q)
    np.testing.assert_array_equal(m.value(grid_q, _convention="pinocchio"), grid_q)


def test_scalar_fixed_base_takes_the_unwrapped_path():
    """Control: without a ball joint the MuJoCo convention hands the caller's own
    object to the method on a fixed base, and never reads the descriptor."""
    import numpy as np
    descriptor = dict(_ball_descriptor())
    h = _recording_handle(descriptor, convention="mujoco")
    type(h).num_joints = type(h).num_vel = 5          # scalar joints only
    type(h).model_descriptor = property(lambda self: (_ for _ in ()).throw(AssertionError("descriptor read")))
    q = np.arange(5.0)
    assert h.value(q) is q and h.value(q, _convention="mujoco") is q
    assert h._mujoco_ball_orders() is None


def test_every_convention_aware_method_has_the_boundary_on_every_handle():
    """One rule on the numpy, jax and torch handles: a public method whose first
    argument is q or x and that takes _convention or wrench_convention converts
    at the boundary. The coordinate-wise state cost is the one exception."""
    import inspect
    from grid_rbd.jax import JaxRobotHandle
    from grid_rbd.torch import TorchRobotHandle

    rosters = {}
    for handle in (RobotHandle, JaxRobotHandle, TorchRobotHandle):
        roster = set()
        for name, method in inspect.getmembers(handle, inspect.isfunction):
            if name.startswith("_"):
                continue
            parameters = list(inspect.signature(method).parameters)
            aware = (len(parameters) > 1 and parameters[1] in ("q", "x")
                     and bool({"_convention", "wrench_convention"} & set(parameters)))
            marked = getattr(method, "_mujoco_boundary", None)
            if name == "quadratic_state_cost":
                assert marked is None
                continue
            assert (marked is not None) == aware, (handle.__name__, name)
            if aware:
                assert marked == parameters[1], (handle.__name__, name)
                roster.add(name)
        rosters[handle.__name__] = roster
    assert len(rosters["RobotHandle"]) > 40
    for name in ("inverse_dynamics", "rnea", "fd", "integrator", "plant_step", "plant_step_hessian",
                 "end_effector_pose", "xfrc_to_link_wrench", "nonlinear_effects", "frame_jacobian"):
        assert name in rosters["RobotHandle"], name
    # the framework handles carry the same boundary on every method they share with numpy
    shared = rosters["JaxRobotHandle"] & rosters["TorchRobotHandle"]
    assert rosters["JaxRobotHandle"] == rosters["TorchRobotHandle"]
    assert {"inverse_dynamics", "integrator", "plant_step", "xfrc_to_link_wrench"} <= shared
