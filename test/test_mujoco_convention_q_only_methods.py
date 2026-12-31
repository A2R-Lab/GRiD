"""``fk_batched``, ``tool_fext`` and ``contact_fext`` read ``q`` in the handle's convention.

Under ``output_convention="mujoco"`` on a floating base these three handed a
MuJoCo configuration (``wxyz``) to the kernel, which reads ``xyzw``. They now
convert it as every other method does. The proof here is exact: with the
convention active, the native call receives, bit for bit, the configuration
that ``grid_rbd.conventions.q_from_mujoco`` gives, so the result is the one of
the standard call on the converted input. On a fixed base the convention
changes nothing.

CPU only: real handle classes, metadata from real generation, a stand-in native
runner that records the ``q`` it is given.
test/python_wrappers/test_mujoco_convention_coverage.py runs compiled kernels.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import grid_rbd
from grid_rbd import conventions
from grid_rbd._compile import generate_grid_cuh

BATCH = 3
CONVERTED = ["fk_batched", "tool_fext", "contact_fext"]
ROBOTS = {"go2": True, "iiwa14": False}        # model -> floating base


@pytest.fixture(scope="module")
def metadata(tmp_path_factory):
    out = {}
    for model, floating in ROBOTS.items():
        meta = generate_grid_cuh(Path(grid_rbd.example_urdf(model)),
                                 {"floating_base": floating, "cuda_arch": 120, "algorithm_list": ["end_effector_pose"]},
                                 tmp_path_factory.mktemp(model) / "grid.cuh")
        moving = [name for name in meta["joint_names"] if name and "floating" not in name]
        out[model] = dict(meta, contact_frames=[{"name": moving[-1], "jid": len(meta["joint_names"]) - 1, "offset": [0, 0, 0]}],
                          _tool_joint=moving[-1])
    return out


def _numpy_handle(meta, dtype, convention="pinocchio"):
    seen = []

    def native(q, *rest):
        seen.append(np.array(q, copy=True))
        width = 6 * meta["num_bodies"]                    # the shape of load rows; a pose would do with any
        return (0.01 * np.arange(q.shape[0] * width).reshape(q.shape[0], width) + 1.0).astype(q.dtype)

    def to_link(q, rows):
        # Stands in for the conversion kernel with every link aligned with the world
        # and its centre of mass at the origin: [force; torque] -> [angular; linear].
        return np.ascontiguousarray(rows.reshape(len(rows), -1, 6)[:, :, [3, 4, 5, 0, 1, 2]].reshape(len(rows), -1))

    handle = object.__new__(grid_rbd.RobotHandle)
    handle._meta, handle._dt, handle._output_convention = meta, dtype, convention
    handle._runner = SimpleNamespace(
        **{key: meta[key] for key in ("num_joints", "num_vel", "num_ees", "num_bodies")},
        ctx_id=lambda: 1, ctx_version=lambda ctx: 0,
        fk_batched=native, tool_fext=native, contact_fext=native, has_tool_fext=True, has_contact_fext=True,
        has_inverse_dynamics_mujoco=True, has_xfrc_to_link_wrench=True, xfrc_to_link_wrench=to_link)
    return handle, seen


def _in_the_convention(standard, method, q, rows):
    """What the MuJoCo-convention call returns for the standard result ``rows``: a
    pose as it is; load rows as MuJoCo ``xfrc_applied`` rows of the same load."""
    if method == "fk_batched":
        return rows
    return standard.link_wrench_to_xfrc(q, rows).reshape(len(q), -1)


def _framework_handle(backend, base):
    pytest.importorskip(backend, reason=f"{backend} not installed")
    if backend == "jax":
        from grid_rbd.jax import JaxRobotHandle as handle_class
    else:
        from grid_rbd.torch import TorchRobotHandle as handle_class
    handle = object.__new__(handle_class)
    handle._base, handle._output_convention = base, "pinocchio"
    return handle


def _call(handle, method, q, meta, **options):
    if method == "fk_batched":
        return handle.fk_batched(q, **options)
    if method == "tool_fext":
        return handle.tool_fext(q, np.zeros((len(q), 6), q.dtype), joint=meta["_tool_joint"], offset=[0, 0, 0.1], **options)
    return handle.contact_fext(q, np.zeros((len(q), 6), q.dtype), **options)


def _states(meta, dtype):
    """One batch of configurations in both conventions."""
    descriptor = meta["model_descriptor"]
    rng = np.random.default_rng(7)
    q = rng.standard_normal((BATCH, meta["num_joints"]))
    if meta["floating_base"]:
        q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
    q = q.astype(dtype)
    qpos = np.stack([conventions.q_to_mujoco(row, descriptor=descriptor) for row in q]).astype(dtype)
    back = np.stack([conventions.q_from_mujoco(row, descriptor=descriptor) for row in qpos]).astype(dtype)
    assert np.array_equal(back, q)                       # the two public helpers are exact inverses
    return q, qpos


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("method", CONVERTED)
def test_floating_base_the_kernel_gets_the_converted_configuration(metadata, method, dtype):
    meta = metadata["go2"]
    q, qpos = _states(meta, dtype)
    assert not np.array_equal(q, qpos)

    standard, seen_standard = _numpy_handle(meta, dtype)
    reference = _call(standard, method, q, meta)
    # The convention set on the handle, and the per-call override on a standard handle.
    for handle, options in ((_numpy_handle(meta, dtype, "mujoco"), {}), (_numpy_handle(meta, dtype), {"_convention": "mujoco"})):
        (handle, seen) = handle
        result = _call(handle, method, qpos, meta, **options)
        assert len(seen) == 1 and seen[0].dtype == dtype
        assert np.array_equal(seen[0], seen_standard[0]) and np.array_equal(seen[0], q)
        expected = _in_the_convention(standard, method, q, reference)
        assert result.shape == reference.shape and np.array_equal(result, expected)
        assert method == "fk_batched" or not np.array_equal(result, reference)   # another layout, not the same rows
    # The override the other way: a handle whose default is MuJoCo, called in the standard convention.
    handle, seen = _numpy_handle(meta, dtype, "mujoco")
    assert np.array_equal(_call(handle, method, q, meta, _convention="pinocchio"), reference)
    assert np.array_equal(seen[0], q)
    # And the standard handle is untouched.
    assert np.array_equal(seen_standard[0], q)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("method", CONVERTED)
def test_fixed_base_the_convention_changes_nothing(metadata, method, dtype):
    meta = metadata["iiwa14"]
    q, qpos = _states(meta, dtype)
    assert np.array_equal(q, qpos)
    for convention in ("pinocchio", "mujoco"):
        handle, seen = _numpy_handle(meta, dtype, convention)
        _call(handle, method, q, meta)
        _call(handle, method, q, meta, _convention="mujoco")
        assert all(np.array_equal(given, q) for given in seen) and len(seen) == 2


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("method", [m for m in CONVERTED if m != "fk_batched"])
def test_framework_handle_passes_its_own_convention_down(metadata, method, backend):
    meta = metadata["go2"]
    q, qpos = _states(meta, np.float32)
    base, seen = _numpy_handle(meta, np.float32)          # the NumPy handle underneath stays standard
    handle = _framework_handle(backend, base)
    handle.output_convention = "mujoco"                   # the framework handle's own setting
    _call(handle, method, qpos, meta)
    handle.output_convention = "pinocchio"
    _call(handle, method, qpos, meta, _convention="mujoco")
    _call(handle, method, q, meta)
    assert len(seen) == 3 and all(np.array_equal(given, q) for given in seen)


@pytest.mark.parametrize("floating", [False, True])
@pytest.mark.parametrize("method", ["tool_fext", "contact_fext"])
def test_ball_joint_quaternion_is_reordered_on_a_fixed_base_too(tmp_path, method, floating):
    """Under the MuJoCo convention the quaternion of a ball joint is ``wxyz`` on any
    base. The three methods are under the boundary that reorders it only because
    they take ``_convention``: left out of it they would read ``wxyz`` as ``xyzw``."""
    # The installed parser does not ship its test data.
    parser = Path(__file__).resolve().parents[1] / "external" / "URDFParser"
    urdf = parser / "tests" / "fixtures" / "mixed_spherical_arm.urdf"
    meta = generate_grid_cuh(urdf, {"floating_base": floating, "cuda_arch": 120, "algorithm_list": ["inverse_dynamics"]},
                             tmp_path / "grid.cuh")
    moving = [name for name in meta["joint_names"] if name and "floating" not in name]
    meta = dict(meta, contact_frames=[{"name": moving[-1], "jid": len(meta["joint_names"]) - 1, "offset": [0, 0, 0]}],
                _tool_joint=moving[-1])
    descriptor = meta["model_descriptor"]
    rng = np.random.default_rng(3)
    q = rng.standard_normal((BATCH, meta["num_joints"]))
    for joint in descriptor["joints"]:
        if joint["local_nq"] == 4:
            block = slice(joint["q_start"], joint["q_start"] + 4)
            q[:, block] /= np.linalg.norm(q[:, block], axis=1, keepdims=True)
    if floating:
        q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
    q = q.astype(np.float32)
    qpos = np.stack([conventions.q_to_mujoco(row, descriptor=descriptor) for row in q]).astype(np.float32)
    assert not np.array_equal(q, qpos)
    for handle, options in ((_numpy_handle(meta, np.float32, "mujoco"), {}), (_numpy_handle(meta, np.float32), {"_convention": "mujoco"})):
        handle, seen = handle
        _call(handle, method, qpos, meta, **options)
        assert np.array_equal(seen[0], q)
    for backend in ("jax", "torch"):
        base, seen = _numpy_handle(meta, np.float32)
        framework = _framework_handle(backend, base)
        framework.output_convention = "mujoco"
        _call(framework, method, qpos, meta)
        assert np.array_equal(seen[0], q), backend


def _documentation():
    """(where, method, docstring) of the two load methods on every class that defines them."""
    from grid_rbd import _handle, _surface_common
    for owner in (_handle.RobotHandle, _surface_common.BaseDelegateMixin, _surface_common.MujocoDerivativeViewMixin):
        for method in ("tool_fext", "contact_fext"):
            yield owner.__name__, method, " ".join(getattr(owner, method).__doc__.split())


def test_the_documentation_states_the_layout_for_both_conventions_and_the_limit_of_the_rows():
    for owner, method, text in _documentation():
        assert "joint-local" not in text, (owner, method)            # true in the standard convention only
        assert "xfrc_applied" in text, (owner, method)
        assert owner.startswith("Mujoco") or "link-frame" in text, (owner, method)
        assert ("for this ``q`` only" in text or "this ``qpos`` only" in text) and "gradient in ``q" in text, (owner, method)
    from grid_rbd.jax import JaxRobotHandle
    from grid_rbd.torch import TorchRobotHandle
    for method in ("tool_fext", "contact_fext"):                     # one delegate, so one text
        assert getattr(JaxRobotHandle, method).__doc__ == getattr(TorchRobotHandle, method).__doc__


@pytest.mark.parametrize("method", ["link_wrench_to_xfrc", "tool_fext", "contact_fext"])
def test_model_change_during_wrench_conversion(metadata, method):
    meta = metadata["iiwa14"]
    h, _ = _numpy_handle(meta, np.float32, "mujoco")
    q = np.zeros((1, meta["num_joints"]), np.float32)
    runner = h._runner
    version = calls = 0
    runner.ctx_version = lambda ctx: version

    def instrument(fn):
        def call(*args):
            nonlocal calls, version
            result = fn(*args)
            calls += 1
            if calls == change_at:
                version += 1
            return result
        return call

    for name in ("xfrc_to_link_wrench", "contact_fext", "tool_fext"):
        setattr(runner, name, instrument(getattr(runner, name)))
    direct = method == "link_wrench_to_xfrc"
    for change_at in range(1, 4 if direct else 5):
        calls = 0
        with pytest.raises(RuntimeError, match="model changed"):
            if direct:
                h.link_wrench_to_xfrc(q, np.ones((1, 6 * h.num_bodies)))
            else:
                _call(h, method, q, meta)
