"""CPU referee for the release CUDA host-call bridge (test/benchmarks/release/kernel_bridge.cu).

test/test_runner_registration.py covers only test/cuda_equivalents/cuda_*_runner.cu;
this applies the same rule to the bridge: streams-only init plus per-algorithm
`init_grid_kernel_attr_<algo>_checked` registration of every operation it can
launch, never the aggregate `grid::init_grid<T>()`, and an operation table that
agrees with grid_adapter.KERNEL_OPS."""
from __future__ import annotations
import re
from pathlib import Path

from test.benchmarks.release.grid_adapter import KERNEL_OPS

BRIDGE = Path(__file__).resolve().parent / "release" / "kernel_bridge.cu"
# operation -> the registration twins its host launcher dispatches to
REGISTRATIONS = {op: {op} for op in KERNEL_OPS}
REGISTRATIONS["idsva_so"] = {"idsva_so_body_frame", "idsva_so_world_frame"}
OP_NAMES = {"inverse_dynamics": "OP_ID", "inverse_dynamics_gradient": "OP_ID_GRAD", "idsva_so": "OP_IDSVA_SO",
            "minv": "OP_MINV", "forward_dynamics": "OP_FD", "forward_dynamics_gradient": "OP_FD_GRAD",
            "fdsva_so": "OP_FDSVA_SO", "end_effector_pose": "OP_EE_POSE", "crba": "OP_CRBA",
            "nonlinear_effects": "OP_NLE", "generalized_gravity": "OP_GRAVITY", "ccrba": "OP_CCRBA",
            "coriolis_matrix": "OP_CORIOLIS", "end_effector_pose_gradient": "OP_EE_GRAD",
            "end_effector_pose_hessian": "OP_EE_HESS"}


def _code():
    return "\n".join(line for line in BRIDGE.read_text().splitlines() if not line.lstrip().startswith("//"))


def test_bridge_uses_streams_only_init_and_per_algorithm_registration():
    text = _code()
    assert "grid::init_grid<T>()" not in text, "aggregate registration is back"
    assert "grid::init_grid_streams_checked<T>" in text
    assert "grid::init_gridData_checked<T, GRID_KERNEL_MAX_BATCH>" in text
    assert "grid::close_grid_checked<T>" in text
    registered = set(re.findall(r"init_grid_kernel_attr_([a-z_0-9]+)_checked<T>\(", text))
    assert registered == set().union(*REGISTRATIONS.values()), registered
    from grid_codegen import kernel_attrs
    shorts = {entry[1] for entry in kernel_attrs.KERNEL_ATTR_MANIFEST}
    assert registered <= shorts, registered - shorts


def test_bridge_operation_codes_match_the_adapter_table():
    text = _code()
    codes = dict(re.findall(r"\b(OP_[A-Z_]+) = (\d+)", text))
    assert {OP_NAMES[op]: str(i) for op, i in KERNEL_OPS.items()} == codes
    for op, name in OP_NAMES.items():
        # every operation has a registration case, a with-memory launch, a compute-only launch and both output buffers
        assert len(re.findall(rf"case {name}:", text)) >= 6, (op, len(re.findall(rf"case {name}:", text)))
    assert "h_end_effector_pose_gradient" in text and "d_end_effector_pose_gradient" in text
    assert "KB_CAT(GRID_RBD_EE_POSE_GRADIENT_FN, _compute_only)" in text
    assert 'grid_kernel_create(int op)' in text


def test_registered_bridge_profiles_only_its_own_arena(monkeypatch, tmp_path):
    """Querying RobotHandle.device_profile would allocate a second full arena."""
    from types import SimpleNamespace
    import grid_rbd
    from test.benchmarks.release.grid_adapter import GridAdapter

    class Handle:
        meta = {}
        threads_per_block = -1
        forward_dynamics = None
        probes = 0

        @property
        def device_profile(self):
            self.probes += 1
            return {'workspace_slots': 3, 'arena_bytes': 7}

    handle = Handle()
    monkeypatch.setattr(grid_rbd, 'register_robot', lambda *a, **kw: handle)
    closed = []
    bridge = SimpleNamespace(grid_kernel_create=lambda op: 17, grid_kernel_close=closed.append,
                             grid_kernel_num_joints=lambda: 36, grid_kernel_num_vel=lambda: 35,
                             grid_kernel_workspace_slots=lambda ctx: 11599,
                             grid_kernel_arena_bytes=lambda ctx: 29145672448)
    monkeypatch.setattr(GridAdapter, 'kernel_library', lambda self: bridge)
    f = SimpleNamespace(spec=SimpleNamespace(robot_id='g1'), urdf='g1.urdf',
                        base='floating', nq=36, nv=35)
    adapter = GridAdapter('grid_cuda', 'forward_dynamics', f, 16384, tmp_path)
    assert handle.probes == 0
    assert adapter.metadata['workspace_slots'] == 11599
    assert adapter.metadata['arena_bytes'] == 29145672448
    adapter.close()
    assert closed == [17]
    other = GridAdapter('grid_numpy', 'forward_dynamics', f, 16384, tmp_path)
    assert handle.probes == 1 and other.metadata['workspace_slots'] == 3
