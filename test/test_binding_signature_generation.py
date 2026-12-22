"""A change to a declaration must propagate to each independent registration."""
import ast
from pathlib import Path

import pytest


def test_pybind_named_arguments_repaired_and_missing_registration_rejected():
    from grid_codegen.core_body_gen import CORE_PATH, render_registration_args

    text = CORE_PATH.read_text()
    start = text.index('.def("energy", &R::energy,')
    end = text.index('.def(', start + 1)
    registration = text[start:end]
    altered = registration.replace('py::arg("qd")', 'py::arg("wrong_velocity")', 1)
    assert altered != registration
    assert render_registration_args(text[:start] + altered + text[end:]) == text
    with pytest.raises(ValueError, match="missing pybind registrations.*energy"):
        render_registration_args(text[:start] + text[end:])


@pytest.mark.parametrize("surface,original,wrong", [
    ("torch_inverse_dynamics", "double gravity", "int64_t misplaced"),
    ("grid_rbd_jax_integrator_stamped_impl", "ffi::ResultBuffer<ffi::S32> stamp",
     "ffi::Buffer<GRID_FFI_T> stale"),
])
def test_specialized_native_signature_is_regenerated(surface, original, wrong):
    from grid_codegen.wrapper_body_gen import render_specialized_signatures, template_path

    source = template_path().read_text()
    start = source.index(" " + surface + "(")
    end = source.index(")", start)
    signature = source[start:end]
    assert original in signature
    damaged = source[:start] + signature.replace(original, wrong) + source[end:]
    assert render_specialized_signatures(damaged) == source


def test_mujoco_force_keywords_follow_cabi_inputs():
    from grid_codegen.abi_specs import ABI_SPECS
    from grid_codegen.mujoco_view_gen import DERIVATIVE_KEYS, VALUE_KEYS, view_method

    # Adding force arguments to a MuJoCo view needs a reviewed world-frame
    # conversion in its implementation, even if the ABI already accepts f_ext.
    force_views = {
        "inverse_dynamics", "forward_dynamics", "aba",
        "inverse_dynamics_gradient", "forward_dynamics_gradient",
        "idsva_so", "fdsva_so", "integrator", "integrator_gradient",
        "plant_step", "plant_step_gradient",
    }
    assert {key for key in (*VALUE_KEYS, *DERIVATIVE_KEYS)
            if ABI_SPECS[key].f_ext_mode == "optional"} == force_views
    force_keywords = {"f_ext", "wrench_convention", "point"}
    # Exercise a producer as a negative control without adding it to the view.
    for key in (*VALUE_KEYS, *DERIVATIVE_KEYS, "f_ext_contact"):
        inputs = {name for name, _ in ABI_SPECS[key].inputs}
        expected = force_keywords if "f_ext" in inputs else set()
        method = ast.parse(view_method(key, "test").lstrip()).body[0]
        declared = {arg.arg for arg in method.args.kwonlyargs}
        forwarded = {kw.arg for kw in method.body[-1].value.keywords}
        assert declared & force_keywords == expected, key
        assert forwarded & force_keywords == expected, key


def test_mujoco_forward_restores_force_and_preserves_convention():
    from grid_codegen.mujoco_view_gen import VIEW_PATH, render

    text = VIEW_PATH.read_text()
    start = text.index("return self._h.inverse_dynamics(")
    end = text.index("\n", start)
    damaged = text[:start] + text[start:end].replace("f_ext=f_ext", "f_ext=None") + text[end:]
    assert damaged != text
    assert render(damaged) == text


@pytest.mark.parametrize("mode,expected", [
    (0, "idsva_so_body_frame<T, KIND, MUJOCO_OUTPUT, RESOURCE_TIER>(hd_data,"),
    (1, "idsva_so_body_frame_kernel_single_timing<T, RESOURCE_TIER><<<"),
    (2, "idsva_so_body_frame_compute_only<T, KIND, MUJOCO_OUTPUT, RESOURCE_TIER>(hd_data,"),
])
def test_idsva_host_dispatches_in_all_modes(mode, expected):
    from grid_codegen import GRiDCodeGenerator
    from grid_codegen.algorithms._idsva_so import gen_idsva_so_dispatcher_host
    from URDFParser import URDFParser

    root = Path(__file__).resolve().parents[1]
    model = root / "external/RBDReference/robot_assets/signed_axis_arm.urdf"
    emitter = GRiDCodeGenerator(URDFParser().parse(str(model), floating_base=False))
    gen_idsva_so_dispatcher_host(emitter, mode)
    assert expected in emitter.code_str


def test_native_loader_and_pointer_type_follow_registered_operator():
    from grid_codegen.core_body_gen import CORE_PATH, render_native_registrations

    source = CORE_PATH.read_text()
    wrong = source.replace('require_sym("grid_rbd_forward_dynamics")',
                           'opt_sym("grid_rbd_inverse_dynamics")', 1)
    assert wrong != source
    assert render_native_registrations(wrong) == source
    wrong_type = source.replace("using fn_dyn_t         = int (*)(long long,",
                                "using fn_dyn_t         = int (*)(int,", 1)
    assert wrong_type != source
    assert render_native_registrations(wrong_type) == source
