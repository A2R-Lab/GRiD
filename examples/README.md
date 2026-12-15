# GRiD examples

Everything here runs, and a test lane runs it: `test/python_wrappers/test_examples_gallery.py` and
`test_examples_gallery_new.py` for the scripts, the notebook lane for the notebooks, and
`test/test_examples_inventory.py` to check that no file is left out.

The examples follow the two ways into GRiD that the [site](https://a2r-lab.org/GRiD/)
presents: the Python package (`pip install grid-rbd`, then call the compiled
kernels from NumPy, JAX or PyTorch) and the generated CUDA header (`grid.cuh`,
included in your own kernels).

| Directory | Use it to |
|---|---|
| [`preview_go2.py`](preview_go2.py) | inspect the packaged go2 geometry on CPU with no compiler |
| [`first_result_iiwa14.py`](first_result_iiwa14.py), [`first_result_go2.py`](first_result_go2.py) | get a first number: forward dynamics on a model shipped in the wheel, fixed and floating base, in twenty lines |
| [`notebooks/`](notebooks/) | learn the Python package in order. Start here. |
| [`python/`](python/) | see one task per script: tools, runtime parameters, identification, named targets, CUDA graphs, inverse kinematics |
| [`codegen/`](codegen/) | generate `grid.cuh` for your own CUDA project |
| [`cuda/`](cuda/) | write a CUDA kernel against the generated header |

## `notebooks/`: the start-here track

Eight short notebooks, each on one idea and each ending on a check a reader
recognises as physics. They use the iiwa14 and go2 models shipped in the
wheel: one build of the iiwa14 for seven of them and one of the go2 with
its contact frames for notebook 06. See
[`notebooks/README.md`](notebooks/README.md) for the list and the setup.

## `python/`: one task per script

| Script | Shows |
|---|---|
| [`named_ee_targets.py`](python/named_ee_targets.py) | an end-effector frame chosen by joint name, per call and at build time |
| [`tool_payload.py`](python/tool_payload.py) | a payload welded at runtime, its tip frame, and a wrench applied at the tip |
| [`runtime_params.py`](python/runtime_params.py) | link inertias and joint origins changed without a recompile |
| [`system_identification.py`](python/system_identification.py) | inertial parameters fitted from torque data and installed in the model |
| [`armature_identification.py`](python/armature_identification.py) | rotor armature recovered from torque data, with the guards a fit needs (advanced) |
| [`torch_cuda_graphs.py`](python/torch_cuda_graphs.py) | PyTorch tensors on the GPU, autograd, and CUDA graph replay |
| [`ik_gradient_descent.py`](python/ik_gradient_descent.py) | inverse kinematics by `jax.grad` through `end_effector_pose`; the site has a page on it |
| [`mujoco_convention.py`](python/mujoco_convention.py) | the MuJoCo view of a floating robot: `wxyz` states, `xfrc_applied` loads, and the standard call that matches it |
| [`joint_dynamics_and_armature.py`](python/joint_dynamics_and_armature.py) | joint damping, friction and rotor armature changed at runtime |
| [`mimic_and_ball_joints.py`](python/mimic_and_ball_joints.py) | a mimic coupling and a ball joint, loaded from URDF text |
| [`performance_knobs.py`](python/performance_knobs.py) | capabilities, threads per block, pinned output buffers and a second context |
| [`go2_self_clearance.py`](python/go2_self_clearance.py) and `.cu` | a native CUDA consumer built from Python; the files the go2 quickstart on the site downloads |

Run any of them with no arguments. Each needs a CUDA GPU, `nvcc` on `PATH` and
`grid-rbd` (with the `jax` or `torch` extra where the name says so). The
agent-facing tour of the Python API is
[`../docs/AGENT_INTEGRATION_GUIDE.md`](../docs/AGENT_INTEGRATION_GUIDE.md).

## `codegen/`: generate `grid.cuh`

[`codegen/README.md`](codegen/README.md) is a table of `grid-generate`
commands, one per kind of header, and a test runs each of them. One script
remains for the option the command line does not express, a baked batch of
position targets.

## `cuda/`: your own kernel against the header

Hand-written CUDA that includes a generated `grid.cuh` and calls the `grid::`
functions: the `_device` and `_inner` surfaces, a batched launch, and a
second-order host function. `cuda/build_and_validate.sh` generates, compiles,
runs and compares with the reference. `cuda/fused_control_step/` fuses a whole
computed-torque control step into one kernel around
`grid::inverse_dynamics_device`. See [`cuda/README.md`](cuda/README.md);
notebook [`08_inline_cuda`](notebooks/08_inline_cuda.ipynb) is the same
walkthrough run inline.

Benchmark workloads live in `test/benchmarks/` and debugging printers in
`tools/`, not here.
