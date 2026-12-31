# GRiD examples

**Run these first**, in this order:

1. [`preview_go2.py`](preview_go2.py) checks the installation on the CPU.
2. [`first_result_iiwa14.py`](first_result_iiwa14.py) compiles a robot and checks
   its forward dynamics on the GPU. `nvcc` and an NVIDIA GPU are needed from here on.
   The [quick start](https://a2r-lab.org/GRiD/docs/user_guide/getting_started/first_result.html)
   explains both.
3. [Notebook 01](notebooks/01_quickstart_iiwa14.ipynb) and the notebooks after it
   teach the Python package.

To write your own CUDA instead, continue from step 2 with [`codegen/`](codegen/) and
[`cuda/`](cuda/).

Every GPU example ends on its own check, so an exit without an error means that its
numbers hold. The first load of a robot compiles its kernels; later loads use the
cache.

The **Needs** column: *CPU* needs neither a GPU nor a compiler. *GPU* needs an
NVIDIA GPU, `nvcc` and a host C++ compiler. *JAX* and *PyTorch* need
`grid-rbd[jax]` or `grid-rbd[torch]` and a CUDA build of the framework.
*Checkout* uses other files of this repository. Everything else needs only
the file itself and `pip install grid-rbd`, from any directory.

## Start here

| Example | Teaches | Needs |
|---|---|---|
| [`preview_go2.py`](preview_go2.py) | reading a packaged robot model and its collision spheres | CPU |
| [`first_result_iiwa14.py`](first_result_iiwa14.py) | load, inverse and forward dynamics, and the equations of motion as a check, on a fixed-base arm | GPU |
| [`first_result_go2.py`](first_result_go2.py) | the same on a floating base, where `q` holds a quaternion | GPU |

## `notebooks/`: the Python package in order

Setup and headless runs are in [`notebooks/README.md`](notebooks/README.md). All need Jupyter.

| Notebook | Teaches | Needs |
|---|---|---|
| [`01_quickstart_iiwa14`](notebooks/01_quickstart_iiwa14.ipynb) | forward and inverse dynamics, the mass matrix, gravity, Coriolis and energy terms, external forces | GPU |
| [`02_kinematics`](notebooks/02_kinematics.ipynb) | end-effector pose and Jacobian; the Jacobian and velocity of any joint frame in three reference frames | GPU |
| [`03_gradients_secondorder`](notebooks/03_gradients_secondorder.ipynb) | analytic gradients and the second-order tensors, read by field name | GPU |
| [`04_jax_backend`](notebooks/04_jax_backend.ipynb) | `jit`, `vmap`, `grad` and a `lax.scan` rollout that stays on the GPU | GPU, JAX |
| [`05_autograd_torch`](notebooks/05_autograd_torch.ipynb) | `loss.backward()` through the dynamics, and inverse kinematics with an optimizer | GPU, PyTorch |
| [`06_floating_base_contacts`](notebooks/06_floating_base_contacts.ipynb) | the floating-base layout, centroidal momentum, integration on the quaternion, foot forces | GPU |
| [`07_plant_control`](notebooks/07_plant_control.ipynb) | the discrete step, its derivatives, costs and barriers for trajectory optimization | GPU |
| [`08_inline_cuda`](notebooks/08_inline_cuda.ipynb) | the first program of `cuda/`, step by step from Python | GPU, Checkout |

## `python/`: one task per script

Run any script with no arguments.

| Script | Teaches | Needs |
|---|---|---|
| [`named_ee_targets.py`](python/named_ee_targets.py) | choosing an end-effector frame by joint name, per call and at build time | GPU |
| [`tool_payload.py`](python/tool_payload.py) | welding a payload at runtime, its tip frame, and a wrench applied at the tip | GPU |
| [`runtime_params.py`](python/runtime_params.py) | changing link inertias and joint origins without a recompile | GPU |
| [`joint_dynamics_and_armature.py`](python/joint_dynamics_and_armature.py) | changing joint damping, friction and rotor armature without a recompile | GPU |
| [`system_identification.py`](python/system_identification.py) | fitting link inertias to torque data with the regressor, and installing the fit | GPU |
| [`armature_identification.py`](python/armature_identification.py) | fitting rotor armature with known link inertias, and refusing data that cannot identify it | GPU |
| [`mujoco_convention.py`](python/mujoco_convention.py) | MuJoCo states and `xfrc_applied` loads on a floating robot, next to the standard call | GPU |
| [`mimic_and_ball_joints.py`](python/mimic_and_ball_joints.py) | a mimic coupling and a ball joint, loaded from URDF text | GPU |
| [`performance_knobs.py`](python/performance_knobs.py) | capabilities, threads per block, pinned output buffers and a second context | GPU |
| [`ik_gradient_descent.py`](python/ik_gradient_descent.py) | inverse kinematics by `jax.grad`, for a batch of targets in one compiled loop | GPU, JAX |
| [`torch_cuda_graphs.py`](python/torch_cuda_graphs.py) | recording a repeated PyTorch call as a CUDA graph and replaying it | GPU, PyTorch |
| [`go2_self_clearance.py`](python/go2_self_clearance.py) | compiling your own CUDA source from Python and calling it with NumPy arrays; keep [`go2_self_clearance.cu`](python/go2_self_clearance.cu) beside it. `--preview-only` runs on the CPU | GPU |

## `codegen/`: generate `grid.cuh`

| Example | Teaches | Needs |
|---|---|---|
| [`codegen/README.md`](codegen/README.md) | `grid-generate` commands, one per kind of header | CPU, Checkout |
| [`generate_multi_target.py`](codegen/generate_multi_target.py) | the Python generator, for an option the command line does not have: a baked batch of position targets | CPU |

## `cuda/`: your own kernel against the header

[`cuda/README.md`](cuda/README.md) explains the layers of the header and each step.

| Example | Teaches | Needs |
|---|---|---|
| [`build_and_validate.sh`](cuda/build_and_validate.sh) | generate, compile, run and compare with the reference: [three hand-written kernels](cuda/inverse_dynamics_kernel_example.cu) around `inverse_dynamics`, and [a host function call](cuda/idsva_so_host_example.cu) for a second-order algorithm | GPU, Checkout |
| [`fused_control_step/`](cuda/fused_control_step/) | a whole control step in one kernel, compared with separate calls | GPU, Checkout |

## How these are kept working

`test/test_examples_inventory.py` fails when a file here has no test that runs it, and
`docs/test_doc_examples.py` checks this index and every `grid_rbd` call against the
package. `make test-examples` and `make test-notebooks` run the GPU examples.

Benchmark workloads are in `test/benchmarks/` and debugging printers in `tools/`.
The API tour for agents is [`../docs/AGENT_INTEGRATION_GUIDE.md`](../docs/AGENT_INTEGRATION_GUIDE.md).
