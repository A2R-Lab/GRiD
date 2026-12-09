# GRiD examples

The [go2 quickstart](https://a2r-lab.org/GRiD/docs/user_guide/cuda/collisions.html#go2-first-run)
includes a downloadable URDF, Python script and CUDA source for model inspection and a checked GPU clearance result.

The examples in this checkout are grouped under the two entry points the
[site](https://a2r-lab.org/GRiD/) presents: the Python wrappers (the easy
path: `pip install grid-rbd`, call the compiled bindings from Python) and
header-only CUDA (the power-user path: generate `grid.cuh`, `#include` it in
your own kernels). Pick a track by how you intend to use GRiD.

| entry point | track | dir | "I want to…" |
|-------------|-------|-----|--------------|
| Easy: Python wrappers | Python bindings | [`notebooks/`](notebooks/) | call GRiD dynamics from Python (numpy / torch / JAX), batched on the GPU. Start here. |
| Easy: Python wrappers | Runnable scripts | [`python/`](python/) | task-shaped scripts: tools and payloads, system identification, named end-effector targets, runtime parameters, inverse kinematics with plain JAX, go2 self-clearance |
| Easy: Python wrappers | First result | [`first_result_iiwa14.py`](first_result_iiwa14.py), [`first_result_go2.py`](first_result_go2.py) | run forward dynamics on a model shipped in the wheel (`grid_rbd.example_urdf`), fixed and floating base, in twenty lines |
| Power user: header-only CUDA | Codegen | [`codegen/`](codegen/) | generate a `grid.cuh` from a URDF and drop it into my own C++/CUDA project |
| Power user: header-only CUDA | Hand-written CUDA | [`cuda/`](cuda/) | write my own CUDA kernel that `#include`s the generated header |

## `notebooks/`: the Python-bindings tour

Tutorial-style Jupyter notebooks for the `grid_rbd` register-then-run model:
register a robot once (it parses the URDF, generates `grid.cuh`, compiles a
per-robot `.so` into a cache), then call dynamics / kinematics / gradients
many times, batched over axis 0. The notebooks cover the numpy, torch, and JAX
backends, plus an in-notebook nvcc CUDA walkthrough. Every notebook validates
its numbers with `assert` cells (notebook 07 ends with a scratch-dir cleanup
after its asserts), so a green *Run All* means the values match, not only that
no exception was raised. This is the recommended starting point.

See [`notebooks/README.md`](notebooks/README.md) for the index and setup.

## `python/`: runnable scripts

Task-shaped scripts on the same `grid_rbd` surface the notebooks teach. Each
one is a runnable `.py` that ends on a check. `python/ik_gradient_descent.py`
solves inverse kinematics for the iiwa14 by gradient descent with `jax.grad`
running through `robot.end_effector_pose`; the tutorial page on the site
walks through it. `python/go2_self_clearance.py` and its `.cu` source are the
files the go2 quickstart downloads. The agent-facing API tour is
[`../docs/AGENT_INTEGRATION_GUIDE.md`](../docs/AGENT_INTEGRATION_GUIDE.md).

## `codegen/`: generate `grid.cuh` for your own project

The codegen workflow: drive `grid_codegen` (its `GRiDCodeGenerator` class) directly to emit CUDA from a
URDF, and print the generated kernels / CPU reference values. Use this track
when you need the generated CUDA header itself, to compile into your own
MPC/RL/controls binary, rather than calling GRiD through Python.

| script | what it does |
|--------|--------------|
| `generate_iiwa14.py` | generate a fixed-base iiwa14 `grid.cuh` from the vendored `grid_assets/robots/iiwa14.urdf` (no arguments needed) |
| `generate_go2_floating.py` | generate a floating-base Go2 `grid.cuh` (with `--profile`) |
| `generate_collision.py` | generate iiwa14 `grid.cuh` with the two-tier `config_free` collision routine (spherized broad/fine geometry) |
| `generate_multi_target.py` | generate iiwa14 `grid.cuh` with batched `multi_target_position{,_gradient}` kernels (one FK/Jacobian launch over many baked EE targets) |
| `generate_runtime_params.py` | generate iiwa14 `grid.cuh` with runtime-mutable inertia / fixed-transform tables (`set_inertia_params` / `set_transform_params`, no recompile) |
| `generate_regressor_gradient.py` | generate the regressor state-derivative `inverse_dynamics_regressor_gradient` (dY/dx; `dY_dx[c]·π == ∂τ/∂x[:,c]`) surface |

The debugging aids `print_grid.py`, `printGRiD.cu` and `print_reference_values.py` live in [`../tools/`](../tools/).

Run from the repo root so `URDFParser` / `grid_codegen` import, e.g.
`python examples/codegen/generate_iiwa14.py --output /tmp/grid.cuh`. The
installed `grid-generate` CLI is the general (any-URDF) entry point.

## `cuda/`: write your own kernel against the header

Hand-written, compiled-and-validated CUDA that `#include`s a generated
`grid.cuh` and calls the `grid::` kernels (`_inner` / `_device` / kernel
surfaces plus the generated host launchers, dynamic-shared-memory
registration, batched one-block-per-timestep). This is the CUDA counterpart
to the `codegen/` track: codegen produces the header and this track consumes
it. Together they are the "Power user: header-only CUDA" entry point.

The deep tutorial lives in `cuda/fused_control_step/`: one kernel that runs
a computed-torque control step (PD term, inverse dynamics, Euler step) over
a batch of states with `grid::inverse_dynamics_device` called from inside it,
checked against the generated host function stage by stage and timed
against it (`build_and_time.sh`).

See [`cuda/README.md`](cuda/README.md). The notebook
[`notebooks/07_inline_cuda.ipynb`](notebooks/07_inline_cuda.ipynb) is the
tutorial version (compile + run a kernel inline with `!nvcc`).

The codegen and bindings tracks are not redundant. `codegen/` gives you CUDA
source for your own project; `notebooks/` calls the compiled bindings from
Python. Use codegen when you will write and own CUDA (power user); use the
bindings when you want dynamics callable from Python (easy).
