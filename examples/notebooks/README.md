# grid-rbd example notebooks

A tour of the `grid_rbd` Python package in the order a new user needs it.
Each notebook covers one idea in at most twelve cells and ends on an `assert`
that states a piece of physics, so a clean *Run All* means the numbers hold.

| # | Notebook | Covers |
|---|---|---|
| 01 | [`01_quickstart_iiwa14`](01_quickstart_iiwa14.ipynb) | Load a robot; forward and inverse dynamics, mass matrix; gravity, Coriolis and energy terms; external forces. Ends on `M qdd + h = u`. |
| 02 | [`02_kinematics`](02_kinematics.ipynb) | End-effector pose and its Jacobian; `frame_jacobian` and `frame_velocity` with the frame and reference frame chosen per call. Ends on `v = J qd`. |
| 03 | [`03_gradients_secondorder`](03_gradients_secondorder.ipynb) | Analytic first-order gradients and the second-order tensors of `idsva_so` and `fdsva_so`, read by field name. |
| 04 | [`04_jax_backend`](04_jax_backend.ipynb) | JAX: `jit`, `vmap`, `grad`, and a `lax.scan` rollout that stays on the GPU. Needs the `jax` extra. |
| 05 | [`05_autograd_torch`](05_autograd_torch.ipynb) | PyTorch: autograd through the dynamics, and inverse kinematics by `loss.backward()` through `end_effector_pose`. Needs the `torch` extra. |
| 06 | [`06_floating_base_contacts`](06_floating_base_contacts.ipynb) | go2 with a floating base: the configuration layout, centre of mass and centroidal momentum, integration on the quaternion, and foot forces through `contact_fext`. Ends on the contact Jacobian predicting the torque change. |
| 07 | [`07_plant_control`](07_plant_control.ipynb) | Building blocks for trajectory optimization: the discrete step, its linearization and second-order sensitivity, costs and barriers. |
| 08 | [`08_inline_cuda`](08_inline_cuda.ipynb) | Optional last step: generate `grid.cuh`, compile a kernel that calls `grid::inverse_dynamics_device`, run it and compare with the reference. Runs from a checkout. |

The scripts in [`../python/`](../python/) continue from here, one task each.
[`../codegen/`](../codegen/) and [`../cuda/`](../cuda/) are the track for
writing your own CUDA against the generated header.

## Setup

All notebooks need Jupyter, a CUDA GPU, `nvcc` on `PATH` and a host C++ compiler.

* **01–07 · Wheel-only.** Download the notebook and use the packaged models
  (`grid_rbd.example_urdf`). Notebooks 04 and 05 also need the framework builds below.
* **08 · Checkout-only.** Open it inside the repository so it can find the
  CUDA source, validation script and URDF. The script uses RBDReference as
  a developer oracle.

Install the package for the notebooks you choose:

```bash
pip install grid-rbd                           # NumPy handle
pip install "grid-rbd[jax]" "jax[cuda12]"      # JAX handle; the extra pins CPU jax, so install the CUDA wheel yourself
pip install "grid-rbd[torch]"                  # PyTorch handle; needs a CUDA build of torch

# developing GRiD instead, from the repository root:
pip install -e ".[all]"
pip install -r install/requirements-dev.txt    # nbval, to run the notebooks as tests
```

If you keep several checkouts, confirm that `import grid_rbd` resolves to the
one you mean, because an editable install made from another worktree shadows
it:

```bash
python -c "import grid_rbd, inspect; print(inspect.getfile(grid_rbd))"
```

## Running

Open a notebook and *Run All*, or run them all headless:

```bash
pytest --nbval-lax examples/notebooks/          # or: make test-notebooks
```

This lane is part of the release checklist. It does not skip: a missing
prerequisite is an error, and a run of the directory fails if any notebook
was not collected (`conftest.py`).

The first load of a robot compiles its kernels once; a kernel restart and
*Run All* then reuses the cache. Measured times per robot are in the build
times table of the
[Building and caching](https://a2r-lab.org/GRiD/docs/user_guide/getting_started/building_and_caching.html#cold-and-warm-build-times)
page. The cache is under `~/.cache/grid-rbd/` unless `GRID_RBD_CACHE_DIR` is
set.
