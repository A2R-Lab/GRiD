# grid-rbd example notebooks

A tour of the `grid_rbd` Python package in the order a new user needs it.
Each notebook covers one idea in at most twelve cells and ends on an `assert`
that states a piece of physics, so a clean *Run All* means the numbers hold.

[`../README.md`](../README.md#notebooks-the-python-package-in-order) lists what each
notebook teaches. Read 01 first; 02 and 03 build on it, and 04 to 08 can be read in
any order after that.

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
