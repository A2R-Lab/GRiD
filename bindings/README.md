# grid-rbd bindings

This directory holds the Python package `grid_rbd` and its C++ extension. The
package generates the CUDA code of one robot, compiles it into a library and
returns a handle whose methods take batches of states. It ships in the
[`grid-rbd`](https://pypi.org/project/grid-rbd/) distribution together with the
code generator.

```python
import numpy as np
import grid_rbd

robot = grid_rbd.load_robot(grid_rbd.example_urdf("iiwa14"))   # compiles on the first call
q = np.zeros((64, robot.nq), np.float32)
qd, u = np.zeros((2, 64, robot.nv), np.float32)
qdd = robot.forward_dynamics(q, qd, u)                         # (64, nv)
```

`backend="jax"` and `backend="torch"` return handles that keep the data on the
GPU and use the same compiled library.

## Documentation

| Question | Page |
|---|---|
| Requirements, extras, containers, upgrades | [Installation](https://a2r-lab.org/GRiD/docs/user_guide/getting_started/installation.html) |
| Build calls, cache, environment variables, precompiling for another machine | [Building and caching](https://a2r-lab.org/GRiD/docs/user_guide/getting_started/building_and_caching.html) |
| Methods, shapes and precision | [The robot handle](https://a2r-lab.org/GRiD/docs/user_guide/python/robot_handle.html) |
| JAX, PyTorch and captured graphs | [JAX and PyTorch](https://a2r-lab.org/GRiD/docs/user_guide/python/jax_and_pytorch.html) |
| Which operations each backend and joint type supports | [Support matrix](https://a2r-lab.org/GRiD/docs/api_reference/cuda_support_status.html) |
| Compiling your own kernels against the header (`build_artifact`, `load_artifact`) | [Agent integration guide](https://github.com/A2R-Lab/GRiD/blob/main/docs/AGENT_INTEGRATION_GUIDE.md) |

The sources of these pages are under `docs/source/` in this repository.

## Working on the bindings

Install a recursive checkout in editable mode. The `dev` extra adds JAX, PyTorch
and pytest, but not their CUDA builds and not the Pinocchio reference
([contribution guidelines](https://a2r-lab.org/GRiD/docs/contributing/contribution_guidelines.html)):

```bash
pip install -e ".[dev]"
```

| Path | Contents |
|---|---|
| `grid_rbd/__init__.py` | `load_robot`, `register_robot`, `get_robot`, `precompile`, `build_plan` |
| `grid_rbd/_compile.py`, `_cache.py`, `_store.py` | code generation, `nvcc`, cache keys and the store |
| `grid_rbd/_handle.py`, `jax/`, `torch/` | the three handles |
| `grid_rbd/wrapper_template.cu`, `wrapper_common.cuh` | the C interface, compiled with each robot's `grid.cuh` |
| `src/_core.cpp` | the pybind11 extension that loads a compiled robot |
| `tests/` | the tests of this package |

Parts of `wrapper_template.cu` and `_core.cpp` are generated from
`grid_codegen/abi_specs.py`. Edit the specification and regenerate them
([code generation architecture](https://a2r-lab.org/GRiD/docs/contributing/codegen_architecture.html)).
