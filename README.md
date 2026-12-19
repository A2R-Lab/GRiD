# GRiD
[![CI](https://img.shields.io/github/actions/workflow/status/A2R-Lab/GRiD/verify-gpu-proof.yml?branch=main&style=flat-square&label=CI)](https://github.com/A2R-Lab/GRiD/actions/workflows/verify-gpu-proof.yml)
[![docs](https://img.shields.io/github/actions/workflow/status/A2R-Lab/GRiD/gh-pages.yml?branch=main&style=flat-square&label=docs)](https://a2r-lab.org/GRiD/)
[![license](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](https://github.com/A2R-Lab/GRiD/blob/main/LICENSE)
[![python](https://img.shields.io/badge/python-3.10%2B-blue?style=flat-square)](https://github.com/A2R-Lab/GRiD/blob/main/pyproject.toml)
[![agent-ready](https://img.shields.io/badge/agent--ready-CLAUDE.md-8A2BE2?style=flat-square)](https://github.com/A2R-Lab/GRiD/blob/main/CLAUDE.md)
[![All Contributors](https://img.shields.io/github/all-contributors/A2R-Lab/GRiD?color=ee8449&style=flat-square)](#contributors)

GRiD is a GPU-accelerated library for robot dynamics, kinematics and collisions with analytical derivatives and Hessians.

![The GRiD package ecosystem: a user's URDF goes through URDFParser to the code generator (built on GLASS) and RBDReference, producing CUDA C++ with NumPy, JAX, and PyTorch wrappers; benchmarks and tests, backed by pytest-gpu-proof and external oracles, produce validated outputs and performance benchmarks.](https://raw.githubusercontent.com/A2R-Lab/GRiD/main/docs/imgs/GRiD.png)

GRiD generates optimized, robot-specific CUDA C++ from a URDF: rigid-body dynamics, kinematics, their analytical
first- and second-order derivatives, and a plant layer for trajectory optimization. The generated code is exposed as
a NumPy handle, a `jax.jit`-able FFI surface, `torch.autograd`-aware ops, or a single header-only `grid.cuh` for use
in your own kernels. Each problem runs in one CUDA block, and problems can be batched. The
[repeatability table](https://a2r-lab.org/GRiD/docs/api_reference/cuda_support_status.html#repeatability)
lists the operations and launch configurations tested for byte-identical results on one GPU.
The same model and API rebuild for each target architecture,
with one artifact per `sm_XX`. GRiD builds on [URDFParser](https://github.com/A2R-Lab/URDFParser) for URDF parsing,
[RBDReference](https://github.com/A2R-Lab/RBDReference) for Pinocchio-validated reference dynamics and
[GLASS](https://github.com/A2R-Lab/GLASS) for GPU linear algebra.

The full documentation is the website, <https://a2r-lab.org/GRiD/>: installation, the Python guide, algorithms, header-only CUDA, the
[How do I…?](https://a2r-lab.org/GRiD/docs/how_do_i.html) index, API reference, release measurements and contributing.
This README points to it.

Install the current [PyPI release](https://pypi.org/project/grid-rbd/). GRiD is alpha
software. [Upgrading from 0.7.6](https://a2r-lab.org/GRiD/docs/user_guide/getting_started/installation.html#upgrading-from-0-7-6)
requires rebuilding robots and updating standalone MuJoCo converter calls.
If you use `idsva_so`, switch positional unpacking to named fields when upgrading from
0.7.5. Two same-shaped derivative blocks changed places. See the
[0.7.6 migration guide](https://a2r-lab.org/GRiD/docs/user_guide/getting_started/migrating_to_0_7_6.html)
and [changelog](https://github.com/A2R-Lab/GRiD/blob/main/CHANGELOG.md). The
[compatibility page](https://a2r-lab.org/GRiD/docs/user_guide/getting_started/compatibility.html)
lists the RTX 5090 and Jetson Orin receipts with their recorded versions, test scope and environments.
The [original ICRA 2022 paper](https://a2r-lab.org/publication/grid/)
describes the implementation preserved in the archival [robot-acceleration/GRiD](https://github.com/robot-acceleration/GRiD)
repository; it does not describe the feature set or the performance of this release.

## Try GRiD on CPU

Install the package in a fresh Python environment. The wheel includes two robots.

```sh
python -m pip install 'grid-rbd==0.7.7'
```

Inspect the fixed-base go2 without compiling CUDA.

```python
from grid_rbd import example_urdf
from grid_rbd.conventions import built_geometry

model = built_geometry(example_urdf("go2"), preview_sphere_resolution_m=0.075)
desc = model["descriptor"]
print(desc["nq"], desc["nv"], len(model["spheres"]))
```

Expect `12 12 52` for the position width, velocity width and preview sphere count.

### Python wrappers
With an NVIDIA GPU and CUDA toolkit, try [First result](https://a2r-lab.org/GRiD/docs/user_guide/getting_started/first_result.html)
to check forward dynamics on both bundled robots. The [go2 walkthrough](https://a2r-lab.org/GRiD/docs/user_guide/cuda/collisions.html#go2-first-run)
computes sphere clearance for two poses and checks it against NumPy.

See [the robot handle](https://a2r-lab.org/GRiD/docs/user_guide/python/robot_handle.html) and
[installation](https://a2r-lab.org/GRiD/docs/user_guide/getting_started/installation.html).
Deep tutorial: [gradient descent through GRiD with plain JAX](https://a2r-lab.org/GRiD/docs/user_guide/python/jax_ik_gradient_descent.html)
(`examples/python/ik_gradient_descent.py`).

### Header-only CUDA
[Generate a header on CPU](https://a2r-lab.org/GRiD/docs/user_guide/getting_started/installation.html#header-only-use)
from the packaged iiwa14, then include `grid.cuh` in your own kernels. Use `nvcc` with the flags
printed by `python -m grid_codegen.nvcc_flags`. The compiled program runs without Python.

See [Generate CUDA for a robot](https://a2r-lab.org/GRiD/docs/user_guide/cuda/codegen.html) and
[`examples/cuda/`](https://github.com/A2R-Lab/GRiD/tree/main/examples/cuda).
Deep tutorial: [fuse dynamics into your own kernel](https://a2r-lab.org/GRiD/docs/user_guide/cuda/fused_cuda_control_step.html)
(`examples/cuda/fused_control_step/`, checked and timed against the host-function path).

Installation needs no GPU or compiler. Registering a robot compiles its CUDA on a machine with a compatible NVIDIA
GPU, CUDA toolkit and C++17 host compiler; the first load takes minutes and later loads reuse the cache. For development and the full collection of sample URDFs, work from a checkout: `git clone --recursive
https://github.com/A2R-Lab/GRiD.git && cd GRiD && bash install/base_install.sh && source .venv/bin/activate`.

A Docker image with grid-rbd, `jax[cuda12]`, a cu128 torch wheel and the generated iiwa14 header is published as
`ghcr.io/a2r-lab/grid:<version>` (`install/docker/Dockerfile`; run with `--gpus all`). A conda recipe
(`install/environment.yml`) and a uv recipe are on the
[installation](https://a2r-lab.org/GRiD/docs/user_guide/getting_started/installation.html) page; neither is tested in CI.

## Where things are documented

| Topic | Site page |
|-------|-----------|
| Everyday tasks, index of everything | [How do I…?](https://a2r-lab.org/GRiD/docs/how_do_i.html) |
| Python API (`register_robot`/`load_robot`, backends, env knobs, fp64 alpha) | [the robot handle](https://a2r-lab.org/GRiD/docs/user_guide/python/robot_handle.html) · [JAX and PyTorch](https://a2r-lab.org/GRiD/docs/user_guide/python/jax_and_pytorch.html) · [building and caching](https://a2r-lab.org/GRiD/docs/user_guide/getting_started/building_and_caching.html) |
| `grid-generate` CLI, the generated header, debug/print helpers | [Generate CUDA for a robot](https://a2r-lab.org/GRiD/docs/user_guide/cuda/codegen.html) |
| Floating-base conventions (`pinocchio` / `legacy` orderings), URDF parsing | [URDF API](https://a2r-lab.org/GRiD/docs/api_reference/urdf.html) |
| Supported joints, algorithms and restrictions; per-backend inventory | [CUDA support status](https://a2r-lab.org/GRiD/docs/api_reference/cuda_support_status.html) · [backend coverage](https://a2r-lab.org/GRiD/docs/api_reference/backend_coverage.html) |
| C++ API layers (`*_device` / `*_kernel` / host wrapper) | [codegen architecture](https://a2r-lab.org/GRiD/docs/contributing/codegen_architecture.html) |
| Tests, signed GPU receipts, fixing a red receipt CI job | [CUDA validation](https://a2r-lab.org/GRiD/docs/contributing/cuda_validation.html) |
| Benchmark harness, bench-only troubleshooting (e.g. `--ptxas-opt-level`) | [benchmarks](https://a2r-lab.org/GRiD/docs/contributing/benchmarks.html) |
| Release measurements and their method | [release measurements](https://a2r-lab.org/GRiD/docs/release_measurements.html) |
| Contributing, adding an algorithm | [contribution guidelines](https://a2r-lab.org/GRiD/docs/contributing/contribution_guidelines.html) · [adding an algorithm](https://a2r-lab.org/GRiD/docs/contributing/adding_an_algorithm.html) · [CONTRIBUTING.md](https://github.com/A2R-Lab/GRiD/blob/main/.github/CONTRIBUTING.md) |
| Maintain and release | [release runbook](https://github.com/A2R-Lab/GRiD/blob/main/docs/RELEASING.md) · [CUDA validation](https://a2r-lab.org/GRiD/docs/contributing/cuda_validation.html) · [contribution guidelines](https://a2r-lab.org/GRiD/docs/contributing/contribution_guidelines.html#maintain-and-release) |

## Repo map

| Directory | Owns |
|-----------|------|
| `grid_codegen/` | the code-generation engine: emits `grid.cuh` and the checked-in generated binding regions, driven by the `abi_specs.py` table |
| `bindings/` | the `grid-rbd` Python package (NumPy/JAX/torch handles over a cached per-robot `.so`); see [`bindings/README.md`](https://github.com/A2R-Lab/GRiD/blob/main/bindings/README.md) |
| `grid_assets/` | ten sample robots and three test fixtures (`robots/`) + tuned per-GPU launch configs (`launch_configs/`) |
| `test/` | pytest suites + the split-suite/receipt machinery |
| `examples/` | `notebooks/` (Python tour), `codegen/`, `cuda/`; see [`examples/README.md`](https://github.com/A2R-Lab/GRiD/blob/main/examples/README.md) |
| `docs/` | the Sphinx site (`source/`), the cover page (`landing/`), `agent_debugging_guide.md`, `design_history/` |
| `external/`, `install/` | peer submodules (`GLASS`, `RBDReference`, `URDFParser`); install scripts and requirements files |

## Performance

![Core-operation speedups against seven baseline modes, with timing boundaries and fp64 exceptions labeled.](https://raw.githubusercontent.com/A2R-Lab/GRiD/main/docs/source/_static/release/speedup_core.png)

The release measurements (September and October 2026, one NVIDIA RTX 5090 and an Intel Core Ultra 9 285K) cover RNEA,
its analytical gradient and its Hessian on iiwa14, go2 and G1 at batch sizes 16 to 1024. Ratios are baseline time over
GRiD time, so values above 1x favor GRiD. The method, every timing boundary and the caveats are on the
[release measurements](https://a2r-lab.org/GRiD/docs/release_measurements.html) page, and the
[benchmark harness](https://github.com/A2R-Lab/GRiD/tree/main/test/benchmarks/) reproduces the collection.

## Citing GRiD
If you use GRiD in your research, please cite our paper ["GRiD: GPU-Accelerated Rigid Body Dynamics with Analytical Gradients"](https://a2r-lab.org/publication/grid/):
```
@inproceedings{plancher2022grid,
  title={GRiD: GPU-Accelerated Rigid Body Dynamics with Analytical Gradients}, 
  author={Brian Plancher and Sabrina M. Neuman and Radhika Ghosal and Scott Kuindersma and Vijay Janapa Reddi},
  booktitle={IEEE International Conference on Robotics and Automation (ICRA)}, 
  year={2022}, 
  month={May}
}
```

## License
MIT; see [LICENSE](https://github.com/A2R-Lab/GRiD/blob/main/LICENSE).

## Contributors

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->
<table>
  <tbody>
    <tr>
      <td align="center" valign="top" width="20%"><a href="https://github.com/plancherb1"><img src="https://avatars.githubusercontent.com/plancherb1?size=100" width="100px" height="100px" alt="Brian Plancher"/><br /><sub><b>Brian Plancher</b></sub></a><br /></td>
      <td align="center" valign="top" width="20%"><a href="https://github.com/Z4KH"><img src="https://avatars.githubusercontent.com/Z4KH?size=100" width="100px" height="100px" alt="Zachary Pestrikov"/><br /><sub><b>Zachary Pestrikov</b></sub></a><br /></td>
      <td align="center" valign="top" width="20%"><a href="https://github.com/kawotwi"><img src="https://avatars.githubusercontent.com/kawotwi?size=100" width="100px" height="100px" alt="Kwamena A"/><br /><sub><b>Kwamena A</b></sub></a><br /></td>
      <td align="center" valign="top" width="20%"><a href="https://github.com/A2R-Lab/GRiD/graphs/contributors"><img src="https://www.gravatar.com/avatar/b619b0ff13333ce2a22bb110eda8f7a9?d=identicon&s=100&size=100" width="100px" height="100px" alt="Danelle Tuchman"/><br /><sub><b>Danelle Tuchman</b></sub></a><br /></td>
      <td align="center" valign="top" width="20%"><a href="https://github.com/anncli"><img src="https://avatars.githubusercontent.com/anncli?size=100" width="100px" height="100px" alt="Ann Li"/><br /><sub><b>Ann Li</b></sub></a><br /></td>
    </tr>
    <tr>
      <td align="center" valign="top" width="20%"><a href="https://github.com/the-eater"><img src="https://avatars.githubusercontent.com/the-eater?size=100" width="100px" height="100px" alt="="/><br /><sub><b>=</b></sub></a><br /></td>
      <td align="center" valign="top" width="20%"><a href="https://github.com/EmreAdabag"><img src="https://avatars.githubusercontent.com/EmreAdabag?size=100" width="100px" height="100px" alt="EmreAdabag"/><br /><sub><b>EmreAdabag</b></sub></a><br /></td>
      <td align="center" valign="top" width="20%"><a href="https://github.com/caelyasutake"><img src="https://avatars.githubusercontent.com/caelyasutake?size=100" width="100px" height="100px" alt="Cael Yasutake"/><br /><sub><b>Cael Yasutake</b></sub></a><br /></td>
      <td align="center" valign="top" width="20%"><a href="https://github.com/naren-loganathan"><img src="https://avatars.githubusercontent.com/naren-loganathan?size=100" width="100px" height="100px" alt="Naren Loganathan"/><br /><sub><b>Naren Loganathan</b></sub></a><br /></td>
      <td align="center" valign="top" width="20%"><a href="https://github.com/emilyburnett2003"><img src="https://avatars.githubusercontent.com/emilyburnett2003?size=100" width="100px" height="100px" alt="emilyburnett2003"/><br /><sub><b>emilyburnett2003</b></sub></a><br /></td>
    </tr>
    <tr>
      <td align="center" valign="top" width="20%"><a href="https://github.com/pruyontrarakk"><img src="https://avatars.githubusercontent.com/pruyontrarakk?size=100" width="100px" height="100px" alt="pruyontrarakk"/><br /><sub><b>pruyontrarakk</b></sub></a><br /></td>
      <td align="center" valign="top" width="20%"><a href="https://github.com/A2R-Lab/GRiD/graphs/contributors"><img src="https://www.gravatar.com/avatar/b6a2a74133224e85e9714e282a1576df?d=identicon&s=100&size=100" width="100px" height="100px" alt="Kimiya Shahamat"/><br /><sub><b>Kimiya Shahamat</b></sub></a><br /></td>
      <td align="center" valign="top" width="20%"><a href="https://github.com/A2R-Lab/GRiD/graphs/contributors"><img src="https://www.gravatar.com/avatar/b6a2a74133224e85e9714e282a1576df?d=identicon&s=100&size=100" width="100px" height="100px" alt="Kimiya Shahamat"/><br /><sub><b>Kimiya Shahamat</b></sub></a><br /></td>
    </tr>
  </tbody>
</table>

<!-- markdownlint-restore -->
<!-- prettier-ignore-end -->

<!-- ALL-CONTRIBUTORS-LIST:END -->
