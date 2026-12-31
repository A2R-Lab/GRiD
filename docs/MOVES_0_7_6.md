# Documentation pages moved, merged, split or dropped in 0.7.6

Written by `python docs/build_site.py --write-ledger` from `docs/site_moves.json`; edit that file,
not this one. `docs/test_site.py` fails when the two differ. The assembler writes a redirect for every
row at the old path, under the legacy root and under `/docs/`, and `docs/check_site.py` follows every
path and anchor of the site as it was published (`docs/site_inventory.json`) to an existing section.
Paths are relative to `docs/source/`.

42 published pages: 25 moved, 3 split, 11 merged, 3 dropped. 10 pages were created to receive them. 4 further rows are paths that were never published and redirect only for links written during the release.

| Old page | What happened | Now at | Sections that went to another page | Note |
|---|---|---|---|---|
| `api_reference/workspace_composition.rst` | moved | `user_guide/cuda/workspace_composition.rst` | none | To Header-only CUDA. |
| `contribution_guidelines.rst` | moved | `contributing/contribution_guidelines.rst` | none | To Contributing. |
| `user_guide/concepts/algorithms/centroidal_and_bias.rst` | moved | `user_guide/algorithms/centroidal_and_bias.rst` | none | To Algorithms. |
| `user_guide/concepts/algorithms/frame_jacobian.rst` | moved | `user_guide/algorithms/frame_jacobian.rst` | none | To Algorithms. |
| `user_guide/concepts/algorithms/index.rst` | moved | `user_guide/algorithms/index.rst` | none | To Algorithms. |
| `user_guide/concepts/algorithms/integrators_and_plant.rst` | moved | `user_guide/algorithms/integrators_and_plant.rst` | none | To Algorithms. |
| `user_guide/concepts/algorithms/kinematics.rst` | moved | `user_guide/algorithms/kinematics.rst` | none | To Algorithms. |
| `user_guide/concepts/closed_loops.rst` | moved | `user_guide/algorithms/closed_loops.rst` | none | To Algorithms. |
| `user_guide/concepts/codegen_architecture.rst` | moved | `contributing/codegen_architecture.rst` | none | To Contributing. |
| `user_guide/concepts/coordinate_conventions.rst` | moved | `user_guide/python/coordinate_conventions.rst` | `api_reference/integration_conventions.rst`, `user_guide/cuda/collisions.rst` | To Python guide as the Conventions page; it absorbed the dimensions table of python_wrappers, verified_inputs and the handle-facing part of input_output_abi. Its fitted-geometry section went to Collisions and its step-Hessian section to the integration conventions. |
| `user_guide/concepts/design_principles.rst` | moved | `contributing/design_principles.rst` | none | To Contributing. |
| `user_guide/concepts/input_output_abi.rst` | moved | `user_guide/cuda/input_output_abi.rst` | none | To Header-only CUDA, trimmed to the raw kernel buffer; the handle-facing rules are on Conventions. |
| `user_guide/concepts/library_safe_initialization.rst` | moved | `user_guide/cuda/library_safe_initialization.rst` | none | To Header-only CUDA. |
| `user_guide/concepts/mjx_convention.rst` | moved | `user_guide/python/mjx_convention.rst` | none | To Python guide, rewritten as the MuJoCo interfaces page; it now also holds the world-fixed load contract from migrating_to_0_7_6. |
| `user_guide/concepts/operand_validation.rst` | moved | `api_reference/operand_validation.rst` | none | To Reference. |
| `user_guide/concepts/parallelism_patterns.rst` | moved | `contributing/parallelism_patterns.rst` | none | To Contributing. |
| `user_guide/concepts/resource_tier_system.rst` | moved | `user_guide/cuda/resource_tier_system.rst` | none | To Header-only CUDA. |
| `user_guide/concepts/runtime_contexts.rst` | moved | `user_guide/python/runtime_contexts.rst` | none | To Python guide. |
| `user_guide/tutorials/adding_an_algorithm.rst` | moved | `contributing/adding_an_algorithm.rst` | none | To Contributing. |
| `user_guide/tutorials/codegen.rst` | moved | `user_guide/cuda/codegen.rst` | none | To Header-only CUDA. |
| `user_guide/tutorials/collisions.rst` | moved | `user_guide/cuda/collisions.rst` | none | To Header-only CUDA; gains the go2 self-clearance walkthrough from fast_robot_setup. |
| `user_guide/tutorials/cuda_support_status.rst` | moved | `api_reference/cuda_support_status.rst` | none | To Reference. |
| `user_guide/tutorials/cuda_validation.rst` | moved | `contributing/cuda_validation.rst` | none | To Contributing. |
| `user_guide/tutorials/fused_cuda_control_step.rst` | moved | `user_guide/cuda/fused_cuda_control_step.rst` | none | To Header-only CUDA. |
| `user_guide/tutorials/jax_ik_gradient_descent.rst` | moved | `user_guide/python/jax_ik_gradient_descent.rst` | none | To Python guide. |
| `user_guide/getting_started/fast_robot_setup.rst` | split | `user_guide/getting_started/building_and_caching.rst` | `user_guide/cuda/collisions.rst`, `user_guide/getting_started/first_result.rst` | Build calls, cache, build times and warming to Building and caching; the load_robot passage to First result; the go2 self-clearance walkthrough to Collisions. |
| `user_guide/tutorials/benchmarks.rst` | split | `contributing/benchmarks.rst` | `user_guide/performance/tuning.rst` | Benchmark harness to Contributing; the three autotuning sections to Performance, "Tuning for your GPU". |
| `user_guide/tutorials/python_wrappers.rst` | split | `user_guide/python/robot_handle.rst` | `user_guide/getting_started/building_and_caching.rst`, `user_guide/getting_started/installation.rst`, `user_guide/python/coordinate_conventions.rst`, `user_guide/python/differentiation.rst`, `user_guide/python/external_forces.rst`, `user_guide/python/jax_and_pytorch.rst`, `user_guide/python/runtime_model_parameters.rst` | Split by section into the robot handle, Differentiation, JAX and PyTorch, External forces, contacts, tools and Runtime model parameters; its build-cost and cache sections joined Building and caching. |
| `api_reference/backend_coverage.rst` | merged | `api_reference/cuda_support_status.rst` (`#python-backend-interfaces`) | none | Path used only while 0.7.6 was prepared (the published page was user_guide/tutorials/backend_coverage); it redirects because README files link to it. Merged into the support matrix: the method-by-handle table is its section "Methods by Python handle", and the restrictions are in its joint-type table. |
| `api_reference/python_algorithms.rst` | merged | `api_reference/rbd.rst` | none | Path used only while 0.7.6 was prepared (the published page was user_guide/tutorials/python_algorithms); it redirects because README files link to it. Merged into the RBDReference reference page. |
| `api_reference/urdf_parser.rst` | merged | `api_reference/urdf.rst` | none | Path used only while 0.7.6 was prepared (the published page was user_guide/tutorials/urdf_parser); it redirects because README files link to it. Merged into the URDFParser reference page; the three sections keep their ids. |
| `user_guide/concepts/algorithms/aba.rst` | merged | `user_guide/algorithms/dynamics.rst` (`#dynamics-aba`) | none | Merged into the Dynamics page as a subsection. |
| `user_guide/concepts/algorithms/crba.rst` | merged | `user_guide/algorithms/dynamics.rst` (`#dynamics-crba`) | none | Merged into the Dynamics page as a subsection. |
| `user_guide/concepts/algorithms/fdsva_so.rst` | merged | `user_guide/algorithms/dynamics.rst` (`#dynamics-fdsva-so`) | none | Merged into the Dynamics page as a subsection. |
| `user_guide/concepts/algorithms/idsva.rst` | merged | `user_guide/algorithms/dynamics.rst` (`#dynamics-idsva`) | none | Merged into the Dynamics page as a subsection. |
| `user_guide/concepts/algorithms/inverse_dynamics.rst` | merged | `user_guide/algorithms/dynamics.rst` (`#dynamics-inverse-dynamics`) | none | Merged into the Dynamics page as a subsection. |
| `user_guide/concepts/algorithms/minv.rst` | merged | `user_guide/algorithms/dynamics.rst` (`#dynamics-minv`) | none | Merged into the Dynamics page as a subsection. |
| `user_guide/getting_started/migrating_to_0_7.rst` | merged | `user_guide/getting_started/migrating_to_0_7_6.rst` (`#migrating-from-0-6-to-0-7`) | none | Condensed into one section of the upgrade page. Its artifact example is on Model coordinates. |
| `user_guide/python/verified_inputs.rst` | merged | `user_guide/python/coordinate_conventions.rst` | none | Path used only while 0.7.6 was prepared (the published page was user_guide/tutorials/verified_inputs); it redirects because README files link to it. Merged into Conventions; the sections keep their ids. |
| `user_guide/tutorials/backend_coverage.rst` | merged | `api_reference/cuda_support_status.rst` (`#python-backend-interfaces`) | none | Merged into the support matrix: the method-by-handle table is its section "Methods by Python handle", and the restrictions are in its joint-type table. |
| `user_guide/tutorials/python_algorithms.rst` | merged | `api_reference/rbd.rst` | none | Merged into the RBDReference reference page. |
| `user_guide/tutorials/urdf_parser.rst` | merged | `api_reference/urdf.rst` | none | Merged into the URDFParser reference page; the three sections keep their ids. |
| `user_guide/tutorials/verified_inputs.rst` | merged | `user_guide/python/coordinate_conventions.rst` | none | Merged into Conventions; the sections keep their ids. |
| `user_guide/concepts/index.rst` | dropped | removed; the old URL redirects to `index.rst` (`#grid-documentation`) | none | Retired; a toctree shell whose pages are listed in the documentation index. |
| `user_guide/getting_started/library_overview.rst` | dropped | removed; the old URL redirects to `index.rst` (`#library-overview`) | none | Retired; one sentence for each of RBDReference, URDFParser, the generator and GLASS moved to the documentation index. |
| `user_guide/tutorials/index.rst` | dropped | removed; the old URL redirects to `index.rst` (`#grid-documentation`) | none | Retired; a toctree shell whose pages are listed in the documentation index. |

## Pages created

| Page | Content |
|---|---|
| `user_guide/getting_started/first_result.rst` | Holds the load_robot passage of fast_robot_setup. The rest of the page is written when the packaged iiwa14 and go2 models and their accessor land. |
| `user_guide/getting_started/building_and_caching.rst` | One description of building and caching, merged from fast_robot_setup and python_wrappers: the build calls, the cache layout, compiler include paths and wrapper reuse, garbage collection, build_plan, build times, large floating-base robots, warming the cache and GPU memory. |
| `user_guide/python/robot_handle.rst` | From python_wrappers: introduction, install, register-then-run, method surface, precision, dimensions, end-effector targets, grid_plant methods. |
| `user_guide/python/differentiation.rst` | From python_wrappers: the differentiable-method table and its rules, and "Gradient semantics". |
| `user_guide/python/jax_and_pytorch.rst` | From python_wrappers: host round trips, the JAX FFI, the PyTorch backend, shared runtime lifetime. |
| `user_guide/python/external_forces.rst` | From python_wrappers: "External forces (f_ext)" and "Contact frames and welded tools". |
| `user_guide/python/runtime_model_parameters.rst` | From python_wrappers: joint damping and friction, rotor armature, armature identification, runtime geometry limits. |
| `user_guide/algorithms/dynamics.rst` | The six core algorithm pages (inverse_dynamics, aba, crba, minv, idsva, fdsva_so), one after the other as subsections. |
| `user_guide/performance/tuning.rst` | From benchmarks: per-host autotuning, launch-config autotuning and re-baking. |
| `user_guide/getting_started/troubleshooting.rst` | New: install and build errors, rebuilding after an upgrade, GPU memory, launch errors, accumulation and buffer lifetime. |

## Section anchors retired on pages that stayed

The page is still built, so no redirect stands at its path. The assembler keeps each old id on
the page: in front of the section that replaced it, or, when the section went to another page,
at the top of the page with a script that forwards the fragment.

| Page | Old anchor | Now at |
|---|---|---|
| `user_guide/getting_started/compatibility.rst` | `#build-cost` | `user_guide/getting_started/compatibility.rst` (`#known-limitations`) |
| `user_guide/getting_started/compatibility.rst` | `#captured-cuda-graphs-torch` | `user_guide/getting_started/compatibility.rst` (`#known-limitations`) |
| `user_guide/getting_started/compatibility.rst` | `#differentiation` | `user_guide/getting_started/compatibility.rst` (`#known-limitations`) |
| `user_guide/getting_started/compatibility.rst` | `#operands` | `user_guide/getting_started/compatibility.rst` (`#known-limitations`) |
| `user_guide/getting_started/compatibility.rst` | `#runtime-contexts` | `user_guide/getting_started/compatibility.rst` (`#known-limitations`) |
| `user_guide/getting_started/installation.rst` | `#add-the-following-to-bashrc` | `user_guide/getting_started/installation.rst` (`#requirements`) |
| `user_guide/getting_started/installation.rst` | `#conda-environment` | `user_guide/getting_started/installation.rst` (`#conda-and-uv`) |
| `user_guide/getting_started/installation.rst` | `#docker-image` | `user_guide/getting_started/installation.rst` (`#containers`) |
| `user_guide/getting_started/installation.rst` | `#download-and-install-cuda` | `user_guide/getting_started/installation.rst` (`#requirements`) |
| `user_guide/getting_started/installation.rst` | `#header-only-use-cuda-power-users` | `user_guide/getting_started/installation.rst` (`#header-only-use`) |
| `user_guide/getting_started/installation.rst` | `#install-cuda-dependencies` | `user_guide/getting_started/installation.rst` (`#requirements`) |
| `user_guide/getting_started/installation.rst` | `#release-check` | `user_guide/getting_started/installation.rst` (`#source-install-for-contributors`) |
| `user_guide/getting_started/installation.rst` | `#runtime-requirements` | `user_guide/getting_started/installation.rst` (`#requirements`) |
| `user_guide/getting_started/installation.rst` | `#source-installation-development` | `user_guide/getting_started/installation.rst` (`#source-install-for-contributors`) |
| `user_guide/getting_started/installation.rst` | `#uv` | `user_guide/getting_started/installation.rst` (`#conda-and-uv`) |
| `user_guide/getting_started/migrating_to_0_7_6.rst` | `#world-fixed-loads` | `user_guide/python/mjx_convention.rst` (`#world-fixed-loads`) |
| `user_guide/getting_started/migrating_to_0_7_6.rst` | `#world-fixed-loads-on-the-three-handles` | `user_guide/python/mjx_convention.rst` (`#what-takes-a-world-fixed-load`) |
