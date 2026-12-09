Installation
============

GRiD is published on PyPI as ``grid-rbd`` for Linux x86-64 and CPython 3.10
to 3.13. One distribution holds the code generator, the ``grid-generate`` and
``grid-spherize`` command-line tools and the ``grid_rbd`` Python package with
its NumPy, JAX and PyTorch handles.

Install from PyPI
~~~~~~~~~~~~~~~~~

::

   python -m pip install grid-rbd

This is the base install. It requires NumPy, compiles no robot code and does
not touch a GPU. For the JAX or PyTorch handle, install
``"grid-rbd[jax]"``, ``"grid-rbd[torch]"`` or ``"grid-rbd[all]"``, and install
a CUDA build of that framework for your GPU yourself: the extras set only a
minimum framework version. Neither GRiD nor the extras install the NVIDIA
driver or the CUDA Toolkit.

On a platform without a matching wheel, pip builds the source distribution,
whose small Python extension needs a C++17 compiler.

GRiD is alpha software. A public interface may change between releases, always
with a `changelog <https://github.com/A2R-Lab/GRiD/blob/main/CHANGELOG.md>`_
entry and a migration step (:doc:`compatibility`).

Continue with :doc:`first_result`. :doc:`building_and_caching` covers the
build calls and the cache.

.. raw:: html

   <span id="runtime-requirements"></span>

Requirements
~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Activity
     - Requirements
   * - Import ``grid_codegen`` or generate ``grid.cuh``
     - Python 3.10 or later. No GPU and no ``nvcc``.
   * - First ``register_robot``, ``load_robot`` or ``warm_robot`` of a robot
     - The CUDA Toolkit's ``nvcc`` on ``PATH`` (the toolkit that matches your
       driver), a host C++ compiler and an NVIDIA GPU. The compute capability
       is read from ``nvidia-smi`` unless you pass ``cuda_arch=``.
   * - Later loads and every numeric method
     - A GPU of the architecture the library was built for. No ``nvcc``.
   * - ``backend="jax"`` or ``backend="torch"``
     - The matching extra and a CUDA build of the framework for your GPU
       architecture. We run ``jax[cuda12]`` and a cu128 torch wheel on a CUDA
       13.2 toolkit; ``jax[cuda13]`` and other torch wheels are outside the
       x86-64 receipt. A missing framework or a CPU-only jax is reported at
       ``register_robot`` time.
   * - Equivalence tests, the Pinocchio oracle, the documentation
     - The developer install (last section).

The primary test platform is Linux x86-64 (Ubuntu 24.04) with CUDA toolkit
13.2, driver |primary-driver| and |primary-gpu|. :doc:`compatibility` lists the
full environment. CUDA 12 toolkits are untested. Windows and macOS are not
supported. NVIDIA's `CUDA downloads page
<https://developer.nvidia.com/cuda-downloads>`_ has the toolkit installers.

The host compiler must accept C++17 (``g++ >= 7`` or ``clang++ >= 5``). With
the ``[torch]`` extra the per-robot library is compiled with the standard that
the installed torch's ATen headers demand, which is C++20 from torch 2.14 on.
That build needs an ``nvcc`` and a host compiler that accept C++20 (CUDA 12 or
later, ``g++ >= 10``). ``GRID_RBD_CXX_STD`` forces the standard.

.. raw:: html

   <span id="header-only-use-cuda-power-users"></span>

Header-only use
~~~~~~~~~~~~~~~

The second entry point uses no Python at run time. The generator emits one
self-contained ``grid.cuh`` per robot, which you include in your own CUDA
translation unit and build with ``nvcc``. It needs the ``grid-generate`` tool
to produce the header, and ``nvcc`` with a host compiler to build your kernel.

.. code-block:: shell

   pip install grid-rbd
   grid-generate robot.urdf -o grid.cuh      # -f for a floating base
   nvcc -arch=sm_90 $(python -m grid_codegen.nvcc_flags) my_kernel.cu  # GLASS linear algebra is vendored into the header

``python -m grid_codegen.nvcc_flags`` (or ``grid-generate --print-nvcc-flags``)
prints the flags the Python package and the tests compile generated headers
with: ``-std=c++17 -O3 -ftz=true -prec-div=false -prec-sqrt=false -fmad=true``.
:doc:`../cuda/codegen` has a minimal kernel and the validated example under
``examples/cuda/``.

.. raw:: html

   <span id="docker-image"></span>

Containers
~~~~~~~~~~

GRiD publishes ``ghcr.io/a2r-lab/grid:<version>`` and ``:latest`` after each
release. The image is ``nvidia/cuda:13.2.0-devel-ubuntu24.04`` with
``grid-rbd`` pinned to the release, ``jax[cuda12]``, a cu128 torch wheel and
the generated iiwa14 header at ``/opt/grid/iiwa14/grid.cuh``. Run it with the
NVIDIA Container Toolkit:

.. parsed-literal::

   docker run --rm -it --gpus all -v grid-cache:/var/cache/grid-rbd ghcr.io/a2r-lab/grid:\ |release|

The image's cache holds one compiled robot library: iiwa14 for sm_86, sm_89,
sm_90 and sm_120, compiled with the sm_120 launch configuration. For every
other robot, and for iiwa14 on another GPU, the first ``load_robot`` or
``register_robot`` in a container compiles for the host GPU and caches under
``GRID_RBD_CACHE_DIR`` (``/var/cache/grid-rbd``). Mount that directory as a
named volume, as above, to keep the cache across containers; Docker seeds an
empty named volume with the image's cache. The header-only path needs no
generation step:
``nvcc -arch=sm_90 $(python -m grid_codegen.nvcc_flags) -I /opt/grid/iiwa14 my_kernel.cu``
builds against the header in the image.

The image is built in CI without a GPU and no receipt exercises it. A separate
smoke test of the 0.5.3 image on an RTX 5090 (2026-10-19) passed iiwa14 inverse
dynamics against the CPU reference on NumPy, JAX and PyTorch, compilation of a
new robot, autograd and a cache-only reload in a fresh container. The other
embedded GPU architectures are not validated.

To build the image yourself, run this from the repository root.
``GRID_RBD_VERSION`` selects the PyPI version and ``GRID_ARCHS`` the compute
capabilities of the precompiled iiwa14 library.

.. parsed-literal::

   docker build -f install/docker/Dockerfile --build-arg GRID_RBD_VERSION=\ |release| -t grid:\ |release| .

For your own image, start from a CUDA ``-devel`` base that matches your toolkit
and target compute capability: ``nvcc`` and the CUDA headers must be in the
image, and the GPU driver comes from the host. Robot code is compiled at
``register_robot`` time, so run ``grid_rbd.precompile`` in the image build
(:doc:`building_and_caching`) if production must never compile. This recipe is
a starting point and is not tested in CI.

.. code-block:: dockerfile

   FROM nvidia/cuda:13.2.0-devel-ubuntu24.04
   RUN apt-get update && apt-get install -y --no-install-recommends \
           python3 python3-venv python3-pip g++ \
       && rm -rf /var/lib/apt/lists/*
   RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install grid-rbd
   ENV PATH="/opt/venv/bin:${PATH}"
   CMD ["bash"]

.. code-block:: shell

   docker build -t grid:dev .
   docker run --rm -it --gpus all grid:dev

.. raw:: html

   <span id="conda-environment"></span><span id="uv"></span>

Conda and uv
~~~~~~~~~~~~

``install/environment.yml`` creates a conda environment named ``grid`` with
Python 3.12, ``grid-rbd[jax,torch]`` pinned to the release, ``jax[cuda12]``
and a cu128 torch wheel. The CUDA Toolkit and the NVIDIA driver come from the
system.

.. code-block:: shell

   conda env create -f install/environment.yml
   conda activate grid

With `uv <https://docs.astral.sh/uv/>`_, the ``jax[cuda12]`` extra and the
torch index select the CUDA builds of the frameworks:

.. code-block:: shell

   uv venv .venv --python 3.12
   uv pip install --python .venv/bin/python "grid-rbd[jax,torch]" "jax[cuda12]"
   uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu128

Neither recipe is exercised on our test machine.

Bundled provenance
~~~~~~~~~~~~~~~~~~

Wheels and source distributions bundle the URDFParser and RBDReference Python
sources at GRiD's exact submodule commits, the GLASS headers and the launch
profiles. They do not resolve newer peer versions during installation. Inspect
the commit IDs and hashes with::

   from grid_codegen.resources import bundled_provenance
   print(bundled_provenance())

Third-party licenses are under ``grid_codegen/_data/licenses``. User URDF files
and the meshes they reference remain user-supplied. The checkout's example
robots and the optional foam checkout are not bundled.

.. raw:: html

   <span id="source-installation-development"></span>
   <span id="install-cuda-dependencies"></span>
   <span id="download-and-install-cuda"></span>
   <span id="add-the-following-to-bashrc"></span>
   <span id="release-check"></span>

Source install for contributors
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The repository holds its peer products (``GLASS``, ``RBDReference``,
``URDFParser``) as git submodules under ``external/``. Clone with
``--recursive`` and run the install script, which performs one
``pip install -e .`` into a local ``.venv`` and registers the command-line
tools:

.. code-block:: shell

    git clone --recursive https://github.com/A2R-Lab/GRiD.git
    cd GRiD
    bash install/base_install.sh
    source .venv/bin/activate

An editable install uses the checkout's generator, submodules, wrapper
template and launch profiles, so keep the checkout in place. The submodules
must be populated before the first generation. ``install/base_install.sh``
runs ``git submodule update --init --recursive`` itself; a bare
``pip install -e .`` on a non-recursive clone succeeds and then fails at the
first generation with a "GLASS submodule is missing" error that names the fix.
To choose the extras yourself:

.. code-block:: shell

   pip install -e ".[all]"

``main`` is the branch documented here. Reviewed changes land on ``dev``
before a maintainer verifies them on a GPU and merges them into ``main``.
``dev`` has passed the CPU tests and review but not the full GPU suite;
``main`` and the PyPI releases have.

.. code-block:: shell

    git clone --recursive --branch dev https://github.com/A2R-Lab/GRiD.git

The developer install adds what the equivalence tests and the documentation
need:

.. code-block:: shell

   bash install/developer_install.sh

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - It adds
     - Opt out or configure
   * - The GPU frameworks: the ``[all]`` extras, ``jax[cuda12]`` and a torch
       CUDA wheel from ``TORCH_INDEX_URL`` (default cu128)
     - ``SKIP_GPU_FRAMEWORKS=1``
   * - The Pinocchio oracle stack pinned at ``pin<4``, the Pinocchio
       second-order extension used as the oracle of the equivalence tests,
       the robot-description fixtures and the documentation tooling
     - ``PINOCCHIO_EQUIVALENCE_TIER`` selects the robot tier (only ``smoke``
       exists)
   * - ``frax`` for the benchmark column
     - ``SKIP_FRAX_INSTALL=1``
   * - CppADCodeGen, built into ``/usr/local`` with ``sudo make install``
     - ``SKIP_CPPADCG_INSTALL=1``
   * - On Debian and Ubuntu, through ``apt-get``: ``pkg-config``, ``g++``,
       ``cmake``, ``libeigen3-dev``, ``liburdfdom-headers-dev``,
       ``libcppad-dev``
     - None

The script computes ``PKG_CONFIG_PATH`` for the extension build from the
``pin`` wheel, so no manual configuration is required. The release checks that
maintainers run are in ``RELEASING.md``.
