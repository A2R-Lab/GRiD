Contributing to GRiD
====================

Open an issue to discuss substantial changes, then submit a focused pull
request with the motivation, implementation and validation results.
Be considerate and respectful in discussions and reviews.

.. _maintain-and-release:

Maintain and release
--------------------

Three documents cover maintaining GRiD and releasing it:

* The release runbook,
  `docs/RELEASING.md <https://github.com/A2R-Lab/GRiD/blob/main/docs/RELEASING.md>`__,
  holds the receipt admission rules, pause and resume, the installed-artifact
  gates and the publication steps.
* :doc:`cuda_validation` describes the test suites, the signed GPU receipt
  and its two policies.
* This page and
  `.github/CONTRIBUTING.md <https://github.com/A2R-Lab/GRiD/blob/main/.github/CONTRIBUTING.md>`__
  give the branch stages, the pull request rules and the provisional
  receipt.

.. _source-install-for-contributors:

Source install for contributors
-------------------------------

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
maintainers run are in ``docs/RELEASING.md``.

Branches and receipts
---------------------

GRiD has three stages, and each may be ahead of the next. ``dev`` collects
reviewed pull requests. ``main`` moves when a maintainer merges ``dev`` after
running the GPU suite on the primary GPU. PyPI moves when a maintainer tags
``main`` with a fresh full receipt.

Open pull requests against ``dev``. A pull request into ``dev`` needs the CPU
lane, the packaging jobs and the docs build to pass. It needs no GPU and no
new receipt. Historical receipts are checked for validity, not freshness.

If you have a GPU, you can attach provisional evidence:

#. Run ``make receipt-pr GITHUB_USER=your-login OUT=/tmp/grid-pr-new``. It
   signs with your GitHub SSH key. The complete smoke set is mandatory.
   Optional small-robot groups are admitted within a budget of 30 to 60
   minutes, and a started group finishes even when a cold build overruns its
   estimate. Every executed outcome must pass.
#. Copy the reported file to ``receipts/provisional.json`` and commit only
   that file.

CI verifies it with the base branch's verifier code and policy, bound to the
pull request author's keys. A missing provisional receipt is neutral.
Evidence from unknown hardware is not a support claim. No fork code runs
automatically on lab hardware. ``.github/CONTRIBUTING.md`` has the exact command and
the clean-checkout requirement.

Before ``main`` moves, a maintainer refreshes ``gpu-proof.json``. A release
needs one fresh full pass. The receipt system, its two policies and the
commands are on :doc:`cuda_validation`; the release procedure is
``docs/RELEASING.md``.

Code and tests
--------------

* Follow the surrounding Python and CUDA style. Use descriptive names and
  document public inputs, output shapes and conventions.
* Add regression tests for fixes and numerical checks for new algorithms.
  See :doc:`cuda_validation` for the CPU and GPU suites.
* Do not weaken tolerances or remove failing cases to make tests pass.
* For a new algorithm, follow :doc:`adding_an_algorithm`.
  Generated wrapper regions must be regenerated from their specifications,
  not edited by hand.
* Change peer libraries in their own repositories, then update GRiD's
  submodule pins to commits available from those remotes.

Documentation
-------------

Update the relevant guide and API documentation when behavior changes.
Use runnable examples and state limitations alongside the affected feature.
Documentation and website edits are outside the receipt fingerprint, so they
never require a GPU run.

The site is Sphinx (``pydata_sphinx_theme``) under ``docs/source/`` plus the
cover page under ``docs/landing/``:

* Homepage text and first-screen navigation: ``docs/source/index.rst``.
* Installation, Python, algorithm and CUDA pages: ``docs/source/user_guide/``.
  API pages and the support matrix: ``docs/source/api_reference/``. Validation,
  benchmark and generator pages: ``docs/source/contributing/``.
* Add a new page to the nearest ``.. toctree::`` so Sphinx includes it. When a
  page moves or is merged, add its old path to ``docs/site_moves.json``
  (read by ``docs/build_site.py``) so published links keep working. When a
  section is renamed or leaves a page that stays, add its old id to
  ``retired_anchors`` in the same file; the assembler keeps the id on the
  page. Do not write ``raw:: html`` anchor spans in a page.
* The navigation logo is ``docs/source/_static/a2r_lab.png`` (configured in
  ``docs/source/conf.py``); theme assets such as the favicon and
  ``custom.css`` live under ``docs/source/_static/``. Put figures next to the
  page that uses them or under ``_static``.

Build exactly what the GitHub Pages workflow (``.github/workflows/gh-pages.yml``)
builds, from the repository root; developer installs already include the
documentation dependencies (``docs/requirements.txt``):

.. code-block:: bash

   .venv/bin/python -m unittest discover -s docs -p 'test_site.py'
   .venv/bin/python -m sphinx -b html -W --keep-going docs/source docs/build/html
   .venv/bin/python docs/build_site.py          # cover + /docs + legacy redirects -> docs/build/site
   .venv/bin/python docs/check_site.py docs/build/site
   .venv/bin/python -m http.server -d docs/build/site 8000   # preview at http://localhost:8000

Keep the strict build warning-free; the workflow treats warnings as errors.

Writing style
~~~~~~~~~~~~~

Write documentation the way the GRiD, MPCGPU and GATO papers are written.
Use plain declarative sentences of one idea each, "we" for what the project
does and the imperative for instructions. State a claim once, with its number,
and put caveats in their own sentences. Use one name per thing throughout.
Avoid em-dashes, arrows in prose, capitalised emphasis, bold lead-ins, emoji,
exclamation marks, rhetorical questions and filler such as "simply", "note
that" or "importantly". Describe current behaviour as fact; dates, decision
records and the history of a change belong in the changelog or in
``docs/design_history/``.

License
-------

GRiD software contributions are licensed under the repository's MIT license.
The landing-page design attribution and its CC BY-SA 4.0 terms are recorded
in the website footer.
