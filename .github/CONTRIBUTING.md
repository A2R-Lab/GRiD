# Contributing to GRiD

The contributor guide (code and test expectations, the docs build pipeline,
licensing) is the site page
[Contributing to GRiD](https://a2r-lab.org/GRiD/docs/contribution_guidelines.html)
(source: [`docs/source/contributing/contribution_guidelines.rst`](../docs/source/contributing/contribution_guidelines.rst)).
This file covers only the GitHub-side mechanics.

## Setup

```bash
git clone --recursive https://github.com/A2R-Lab/GRiD.git
cd GRiD
bash install/base_install.sh && source .venv/bin/activate   # single `pip install -e .`
```

Add a backend extra (`pip install -e ".[jax]"` / `".[torch]"` / `".[all]"`) for
the Python-wrapper surface; `bash install/developer_install.sh` adds the
developer tooling (Pinocchio, docs, comparators). Tests, the signed
`gpu-proof.json` receipt and the receipt CI job are documented in the
[CUDA validation guide](https://a2r-lab.org/GRiD/docs/user_guide/tutorials/cuda_validation.html).

## Issues

Open a [GitHub issue](https://github.com/A2R-Lab/GRiD/issues) to report a bug
(include the robot URDF or its name, the backend, the GPU/CUDA/driver versions
and the exact command) or to discuss a substantial change before you start on
it. Algorithm or feature requests are welcome there too, as is a Python
reference implementation in `RBDReference` for any algorithm you would like to
see on the GPU.

## Branches

GRiD has three stages. Each may be ahead of the next.

| Stage | How it moves | What it promises |
|---|---|---|
| `dev` | a reviewed pull request | the CPU lane, the packaging jobs and the docs build pass |
| `main` | a maintainer merges `dev` | the GPU suite passes on the maintainers' primary GPU; the signed receipt `gpu-proof.json` matches the source |
| PyPI | a maintainer tags `main` | a fresh full receipt with no carried shards, and the installed-artifact gates of [`docs/RELEASING.md`](../docs/RELEASING.md) |

Open pull requests against `dev`. You do not need a GPU or a receipt for a
pull request into `dev`: historical receipts are checked for validity, while
current primary freshness is required for `main`. If you have a GPU, you can
add signed provisional evidence with your own GitHub SSH key:

```bash
make receipt-pr GITHUB_USER=your-login OUT=/tmp/grid-pr-new RECEIPT_BUDGET=30
```

Commit your source first and keep the checkout unchanged during the run.
The command runs four mandatory smoke cases (fixed, floating, mimic and
polynomial coupling) and admits additional small-robot compilation groups
within a 30–60 minute budget. A started group finishes even if the estimate
was low; the budget is not a hard deadline. Cold smoke can exceed it. Every
executed test must pass: an optional failure or unfinished smoke prevents a
successful receipt. No expected-skip baseline is learned from your machine.

Copy the reported `provisional.json` to `receipts/provisional.json` and commit
only that file after recording. CI verifies it using the base branch's code
and policy and your PR-author GitHub keys. An absent receipt is neutral: the
job succeeds with an explicit absence summary, not a GPU-validation claim.
An unknown architecture can provide evidence without becoming a supported
platform. Provisional evidence never replaces `gpu-proof.json`, a maintainer
refresh, or a release receipt. Fork code never runs automatically on a lab GPU.
The initial optional selection is conservatively all-stale; dependency-aware
narrowing is not implemented.

A maintainer reads the changes on `dev`, runs the stale-shard refresh on the
primary GPU, commits the refreshed receipt and merges `dev` into `main` with a
merge commit. Several pull requests can share one refresh. An urgent fix to
`main` goes on a `hotfix/` branch from `main`, receives the same refresh, is
merged into `main` and then into `dev`.

To use the latest reviewed code before it reaches `main`:

```bash
git clone --recursive --branch dev https://github.com/A2R-Lab/GRiD.git
cd GRiD
bash install/base_install.sh && source .venv/bin/activate
```

## Pull requests

- Target `dev`. A pull request opened against `main` from another branch is
  asked to change its base.
- Keep a PR focused: one change, with its motivation, implementation and
  validation results. The [PR template](PULL_REQUEST_TEMPLATE.md) is
  the checklist reviewers apply.
- Read [`CLAUDE.md`](../CLAUDE.md) first. It holds the durable engineering
  conventions (single-block / thread-invariant kernels, byte-identical codegen
  discipline, fix-don't-guard, Pinocchio-authoritative physics) that both AI
  agents and humans follow in this repo.
- Keep the two surfaces in agreement: every algorithm exists as a numpy
  oracle in `RBDReference` (validated against Pinocchio) and as generated CUDA
  (validated against that oracle). Preserve that invariant.
- Keep codegen byte-identical: a refactor that should not change emitted code
  must produce a byte-identical `grid.cuh` (regenerate before/after and
  `diff`). Never land a non-identical diff without a CUDA-equivalence sign-off.
- Do not edit `gpu-proof.json` or hardware receipts under `receipts/`
  (the only contributor exception is `receipts/provisional.json`). The receipt
  is refreshed by a maintainer when `dev` is merged into `main`; the
  [CUDA validation guide](https://a2r-lab.org/GRiD/docs/user_guide/tutorials/cuda_validation.html)
  explains the refresh.
- Peer libraries (`GLASS`, `RBDReference`, `URDFParser`) change in their own
  repositories; a GRiD PR then bumps the submodule pin to a commit available
  from those remotes.
- Commits: short single-line messages, no trailer footers; stage paths
  explicitly rather than `git add -A`.

## Code of conduct

This project follows the [Contributor Covenant](CODE_OF_CONDUCT.md). By
participating you are expected to uphold it.
