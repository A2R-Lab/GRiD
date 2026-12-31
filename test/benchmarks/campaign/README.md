# The December 21, 2026 campaign, offline

GRiD 0.7.7 against its peers on one RTX 5090. Two commands, neither of which installs, builds or times anything.

**Rebuild the published tables from the raw records.** Standard library and `zstd` only.

```bash
python test/benchmarks/campaign/verify_archive.py <timed-dec21> <fair-dec20>
```

`archive.lock.json` pins every input. The archive itself (raw records, tables, qualification packet) is not in
this repository.

**Check the environments.** `environments.lock.json` names the wheel, the packages, the source commits and
MuJoCo's library for each of the three interpreters. They are separate because cuSADi2 needs CUDA 13 and
Pinocchio 4, while GRiD's oracle needs Pinocchio 3.

```bash
python test/benchmarks/campaign/environments.py --wheel <grid_rbd-0.7.7 wheel> \
    --python main=<python> --python cusadi2=<python> --python pin_casadi=<python>
```

| Interpreter | Runs | Source of the environment |
|---|---|---|
| `main` | GRiD native and JAX, both Pinocchio paths, MJX, MuJoCo Warp, BARD, cuRobo, Frax | `install/developer_install.sh`, then the listed versions; BARD and cuRobo from the listed commits |
| `cusadi2` | cuSADi2 plans and its JAX front end | `uv sync --frozen --extra jax --extra examples` in a cuSADi2 checkout at the listed commit |
| `pin_casadi` | Exports Pinocchio's CasADi functions | conda-forge, the listed versions |

These environments were read back from the machine that ran the campaign. Nobody has rebuilt them from
scratch, and the PyTorch nightly in `main` may no longer be downloadable.
