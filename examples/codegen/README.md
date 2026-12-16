# Generating `grid.cuh`

`grid-generate` writes the CUDA header for a URDF. It is installed with
`grid-rbd`, and `python -m grid_codegen.cli` is the same program. Use it when
the header itself is what you need, to compile into your own controller,
planner or simulator. `examples/cuda/` shows how a CUDA program consumes the
header.

Run the commands from the repository root. The two URDFs are also in the
wheel: `python -c "import grid_rbd; print(grid_rbd.example_urdf('iiwa14'))"`
prints the path of the installed copy.

| Header | Command |
|---|---|
| Fixed-base arm, end-effector methods on a named frame | `grid-generate grid_assets/robots/iiwa14.urdf -t iiwa_joint_ee -o grid.cuh` |
| Floating-base quadruped, dynamics only | `grid-generate grid_assets/robots/go2.urdf -f --algorithm-list dynamics -o grid.cuh` |
| Floating-base quadruped, end-effector pose and its derivatives | `grid-generate grid_assets/robots/go2.urdf -f --algorithm-list kinematics-derivatives -o grid.cuh` |
| Two-tier self-collision check from the URDF collision geometry | `grid-generate grid_assets/robots/iiwa14.urdf -c --collision-res 0.1,0.05 -o grid.cuh` |
| Runtime inertia and joint-origin tables | `grid-generate grid_assets/robots/iiwa14.urdf --runtime-inertia --runtime-transform -o grid.cuh` |
| One kernel: the state derivative of the torque regressor | `grid-generate grid_assets/robots/iiwa14.urdf --algorithm-list inverse_dynamics_regressor_gradient -o grid.cuh` |

`--algorithm-list` takes algorithm names (`inverse_dynamics,minv`) or a
profile (`dynamics`, `dynamics-core`, `dynamics-gradients`, `kinematics`,
`kinematics-derivatives`, `all`), comma-separated. A short list is what keeps
a large robot's build inside memory. `grid-generate --help` lists every
option, and `grid-generate --print-nvcc-flags` prints the flags to compile the
header with.

`test/test_codegen_examples.py` runs every command in this table.

## What the command line does not express

`generate_multi_target.py` bakes a batch of position targets, each a joint
frame and an offset in that frame, and generates `multi_target_position` and
`multi_target_position_gradient`, which evaluate all of them in one launch.
The targets are a list, so this option is reached through the Python
generator:

```bash
python examples/codegen/generate_multi_target.py --output grid.cuh
```

The debugging aids `print_grid.py` and `print_reference_values.py`, which
print every kernel's output and the reference values for a URDF, are in
`tools/`.
