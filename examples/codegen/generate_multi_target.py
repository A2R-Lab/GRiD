"""Generate a header with a baked batch of position targets.

``multi_target_batch`` is a list of targets, each a joint frame
(``anchor_jid``) and an offset in that frame. The header then holds
``multi_target_position`` and ``multi_target_position_gradient``, which
evaluate every target in one launch. ``grid-generate`` has no flag for a list
of targets, so this option goes through the Python generator.

Run: python examples/codegen/generate_multi_target.py --output grid.cuh
"""
import argparse

import grid_rbd
from grid_codegen import GRiDCodeGenerator
from URDFParser import URDFParser

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--output", default="grid.cuh")
args = parser.parse_args()

robot = URDFParser().parse(grid_rbd.example_urdf("iiwa14"), floating_base=False)
leaf = int(robot.get_leaf_nodes()[0])
targets = [{"anchor_jid": leaf, "offset": (0.0, 0.0, 0.0)},        # the end-effector frame origin
           {"anchor_jid": leaf, "offset": (0.03, -0.02, 0.05)},    # a tool point in that frame
           {"anchor_jid": 3, "offset": (0.0, 0.0, 0.0)}]           # the frame of joint 3

GRiDCodeGenerator(robot, FILE_NAMESPACE="grid").gen_all_code(output_path=args.output, multi_target_batch=targets)

header = open(args.output).read()
assert f"NUM_MULTI_TARGETS = {len(targets)}" in header and "multi_target_position_gradient" in header
print(f"wrote {args.output} with {len(targets)} baked targets")
