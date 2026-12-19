"""Independent oracle for the end-effector pose Hessian of the flagship cells.

This is the one place the CUDA suite reads the bindings package, and only the
flagship modules reach it. It lives outside ``cuda_harness.py`` so that their
shards carry ``bindings/grid_rbd`` as an input through this import and the other
CUDA shards do not.
"""
from dataclasses import replace
from pathlib import Path

from RBDReference.equivalents import build_adapter


def built_ee_hessian_oracle(spec, resolved, base_mode, build_dir):
    """Differentiate the geometry GRiD exports using independent Pinocchio FK."""
    from bs4 import BeautifulSoup
    from grid_rbd.conventions import built_geometry, kinematic_urdf

    # Read the same XML tree as URDFParser. Some simulator extensions (e.g.
    # Fetch's sensor:camera) have undeclared prefixes in the source asset.
    source = build_dir / "oracle-source.urdf"
    source.write_text(str(BeautifulSoup(Path(resolved.urdf_path).read_bytes(), "xml")))
    built = build_dir / "oracle-kinematics.urdf"
    built.write_text(kinematic_urdf(built_geometry(source)))
    # The export is the tree below the root. The adapter adds the free flyer
    # for floating cases; the caller keeps its inertial model for dynamics.
    return build_adapter(spec, replace(resolved, urdf_path=str(built)),
                         base_mode=base_mode, backend="pinocchio")
