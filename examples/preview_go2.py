"""Inspect the packaged go2 on CPU with no CUDA build."""
from grid_rbd import example_urdf
from grid_rbd.conventions import built_geometry

model = built_geometry(example_urdf("go2"), preview_sphere_resolution_m=0.075)
desc = model["descriptor"]
print(desc["nq"], desc["nv"], len(model["spheres"]))
