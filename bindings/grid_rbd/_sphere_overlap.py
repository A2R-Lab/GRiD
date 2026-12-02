"""CPU overlap diagnostics on a preview or verified consumer artifact."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

from grid_codegen.algorithms._collision import collision_spec_from_urdf
from grid_codegen.model_descriptor import descriptor_from_robot
from grid_codegen.sphere_overlap import analyze_sphere_overlaps
from ._built_geometry import _artifact_cover
from ._model import parse_model


def sphere_overlap_report(urdf_path, *, artifact=None, floating_base=None,
                          preview_sphere_resolution_m=None, seed=None,
                          named_poses=None, margin_m=None):
    """Inspect the public (finest) sphere cover at sampled GRiD configurations.

    Preview defaults to fixed base and 0.05 m. With a prepared consumer artifact,
    the base, sphere rows and active pair table come from that build. Recorded
    exclusions are included in the analysis and identified separately; they
    describe the original build even when requesting a new sampling. By default
    the seed and named poses are replayed from the artifact when available.
    Overlap at every sampled pose is evidence about these poses only.
    """
    source = Path(urdf_path)
    stored = {}
    identity = None
    if artifact is None:
        floating = False if floating_base is None else floating_base
        robot = parse_model(source, floating_base=floating)
        resolution = .05 if preview_sphere_resolution_m is None else preview_sphere_resolution_m
        if not 0 < resolution < float("inf"):
            raise ValueError("preview_sphere_resolution_m must be finite and positive")
        with TemporaryDirectory() as tmp:
            spec = collision_spec_from_urdf(robot, str(source), resolution, out_path=str(Path(tmp)/"cover.urdf"))
    else:
        if preview_sphere_resolution_m is not None:
            raise ValueError("a prepared artifact supplies its own sphere cover and resolution")
        options = artifact.meta["code_options"]
        floating = options.get("floating_base", False)
        if floating_base is not None and floating_base != floating:
            raise ValueError("floating_base differs from the prepared artifact")
        robot = parse_model(source, floating_base=floating, planar_base=options.get("planar_base", False))
        descriptor = descriptor_from_robot(robot, runtime_transform=options.get("runtime_transform", False))
        spec, resolution = _artifact_cover(artifact, source, descriptor, include_self_ranges=True)
        if spec is None:
            raise ValueError("artifact does not contain a sphere cover")
        stored = artifact.meta.get("sphere_overlap") or {}
        identity = dict(content_key=artifact.content_key, **artifact.meta["model_association"])
        if named_poses is None and "sampled_poses" in stored:
            named_poses = {name: stored["sampled_poses"][index]
                           for name, index in stored["named_poses"].items() if name not in ("zero", "midpoint")}
    excluded = stored.get("excluded_pairs", [])
    active_partners = set()
    for i, start, end in spec["self_cc_ranges"]:
        active_partners.add(i)
        active_partners.update(range(start, end + 1))
    if excluded:
        # Restore the sampled physical cover for the report. The baked table is
        # unchanged; its no-partner rows are identified separately.
        ranges = spec["self_cc_ranges"] + [(row["sphere_i"], row["sphere_j"], row["sphere_j"]) for row in excluded]
        spec = dict(spec, self_cc_ranges=sorted(map(tuple, ranges)))
    report = analyze_sphere_overlaps(robot, spec, seed=stored.get("seed", 0) if seed is None else seed,
                                     named_poses=named_poses, margin_m=margin_m)
    report.update(artifact_identity=identity, urdf_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  sphere_resolution_m=resolution, sphere_source="artifact" if artifact else "preview",
                  excluded_pairs=excluded,
                  spheres_without_active_partner=sorted(set(range(len(spec["anchor"]))) - active_partners))
    return report
