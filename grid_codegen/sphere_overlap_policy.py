"""Apply the sampled sphere-overlap policy to the emitted fine sphere tier."""
import hashlib
from collections.abc import Mapping
import warnings

import numpy as np


def overlap_input_identity():
    """Track CPU reference FK and the numeric sampler used to decide exclusions."""
    from .resources import package_dir

    package = package_dir("RBDReference")
    digest = hashlib.sha256()
    for path in sorted(package.glob("*.py")):
        digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return {"reference_sha256": digest.hexdigest(), "numpy_version": np.__version__}


def overlap_options(exclude, named_poses=None, margin_m=None):
    """Return JSON-stable explicitly requested options for preparation and replay."""
    if type(exclude) is not bool:
        raise TypeError("exclude_always_overlapping must be bool")
    result = {}
    if exclude:
        result["exclude_always_overlapping"] = True
    if named_poses is not None:
        if not isinstance(named_poses, Mapping) or not all(isinstance(k, str) for k in named_poses):
            raise ValueError("overlap_named_poses must map names to configurations")
        result["overlap_named_poses"] = {k: np.asarray(named_poses[k], dtype=float).tolist()
                                         for k in sorted(named_poses)}
    if margin_m is not None:
        margin_m = float(margin_m)
        if not np.isfinite(margin_m) or margin_m < 0:
            raise ValueError("overlap_margin_m must be finite and nonnegative")
        result["overlap_margin_m"] = margin_m
    return result


def apply_overlap_policy(robot, spec, *, exclude=False, named_poses=None, margin_m=None):
    fine = spec["tiers"][-1] if spec and "tiers" in spec else spec
    if fine is None or "pb" in fine:
        if exclude or margin_m is not None or named_poses is not None:
            raise ValueError("sphere-overlap options require a sphere collision cover")
        return spec, None

    from .sphere_overlap import analyze_sphere_overlaps
    report = analyze_sphere_overlaps(robot, fine, named_poses=named_poses, margin_m=margin_m)
    always = report["always_overlapping_pairs"]
    for row in always:
        warnings.warn(
            f"Sphere {row['sphere_i']} ({row['link_i']}) and sphere {row['sphere_j']} "
            f"({row['link_j']}) overlap at every one of {report['pose_count']} sampled "
            f"poses; largest clearance {row['max_clearance_m']:.9g} m.",
            UserWarning, stacklevel=3,
        )
    report["excluded_pairs"] = always if exclude else []
    report["spheres_without_active_partner"] = report["spheres_without_eligible_partner"]
    if not (exclude and always):
        return spec, report

    # Coarse tiers are conservative rejection filters. Removing a coarse pair
    # could hide an active fine pair on those anchors; only filter the fine table.
    omitted = {(r["sphere_i"], r["sphere_j"]) for r in always}
    ranges = []
    active = set()
    for i, first, last in fine["self_cc_ranges"]:
        start = first
        for j in range(first, last + 1):
            if (i, j) in omitted:
                if start < j:
                    ranges.append((i, start, j - 1))
                start = j + 1
            else:
                active.update((i, j))
        if start <= last:
            ranges.append((i, start, last))
    report["spheres_without_active_partner"] = sorted(set(range(len(fine["anchor"]))) - active)
    filtered = dict(fine, self_cc_ranges=ranges)
    if "tiers" in spec:
        return dict(spec, tiers=[*spec["tiers"][:-1], filtered]), report
    return filtered, report
