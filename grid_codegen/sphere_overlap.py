"""Sample self-clearance of one generated sphere tier using GRiD reference FK."""
from collections.abc import Mapping
from numbers import Integral

import numpy as np

from .model_descriptor import descriptor_from_robot


def _sample_poses(descriptor, seed, named_poses):
    """Sample independent joint coordinates. Mimics follow their GRiD leaders."""
    rng = np.random.default_rng(seed)
    poses = np.zeros((66, descriptor["nq"]), dtype=np.float64)
    held = []
    quaternion_starts = []
    for joint in descriptor["joints"]:
        i = joint["q_start"]
        if i is None:
            continue
        kind = joint["kind"]
        if kind in ("floating", "spherical"):
            i += 3 if kind == "floating" else 0
            quaternion_starts.append(i)
            poses[:, i + 3] = 1.
            if kind == "spherical":
                quat = rng.normal(size=(64, 4))
                poses[2:, i:i+4] = quat / np.linalg.norm(quat, axis=1)[:, None]
            continue
        lo, hi = joint["limits"]["position"] or (None, None)
        if lo is None or hi is None:
            if kind == "prismatic":
                # A one-sided limit can exclude zero. Hold the nearest legal value.
                value = max(0., lo) if lo is not None else min(0., hi or 0.)
                poses[1:, i] = value
                held.append(joint["name"])
                continue
            if lo is None and hi is None:
                lo, hi = -np.pi, np.pi
            elif lo is None:
                lo = hi - 2*np.pi
            else:
                hi = lo + 2*np.pi
        poses[1, i] = (lo + hi) / 2
        poses[2:, i] = rng.uniform(lo, hi, 64)

    named = {"zero": 0, "midpoint": 1}
    if named_poses is not None and not isinstance(named_poses, Mapping):
        raise ValueError("named_poses must map names to configurations in GRiD order")
    extra = []
    for name, value in (named_poses or {}).items():
        if not isinstance(name, str) or not name or name in named:
            raise ValueError(f"invalid or reserved pose name: {name!r}")
        q = np.asarray(value, dtype=np.float64)
        if q.shape != (descriptor["nq"],) or not np.all(np.isfinite(q)):
            raise ValueError(f"{name}: expected {descriptor['nq']} finite position coordinates")
        for i in quaternion_starts:
            if not np.isclose(np.linalg.norm(q[i:i+4]), 1., rtol=1e-6, atol=1e-8):
                raise ValueError(f"{name}: expected a unit quaternion in GRiD order (xyzw)")
        named[name] = len(poses) + len(extra)
        extra.append(q)
    return (np.vstack([poses, *extra]) if extra else poses), named, held


def _sphere_values(values):
    """Match the emitted nine-significant-digit float32 literals, then use fp64 FK."""
    from .algorithms._collision import _c_float_literal
    return np.asarray([_c_float_literal(x)[:-1] for x in values], dtype=np.float32).astype(np.float64)


def analyze_sphere_overlaps(robot, spec, *, seed=0, named_poses=None, margin_m=None):
    """Return sampled clearances in metres for one tier's eligible pairs.

    The first two poses are neutral (including zero scalar joints) and joint-limit
    midpoints. The next 64 are seeded, followed by any user-named configurations.
    A negative gap denotes physical overlap of the baked spheres. A supplied
    nonnegative margin additionally reports near pairs and the fraction below
    that margin. It never changes the always-overlapping set.
    """
    from RBDReference import RBDReference

    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if margin_m is not None:
        margin_m = float(margin_m)
        if not np.isfinite(margin_m) or margin_m < 0:
            raise ValueError("margin_m must be finite and nonnegative")
    descriptor = descriptor_from_robot(robot)
    poses, named, held = _sample_poses(descriptor, int(seed), named_poses)
    anchors = np.asarray(spec["anchor"], dtype=int)
    n = len(anchors)
    offsets = _sphere_values(spec["offset"]).reshape(n, 3)
    radii = _sphere_values(spec["radius"])
    if (len(radii) != n or np.any(~np.isfinite(offsets)) or np.any(~np.isfinite(radii))
            or np.any(radii < 0) or np.any(anchors < 0) or np.any(anchors >= descriptor["nb"])):
        raise ValueError("invalid collision sphere anchor, offset or radius")
    # Use the same pair order and eligibility as the actual emitted CUDA list.
    ranges = spec["self_cc_ranges"]
    n_pairs = sum(end - start + 1 for _, start, end in ranges)
    pi = np.empty(n_pairs, dtype=np.intp)
    pj = np.empty_like(pi)
    pos = 0
    for i, start, end in ranges:
        if not 0 <= i < start <= end < n:
            raise ValueError("invalid sphere pair range in self_cc_ranges")
        stop = pos + end - start + 1
        pi[pos:stop] = i
        pj[pos:stop] = np.arange(start, end + 1)
        pos = stop
    min_gap = np.full(n_pairs, np.inf)
    max_gap = np.full(n_pairs, -np.inf)
    overlaps = np.zeros(n_pairs, dtype=int)
    within_margin = np.zeros_like(overlaps)
    radius_sums = radii[pi] + radii[pj]
    named_gaps = {}
    pose_name = {i: name for name, i in named.items()}
    if n_pairs:
        reference = RBDReference(robot)
        for k, q in enumerate(poses):
            if descriptor["floating_base"]:
                # All distances are invariant under the common world transform.
                # Evaluate in root coordinates even when named poses have a large
                # translation, retaining the original q in the report for replay.
                q = q.copy()
                q[:7] = (0, 0, 0, 0, 0, 0, 1)
            transforms = np.asarray(reference._world_transforms(q))[anchors]
            centres = (transforms[:, :3, :3] @ offsets[..., None])[..., 0] + transforms[:, :3, 3]
            gaps = np.linalg.norm(centres[pi] - centres[pj], axis=1) - radius_sums
            if not np.isfinite(gaps).all():
                raise ValueError(f"non-finite self-clearance at pose {k}")
            np.minimum(min_gap, gaps, out=min_gap)
            np.maximum(max_gap, gaps, out=max_gap)
            overlaps += gaps < 0
            if margin_m is not None:
                within_margin += gaps < margin_m
            if k in pose_name:
                named_gaps[pose_name[k]] = gaps

    rows, always = [], []
    bodies = descriptor["bodies"]
    for p in np.flatnonzero((overlaps > 0) | (within_margin > 0)):
        i, j = pi[p], pj[p]
        row = dict(sphere_i=int(i), sphere_j=int(j), link_i=bodies[anchors[i]]["name"],
                   link_j=bodies[anchors[j]]["name"], min_clearance_m=float(min_gap[p]),
                   max_clearance_m=float(max_gap[p]), overlap_fraction=float(overlaps[p] / len(poses)),
                   named_clearance_m={name: float(gaps[p]) for name, gaps in named_gaps.items()})
        if margin_m is not None:
            row["below_margin_fraction"] = float(within_margin[p] / len(poses))
        rows.append(row)
        if overlaps[p] == len(poses):
            always.append(row)
    has_partner = np.zeros(n, dtype=bool)
    has_partner[pi] = True
    has_partner[pj] = True
    return dict(schema_version=1, seed=int(seed), pose_count=len(poses), sampled_poses=poses.tolist(),
                named_poses=named, held_prismatic_joints=held, eligible_pair_count=n_pairs,
                spheres_without_eligible_partner=np.flatnonzero(~has_partner).tolist(),
                margin_m=margin_m, pairs=rows, always_overlapping_pairs=always, artifact_identity=None)
