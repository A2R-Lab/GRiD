"""W3 Component D (data-prep half) — foam spherized-URDF parsing + the FLANGE anchor
mapping + self-collision ranges for `grid_collision`.

These are the pure-Python helpers that turn a foam-spherized URDF into a sphere batch
descriptor compatible with `_multitarget.build_target_batch` (W1b/W2a). They are
deliberately DECOUPLED from the codegen/cli/registry wiring (the `grid_collision`
namespace emitter + `--collision` flag co-land later with the W1b.3/W2a.3 registration),
so the ⚠FLANGE mapping — the #1 silent-wrong-frame hazard — can be unit-tested standalone
against real GRiD robots WITHOUT the (heavy, optional) foam toolchain.

KEY DIFFERENCE from HJCD's `foam_spheres.py`: GRiD binds each sphere to ITS OWN GRiD frame
(the `s_Xworld` joint slot), resolved through GRiD's URDFParser — NOT foam's actuated-joint
count and NOT HJCD's URDF-ordinal table. A sphere is orientation-free, so a sphere on a
WELDED (fixed-joint) frame reduces to its nearest MOVABLE ancestor joint with a constant
PRE-COMPOSED offset (`offset_parent = (T_parent<-welded @ [offset_local,1])[:3]`) — no
fixed-anchor `s_Xworld` slot required. `T_parent<-welded` is GRiD's OWN post-`remove_fixed_
joints` transform (`Fixed_Joint.get_transformation_matrix_hom()`), keeping GRiD's baked FK
the single source of truth.
"""
import xml.etree.ElementTree as ET
from pathlib import Path

import warnings

from ._cost_hessian import GRAM_INDICES
import numpy as np


def _c_float_literal(v):
    """Format a float as a valid C++ `float` literal. `"{:.9g}".format(1000.0)` yields "1000"
    (no decimal point), so a bare "f" suffix parses as a user-defined literal and the compile
    fails -- ensure a '.'/'e' is present before appending the suffix (integer-valued radii are
    legal spherizer inputs)."""
    s = "{:.9g}".format(float(v))
    if not any(c in s for c in ".eEnN"):   # integer-valued (also guards inf/nan spelled out)
        s += ".0"
    return s + "f"


# --------------------------------------------------------------------------- foam parse
def resolve_spherized_urdf(value, source_urdf):
    """Resolve an explicit sphere model or the sole named preset, foam.

    No downloads or implicit substitutions. The optional foam checkout is
    not bundled by GRiD; an unavailable preset requests an explicit path.
    """
    if value == 'foam':
        root = Path(__file__).resolve().parents[2]
        path = root / 'external/foam/assets/panda/smaller_panda_spherized.urdf'
        if not path.is_file():
            raise ValueError('foam preset is not installed in this checkout; pass the explicit path to your foam sphere URDF')
    else:
        path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f'Spherized URDF not found: {path}')
    validate_sphere_model(source_urdf, path)
    return path


# Shared wording for the margin and self-toggle parameters of every config_free (G7/G10, HJCD asks
# 2026-10-13, shipped 0.6.0). The margin never touches collision_distance, normals or the cost
# gradients: those keep the geometric signed clearance, and collision_cost applies its own margin.
MARGIN_PARAM_DOC = "margins supplies environment_margin and self_margin in metres; a scalar applies to both (default 0)"
CHECK_SELF_PARAM_DOC = "check_self = false skips the baked self-pair ranges (environment only; default true)"
MARGIN_NOTE = ("A hit iff raw clearance is below its corresponding margin (exact contact is free). "
               "Both values must be finite and nonnegative; make_collision_margins validates on the host. "
               "Self pairs inflate only one member; collision_distance and cost derivatives are untouched.")


def base_chain_links(urdf_root):
    """Links with no movable ancestor: every root link (the child of no joint) and whatever hangs
    from a root through fixed joints only. Spheres on these links never move, and the generator
    drops them at bake time (sphere_anchor_frames returns the SKIP sentinel for them)."""
    joints = urdf_root.findall('joint')
    children = {j.find('child').get('link') for j in joints}
    base = {l.get('name') for l in urdf_root.findall('link')} - children
    grew = True
    while grew:
        grew = False
        for j in joints:
            if j.get('type') == 'fixed' and j.find('parent').get('link') in base \
                    and j.find('child').get('link') not in base:
                base.add(j.find('child').get('link'))
                grew = True
    return base


def validate_sphere_model(source, spheres):
    """Reject omitted links, non-spheres and mismatched kinematic frames.

    A link with no movable ancestor (the base chain) may be left out of the spherized file or
    carry no collision element; the validator warns and accepts, because the generator drops
    base spheres at bake time anyway (V2, HJCD-IK 2026-10-13). Every other link keeps the strict
    rule: present, same kinematic frame, spheres only, not empty when the source has geometry."""
    a, b = ET.parse(source).getroot(), ET.parse(spheres).getroot()
    base = base_chain_links(a)
    def joints(root):
        def vector(j, tag, attr, default):
            e = j.find(tag)
            return tuple(float(v) for v in (e.get(attr, default) if e is not None else default).split())
        return {j.get('name'): (j.get('type'), j.find('parent').get('link'),
                j.find('child').get('link'), vector(j, 'origin', 'xyz', '0 0 0'),
                vector(j, 'origin', 'rpy', '0 0 0'), vector(j, 'axis', 'xyz', '1 0 0'),
                tuple(sorted(j.find('mimic').attrib.items())) if j.find('mimic') is not None else ())
                for j in root.findall('joint')}
    ja, jb = joints(a), joints(b)
    # a fixed joint inside the base chain may be absent with its link; every joint present must match
    tolerated = {n for n, v in ja.items() if v[0] == 'fixed' and v[2] in base}
    if set(jb) - set(ja) or any(jb.get(n, ja[n] if n in tolerated else None) != ja[n] for n in ja):
        raise ValueError('Spherized URDF kinematic frames do not match the source URDF')
    names = {l.get('name') for l in a.findall('link')}
    b_names = {l.get('name') for l in b.findall('link')}
    if (b_names - names) or (names - b_names) - base:
        raise ValueError('Spherized URDF link set does not match source URDF')
    for name in sorted((names - b_names) & base):
        warnings.warn(f"Spherized URDF leaves out {name}; it has no movable ancestor and its spheres "
                      "would be dropped at bake time", UserWarning, stacklevel=2)
    for link in b.findall('link'):
        for col in link.findall('collision'):
            geom = col.find('geometry')
            if geom is None or len(geom) != 1 or geom[0].tag != 'sphere':
                raise ValueError('Spherized URDF must contain sphere-only collision geometry')
    parsed = parse_spherized_urdf(spheres)
    for link in a.findall('link'):
        name = link.get('name')
        if link.findall('collision') and not parsed.get(name) and name in b_names:
            if name in base:
                warnings.warn(f"Spherized URDF carries no spheres for {name}; it has no movable ancestor "
                              "and its spheres would be dropped at bake time", UserWarning, stacklevel=2)
            else:
                raise ValueError(f"Spherized URDF omits collision geometry for {name}")
    for rows in parsed.values():
        if any(not np.isfinite(row).all() or row[3] <= 0 for row in rows):
            raise ValueError('Spherized URDF contains invalid spheres')


def rebind_sphere_model(spheres, target, out_path, fidelity=True):
    """Re-attach a sphere model to another URDF of the same robot (V1, HJCD-IK 2026-10-13).

    Each sphere keeps its offset in its parent link's frame and is attached to the target
    URDF's link of the same name, so its world placement follows the target's kinematics;
    the source model's world placements are not preserved. The result replaces the target's
    `<collision>` elements, is validated strictly against the target, and carries a provenance
    comment: the source and target digests, a fidelity line against the target's collision
    geometry (when its meshes resolve) and the content hash of the body that follows it.
    A link that carries spheres in the source but does not exist in the target is an error.
    Returns the provenance as a dict."""
    import hashlib
    spheres, target, out_path = Path(spheres), Path(target), Path(out_path)
    if out_path.resolve() in (spheres.resolve(), target.resolve()):
        raise ValueError('rebind: --out must be a new file')
    model = parse_spherized_urdf(spheres)
    tree = ET.parse(target)
    root = tree.getroot()
    links = {l.get('name'): l for l in root.findall('link')}
    missing = sorted(set(model) - set(links))
    if missing:
        raise ValueError(f"rebind: the sphere model carries spheres for links the target URDF does not have: {missing}")
    total = 0
    for name, link in links.items():
        for col in link.findall('collision'):
            link.remove(col)
        for (x, y, z, r) in model.get(name, []):
            col = ET.SubElement(link, 'collision')
            o = ET.SubElement(col, 'origin')
            o.set('xyz', '{:.9g} {:.9g} {:.9g}'.format(x, y, z))
            o.set('rpy', '0 0 0')
            g = ET.SubElement(col, 'geometry')
            sp = ET.SubElement(g, 'sphere')
            sp.set('radius', '{:.9g}'.format(r))
            total += 1
    body = ET.tostring(root, encoding='unicode')
    out_path.write_text(body)
    validate_sphere_model(target, out_path)
    provenance = {
        'source': spheres.name, 'source_sha256': hashlib.sha256(spheres.read_bytes()).hexdigest(),
        'target': target.name, 'target_sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
        'spheres': total, 'links': sum(1 for n in links if model.get(n)),
        'content_sha256': hashlib.sha256(body.encode()).hexdigest(),
    }
    line = 'fidelity: not measured'
    if fidelity:
        try:
            from ..spherize import fidelity_report
            rows = [r for r in fidelity_report(target, out_path) if 'unresolved' not in r]
            if rows:
                provenance['bulge_max_m'] = max(r['bulge_max_m'] for r in rows)
                provenance['uncovered_surface_fraction_max'] = max(r['uncovered_surface_fraction'] for r in rows)
                line = ('fidelity against the target collision geometry: bulge_max {:.4f} m, '
                        'uncovered_surface_max {:.2%} over {} links'.format(
                            provenance['bulge_max_m'], provenance['uncovered_surface_fraction_max'], len(rows)))
            else:
                line = 'fidelity: no target collision geometry resolved'
        except Exception as exc:   # the report needs trimesh and resolvable meshes; the rebind does not
            line = f'fidelity: not measured ({type(exc).__name__}: {exc})'
    provenance['fidelity'] = line
    header = ('<!-- grid-spherize rebind: spheres of {source} (sha256 {source_sha256}) re-attached by link name to '
              '{target} (sha256 {target_sha256}); {spheres} spheres on {links} links; {fidelity}; '
              'content sha256 {content_sha256} -->\n').format(**provenance)
    out_path.write_text(header + body)
    return provenance


def parse_spherized_urdf(path):
    """foam output: per link, one `<collision><geometry><sphere radius/></geometry>
    <origin xyz/></collision>` per sphere (center in the LINK frame; rpy irrelevant for a
    sphere). Returns `{link_name: [(x, y, z, radius), ...]}` in URDF document order."""
    root = ET.parse(path).getroot()
    out = {}
    for link in root.findall("link"):
        name = link.get("name")
        spheres = []
        for col in link.findall("collision"):
            sph = col.find("geometry/sphere")
            if sph is None:
                continue
            r = float(sph.get("radius"))
            origin = col.find("origin")
            xyz = (origin.get("xyz", "0 0 0") if origin is not None else "0 0 0").split()
            x, y, z = (float(v) for v in xyz)
            spheres.append((x, y, z, r))
        if spheres:
            out[name] = spheres
    return out


def urdf_joint_tree(path):
    """Parse the URDF's native joint tree (retained in foam's spherized output). Returns
    `{child_link_name: joint_name}` — the bridge from a foam sphere's LINK to the GRiD
    Fixed_Joint (matched by joint name) when that link is welded and has no movable joint."""
    root = ET.parse(path).getroot()
    child_to_joint = {}
    for joint in root.findall("joint"):
        child = joint.find("child")
        if child is not None:
            child_to_joint[child.get("link")] = joint.get("name")
    return child_to_joint


# --------------------------------------------------------------------------- FLANGE mapping
def sphere_anchor_frames(robot, link_names, urdf_path):
    """⚠FLANGE crux. Map each foam link name -> `(anchor_jid, T_compose)` where `anchor_jid`
    is the GRiD movable-joint slot in `s_Xworld` and `T_compose` (4x4) carries the sphere's
    LOCAL offset into that anchor's frame (identity for a movable link; the fixed transform
    for a welded frame). A sphere at local `r` extracts at world `X_world[anchor] @ T_compose
    @ [r, 1]`.

    Resolution per link:
      * MOVABLE link  -> the joint whose child IS this link (`get_joints_by_child_name`);
        `T_compose = I`.
      * WELDED frame  -> the URDF joint feeding this link (by child-link name) matches a GRiD
        `Fixed_Joint` by NAME; anchor = that fixed joint's re-parented movable joint
        (`get_parent()` -> movable joint id), `T_compose = Fixed_Joint.get_transformation_
        matrix_hom()` (GRiD's post-removal parent-movable -> welded transform).
      * ROOT/WORLD frame (fed by NO joint at all, or a fixed joint welded to world parent -1)
        -> `(-1, I)` SKIP sentinel; caller drops these (pedestal-bolted) spheres.

    A mismatch here silently checks collision on the WRONG frame — validate against the
    UR10e/panda/iiwa base-0-monotone-down-chain assertion (see test_collision_flange_mapping)."""
    child_to_joint = urdf_joint_tree(urdf_path)
    frames = {}
    for link_name in link_names:
        movable = robot.get_joints_by_child_name(link_name)
        if movable:
            frames[link_name] = (int(movable[0].get_id()), np.eye(4))
            continue
        # No movable joint has this child. Bridge foam link -> URDF joint name -> GRiD Fixed_Joint.
        jname = child_to_joint.get(link_name)
        if jname is None:
            # No joint feeds this link -> it is the robot root/base frame. Skip (pedestal).
            frames[link_name] = (-1, np.eye(4))
            continue
        fj = robot.get_fixed_joint_by_name(jname)
        if fj is not None:
            parent_joint = robot.get_joint_by_name(fj.get_parent())
            if parent_joint is None:
                # fixed joint welded straight to the world/base (parent -1) -> skip sentinel
                frames[link_name] = (-1, np.eye(4))
                continue
            T = np.asarray(fj.get_transformation_matrix_hom(), dtype=np.float64).reshape(4, 4)
            frames[link_name] = (int(parent_joint.get_id()), T)
            continue
        raise ValueError(
            "FLANGE: cannot map foam link '%s' to a GRiD frame (no movable joint with this "
            "child, and no fixed joint named '%s'). A silent wrong-frame anchor would result."
            % (link_name, jname))
    return frames


def _parent_jid_map(robot):
    """`{jid: parent_jid}` over movable joints (parent movable joint = the joint whose child
    link is this joint's parent link; -1 at the root). Used for self-collision adjacency."""
    child_link_to_jid = {j.get_child(): j.get_id() for j in robot.get_joints_ordered_by_id()}
    parent = {}
    for j in robot.get_joints_ordered_by_id():
        parent[j.get_id()] = child_link_to_jid.get(j.get_parent(), -1)
    return parent


def _anchors_adjacent(parent_jid, a, b):
    """Two sphere anchors are 'adjacent' (skip the pair: they always touch) when they share a
    frame or are directly parent/child in the movable-joint tree."""
    return a == b or parent_jid.get(a, -1) == b or parent_jid.get(b, -1) == a


def build_self_cc_ranges(robot, anchor):
    """Self-collision pairs as `{sphere_i, start_j, end_j}` rows: sphere i is checked against
    spheres [start_j..end_j] (j > i). Adjacent-frame pairs (same/parent/child link) are
    skipped (always in contact). Same-anchor spheres are contiguous in `anchor` (built link by
    link), so the non-adjacent partners of i compress into maximal contiguous [j0,j1] runs."""
    parent_jid = _parent_jid_map(robot)
    n = len(anchor)
    ranges = []
    for i in range(n):
        j = i + 1
        while j < n:
            if _anchors_adjacent(parent_jid, anchor[i], anchor[j]):
                j += 1
                continue
            j0 = j
            while j < n and not _anchors_adjacent(parent_jid, anchor[i], anchor[j]):
                j += 1
            ranges.append((i, j0, j - 1))
    return ranges


def collision_spec_from_urdf(robot, urdf_path, resolution, mesh_resolution=None, out_path=None, strict=True):
    """One-call URDF -> single-tier collision_spec (for gen_all_code). Spherizes `urdf_path`
    (custom trimesh/analytic spherizer, foam-compatible output) then binds the spheres to GRiD
    frames via build_sphere_tiers. Returns {anchor, offset, radius, self_cc_ranges} -- the dict
    gen_all_code's collision_spec kwarg expects. `resolution` = sphere spacing (m). `strict`
    is the spherizer's: a voxel-fill fallback or an empty model is an error unless False."""
    from ._spherize import spherize_urdf
    sph_path = spherize_urdf(urdf_path, resolution, out_path=out_path, mesh_resolution=mesh_resolution,
                             strict=strict)
    tier = build_sphere_tiers(robot, {"all": sph_path})["all"]
    return {"anchor": tier["anchor"], "offset": tier["offset"],
            "radius": tier["radius"], "self_cc_ranges": tier["self_cc_ranges"]}


# --------------------------------------------------------------------------- native rows
def _rpy_to_R(rpy):
    """URDF origin rpy (fixed-axis XYZ euler) -> 3x3 rotation, R = Rz(y) @ Ry(p) @ Rx(r)."""
    r, p, y = rpy
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def parse_native_urdf(path):
    """Per link, read the URDF's own collision primitives as CAPSULE ROWS (LINK frame):
      sphere            -> degenerate row (a == b == origin, r)
      cylinder          -> capsule with the same r and the cylinder's axis segment
                           (endpoints = origin +- (length/2) * R_rpy @ z). The capsule
                           CONTAINS the cylinder (every cylinder point is within r of the
                           axis segment) -> conservative.
      capsule           -> capsule verbatim (non-standard <capsule radius= length=/> tag,
                           same local convention as cylinder: axis = local z).
      box / mesh        -> NOT native; the link is flagged residual=True and keeps its
                           spherized covering rows (degenerate capsule rows) instead.
    Returns {link_name: {"rows": [(ax,ay,az,bx,by,bz,r), ...], "residual": bool}} in URDF
    document order; links with no collision geometry are absent."""
    root = ET.parse(path).getroot()
    out = {}
    for link in root.findall("link"):
        rows, residual = [], False
        for col in link.findall("collision"):
            geom = col.find("geometry")
            if geom is None:
                continue
            origin = col.find("origin")
            xyz = np.array([float(v) for v in
                            (origin.get("xyz") if origin is not None and origin.get("xyz") else "0 0 0").split()])
            rpy = [float(v) for v in
                   (origin.get("rpy") if origin is not None and origin.get("rpy") else "0 0 0").split()]
            sph = geom.find("sphere")
            cyl = geom.find("cylinder")
            cap = geom.find("capsule")
            if sph is not None:
                r = float(sph.get("radius"))
                rows.append((xyz[0], xyz[1], xyz[2], xyz[0], xyz[1], xyz[2], r))
            elif cyl is not None or cap is not None:
                g = cyl if cyl is not None else cap
                r = float(g.get("radius"))
                half = 0.5 * float(g.get("length"))
                axis = _rpy_to_R(rpy) @ np.array([0.0, 0.0, 1.0])
                a = xyz - half * axis
                b = xyz + half * axis
                rows.append((a[0], a[1], a[2], b[0], b[1], b[2], r))
            else:
                residual = True  # box/mesh -> spherized covering rows for this link
        if rows or residual:
            out[link.get("name")] = {"rows": rows, "residual": residual}
    return out


def _broad_tier_from_rows(robot, anchor, pa, pb, radius):
    """Derive the broad tier FROM the fine capsule rows: one covering sphere per anchor
    (frame), centered at the per-axis midpoint of that anchor's endpoint cloud with radius
    max_e(|e - c| + r_row). This encloses every fine capsule on the link BY CONSTRUCTION
    (unlike a coarser spherizer pass, whose spheres cover the mesh but not necessarily the
    capsule CAPS that stick out past a cylinder's end faces) — the covering property the
    broad->fine mask driver's exactness argument needs. Anchor order = first appearance."""
    order = []
    for a in anchor:
        if a not in order:
            order.append(a)
    b_anchor, b_offset, b_radius = [], [], []
    for a in order:
        pts, rmax_terms = [], []
        for i, ai in enumerate(anchor):
            if ai != a:
                continue
            pts.append(np.array(pa[3 * i:3 * i + 3]))
            pts.append(np.array(pb[3 * i:3 * i + 3]))
            rmax_terms.extend([radius[i], radius[i]])
        pts = np.array(pts)
        c = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
        r = max(float(np.linalg.norm(p - c)) + rr for p, rr in zip(pts, rmax_terms))
        b_anchor.append(a)
        b_offset.extend([float(c[0]), float(c[1]), float(c[2])])
        b_radius.append(r)
    return {"name": "broad", "anchor": b_anchor, "offset": b_offset, "radius": b_radius,
            "self_cc_ranges": build_self_cc_ranges(robot, b_anchor)}


def native_collision_spec_from_urdf(robot, urdf_path, resolution=0.05, mesh_resolution=None, strict=True):
    """URDF -> NATIVE capsule-row collision spec (opt-in, `--collision-native`):
    {"tiers": [broad sphere tier, fine CAPSULE tier]}. The fine tier carries "pb" (endpoint-b
    offsets) alongside "offset" (endpoint a) — "pb" present is what flags a capsule tier all
    the way down the pipeline. Native primitives (sphere/cylinder/capsule) become one row
    each; box/mesh links fall back to spherized covering rows (degenerate a==b) at
    `resolution`. The broad tier is DERIVED from the fine rows (see _broad_tier_from_rows),
    not a second spherizer pass. FLANGE anchor resolution + self_cc adjacency are shared
    verbatim with the sphere path."""
    native = parse_native_urdf(urdf_path)
    residual_links = [ln for ln, d in native.items() if d["residual"]]
    residual_spheres = {}
    if residual_links:
        from ._spherize import spherize_urdf
        sph_path = spherize_urdf(urdf_path, resolution, mesh_resolution=mesh_resolution, strict=strict)
        parsed = parse_spherized_urdf(sph_path)
        residual_spheres = {ln: parsed.get(ln, []) for ln in residual_links}
    frames = sphere_anchor_frames(robot, list(native.keys()), urdf_path)
    anchor, pa, pb, radius = [], [], [], []
    for link_name, d in native.items():
        anchor_jid, T = frames[link_name]
        if anchor_jid < 0:
            continue  # root/world (pedestal-bolted) rows, matching the sphere path
        link_rows = list(d["rows"])
        for (x, y, z, r) in residual_spheres.get(link_name, []):
            link_rows.append((x, y, z, x, y, z, r))
        for (ax, ay, az, bx, by, bz, r) in link_rows:
            a4 = T @ np.array([ax, ay, az, 1.0])
            b4 = T @ np.array([bx, by, bz, 1.0])
            anchor.append(int(anchor_jid))
            pa.extend([float(a4[0]), float(a4[1]), float(a4[2])])
            pb.extend([float(b4[0]), float(b4[1]), float(b4[2])])
            radius.append(float(r))
    assert anchor, "native collision: no rows survived anchor mapping (URDF has no usable collision geometry?)"
    fine = {"name": "fine", "anchor": anchor, "offset": pa, "pb": pb, "radius": radius,
            "self_cc_ranges": build_self_cc_ranges(robot, anchor)}
    broad = _broad_tier_from_rows(robot, anchor, pa, pb, radius)
    return {"tiers": [broad, fine]}


def multi_tier_collision_spec_from_urdf(robot, urdf_path, resolutions, mesh_resolution=None, strict=True):
    """One-call URDF -> MULTI-tier collision_spec (`{"tiers": [...]}` for gen_all_code). Spherizes
    `urdf_path` once per resolution and binds each to GRiD frames. `resolutions` = iterable of
    sphere spacings (m); sorted DESCENDING so the returned tiers run COARSEST->FINEST (config_free
    uses coarsest for the broad reject + finest for the confirm). Two tiers are named broad/fine;
    more are named tier0..tierK (tier0 = coarsest). A single resolution returns the flat single-tier
    spec (byte-identical to collision_spec_from_urdf)."""
    res = sorted({float(r) for r in resolutions}, reverse=True)  # coarsest (largest spacing) first
    if len(res) == 1:
        return collision_spec_from_urdf(robot, urdf_path, res[0], mesh_resolution=mesh_resolution, strict=strict)
    names = ["broad", "fine"] if len(res) == 2 else ["tier%d" % i for i in range(len(res))]
    from ._spherize import spherize_urdf
    outputs = {names[i]: spherize_urdf(urdf_path, res[i], mesh_resolution=mesh_resolution, strict=strict)
               for i in range(len(res))}
    built = build_sphere_tiers(robot, outputs)
    tiers = []
    for i in range(len(res)):
        b = built[names[i]]
        tiers.append({"name": names[i], "anchor": b["anchor"], "offset": b["offset"],
                      "radius": b["radius"], "self_cc_ranges": b["self_cc_ranges"]})
    return {"tiers": tiers}


def build_sphere_tiers(robot, foam_outputs):
    """`foam_outputs = {tier_name: spherized_urdf_path}` (e.g. broad + fine, two foam runs).
    Returns `{tier: {"n", "anchor"[N], "offset"[3N], "radius"[N], "self_cc_ranges"[R][3]}}`.
    Offsets are PRE-COMPOSED into their anchor frame (welded frames folded onto the movable
    parent). Index-0 (base/pedestal) spheres are skipped, matching HJCD."""
    tiers = {}
    for tier_name, path in foam_outputs.items():
        parsed = parse_spherized_urdf(path)
        frames = sphere_anchor_frames(robot, list(parsed.keys()), path)
        anchor, offset, radius = [], [], []
        for link_name, spheres in parsed.items():
            anchor_jid, T = frames[link_name]
            if anchor_jid < 0:
                continue  # skip root/world (pedestal-bolted) spheres
            for (x, y, z, r) in spheres:
                p = T @ np.array([x, y, z, 1.0])
                anchor.append(int(anchor_jid))
                offset.extend([float(p[0]), float(p[1]), float(p[2])])
                radius.append(float(r))
        tiers[tier_name] = {
            "n": len(anchor), "anchor": anchor, "offset": offset, "radius": radius,
            "self_cc_ranges": build_self_cc_ranges(robot, anchor),
        }
    return tiers


# --------------------------------------------------------------------------- tier normalization
def normalize_collision_tiers(collision_spec):
    """Normalize gen_all_code's `collision_spec` kwarg into an ORDERED (coarsest->finest) list of
    tier dicts `{"name", "suffix", "anchor", "offset", "radius", "self_cc_ranges", "n"}`.

    Accepts either:
      * a FLAT single-tier dict `{"anchor","offset","radius","self_cc_ranges"}` (the pre-tier
        shape; -> one finest tier, suffix ""), or
      * a multi-tier dict `{"tiers": [ {"name","anchor","offset","radius","self_cc_ranges"}, ... ]}`
        listed COARSEST FIRST.

    Suffix assignment: the FINEST (last) tier is the public batch -> suffix "" (so the
    differentiable API + single-tier config_free keep stable names); every coarser tier is
    suffixed "_<name>". A single tier is therefore byte-identical to the pre-tier emission."""
    if "tiers" in collision_spec:
        raw = list(collision_spec["tiers"])
        assert len(raw) >= 1, "collision_spec['tiers'] must be non-empty"
    else:
        raw = [{"name": "", **collision_spec}]
    out = []
    last = len(raw) - 1
    for i, t in enumerate(raw):
        name = t.get("name", "") if i != last else t.get("name", "")
        suffix = "" if i == last else "_" + t["name"]
        norm = {
            "name": name, "suffix": suffix,
            "anchor": list(t["anchor"]), "offset": list(t["offset"]),
            "radius": list(t["radius"]), "self_cc_ranges": list(t["self_cc_ranges"]),
            "n": len(t["anchor"]),
        }
        if "pb" in t:  # capsule tier: "offset" = endpoint a, "pb" = endpoint b (2 targets/row)
            norm["pb"] = list(t["pb"])
            assert i == last, "collision: capsule (pb) tiers are only valid as the FINEST tier " \
                              "(the broad tier stays covering spheres)"
        out.append(norm)
    return out


# --------------------------------------------------------------------------- namespace emitter
def _emit_self_collision_rows(self, fine, nv):
    """SELF-collision distance/gradient rows (GATO ask 2026-08-01,
    gato_ask_self_collision_rows_2026-08-01.md): the self-pair analogue of the four env
    emits (collision_distance[_gradient] + pairs twins). Pair list = the SAME baked
    adjacency-excluded set the boolean config_free self test uses (build_self_cc_ranges:
    same/parent/child-anchor pairs skipped), flattened to explicit pair arrays (pair-major
    ABI) + a symmetric CSR (per-sphere partner lists) so the reduced form has a fixed-order,
    single-writer min per sphere (deterministic, no atomics).

    Sphere-sphere SDF is closed-form: d = |p_i - p_j| - r_i - r_j, n = (p_i - p_j)/|p_i - p_j|
    (pointing toward sphere i), d(d)/dq_v = n . (dp_i/dq_v - dp_j/dq_v) — BOTH endpoints move,
    the one structural difference from the env rows (static obstacles). Emitted for the
    FINEST/public tier only (same rule as the env differentiable family). Capsule-path
    (native-row) self pairs are a follow-on: they need the segment-segment closest-point
    params (tA, tB) exposed from grid_cc_capsule_capsule."""
    _sc_pairs = [(row[0], j) for row in fine["self_cc_ranges"] for j in range(row[1], row[2] + 1)]
    _sc_np = len(_sc_pairs)
    _sc_adj = [[] for _ in range(fine["n"])]
    for (pi, pj) in _sc_pairs:
        _sc_adj[pi].append(pj)
        _sc_adj[pj].append(pi)
    _sc_start = [0]
    _sc_flat = []
    for lst in _sc_adj:
        _sc_flat.extend(lst)
        _sc_start.append(len(_sc_flat))
    self.gen_add_code_lines([
        "// SELF-collision pair set (adjacency-excluded, from the config_free ranges): explicit",
        "// pairs (pair-major ABI) + symmetric CSR (per-sphere partner lists, reduced form)",
        "constexpr int NUM_SELF_COLLISION_PAIRS = " + str(_sc_np) + ";",
        "__device__ const int g_collision_self_pair_i[" + str(max(_sc_np, 1)) + "] = {" +
        (", ".join(str(p[0]) for p in _sc_pairs) if _sc_np else "0") + "};",
        "__device__ const int g_collision_self_pair_j[" + str(max(_sc_np, 1)) + "] = {" +
        (", ".join(str(p[1]) for p in _sc_pairs) if _sc_np else "0") + "};",
        "__device__ const int g_collision_self_adj_start[" + str(fine["n"] + 1) + "] = {" +
        ", ".join(str(v) for v in _sc_start) + "};",
        "__device__ const int g_collision_self_adj[" + str(max(2 * _sc_np, 1)) + "] = {" +
        (", ".join(str(v) for v in _sc_flat) if _sc_flat else "0") + "};",
    ])

    _sc_state_params = [
        "s_q is the vector of joint positions",
        "d_robotModel is the initialized model-specific helpers on the GPU",
        "s_sphere_pos is caller scratch of size 3*NUM_COLLISION_SPHERES (sphere world positions)",
        "s_sphere_r is caller scratch of size NUM_COLLISION_SPHERES (filled here from the baked radii)",
        "d_workspace is the multi_target FK scratch at TIER_LITE+ (nullptr at TIER_SHARED)"]

    self.gen_add_func_doc("self_collision_distance_from_positions", ["World centres and radii in metres, indexed in finest-tier sphere order. Equal clearances keep the first baked partner.",
                           "Call with the whole block after input writes are synchronized; ends with a block barrier."])
    self.gen_add_code_line("template <typename T>")
    self.gen_add_code_line("__device__ void self_collision_distance_from_positions(")
    self.gen_add_code_line("    T *s_dist, T *s_normal, int *s_partner, const T *s_sphere_pos, const T *s_sphere_r) {", True)
    self.gen_add_parallel_loop("i", "NUM_COLLISION_SPHERES")
    self.gen_add_code_lines([
        "T best = static_cast<T>(1e30); int bj = -1; T bnx = static_cast<T>(1), bny = static_cast<T>(0), bnz = static_cast<T>(0);",
        "for (int e = g_collision_self_adj_start[i]; e < g_collision_self_adj_start[i+1]; ++e) {", True,
        "const int j = g_collision_self_adj[e];",
        "const T dx = s_sphere_pos[3*i+0] - s_sphere_pos[3*j+0];",
        "const T dy = s_sphere_pos[3*i+1] - s_sphere_pos[3*j+1];",
        "const T dz = s_sphere_pos[3*i+2] - s_sphere_pos[3*j+2];",
        "const T cn = sqrt(dx*dx + dy*dy + dz*dz);",
        "const T d = cn - s_sphere_r[i] - s_sphere_r[j];",
        "if (d < best) {", True,
        "best = d; bj = j;",
        "if (cn > static_cast<T>(1e-12)) { const T inv = static_cast<T>(1)/cn; bnx = dx*inv; bny = dy*inv; bnz = dz*inv; }",
        "else { bnx = T(1); bny = T(0); bnz = T(0); }",
    ])
    self.gen_add_end_control_flow()   # if d < best
    self.gen_add_end_control_flow()   # for e
    self.gen_add_code_line("s_dist[i] = best; s_partner[i] = bj;")
    self.gen_add_code_line("s_normal[3*i+0] = bnx; s_normal[3*i+1] = bny; s_normal[3*i+2] = bnz;")
    self.gen_add_end_control_flow()   # parallel loop
    self.gen_add_sync()
    self.gen_add_end_function()

    self.gen_add_func_doc("self_collision_gradient_from_partners", ["Uses the selected partners and normals; input Jacobian is indexed by sphere, velocity, xyz.",
                           "Call with the whole block after input writes are synchronized; ends with a block barrier."])
    self.gen_add_code_line("template <typename T>")
    self.gen_add_code_line("__device__ void self_collision_gradient_from_partners(")
    self.gen_add_code_line("    T *s_ddist, const T *s_normal, const int *s_partner, const T *s_pos_grad) {", True)
    self.gen_add_parallel_loop("ind", "NUM_COLLISION_SPHERES * " + str(nv))
    self.gen_add_code_lines([
        "int vi = ind % " + str(nv) + "; int i = ind / " + str(nv) + ";",
        "const int j = s_partner[i];",
        "T v = static_cast<T>(0);",
        "if (j >= 0) {", True,
        "int ib = 3 * (" + str(nv) + " * i + vi); int jb = 3 * (" + str(nv) + " * j + vi);",
        "v = s_normal[3*i+0]*(s_pos_grad[ib+0]-s_pos_grad[jb+0]) + s_normal[3*i+1]*(s_pos_grad[ib+1]-s_pos_grad[jb+1]) + s_normal[3*i+2]*(s_pos_grad[ib+2]-s_pos_grad[jb+2]);",
    ])
    self.gen_add_end_control_flow()   # if j >= 0
    self.gen_add_code_line("s_ddist[i*" + str(nv) + " + vi] = v;")
    self.gen_add_end_control_flow()   # parallel loop
    self.gen_add_sync()
    self.gen_add_end_function()

    # REDUCED: per-sphere min clearance over its active self-pairs + argmin partner
    self.gen_add_func_doc("self_collision_distance: per-sphere min signed clearance over its ACTIVE self-pairs + normal + argmin partner",
                          ["d_i = min over baked non-adjacent partners j of (|p_i - p_j| - r_i - r_j); >0 clear, <0 penetrating.",
                           "s_dist[i] = +1e30 and s_partner[i] = -1 when sphere i has no active self-pairs.",
                           "The argmin partner IS the freeze seam: a consumer wanting a smooth step freezes s_partner "
                           "across its inner loop (same pattern as the env nearest-obstacle argmin).",
                           "n_i = (p_i - p_j*)/|p_i - p_j*| points TOWARD sphere i; d(d_i)/dq = n_i . (dp_i - dp_j*)/dq."],
                          ["s_dist is the per-sphere self-clearance output (size NUM_COLLISION_SPHERES)",
                           "s_normal is the per-sphere argmin-pair unit normal (size 3*NUM_COLLISION_SPHERES)",
                           "s_partner is the per-sphere argmin partner index, -1 if none (size NUM_COLLISION_SPHERES)"] + _sc_state_params, None)
    self.gen_add_code_line("template <typename T, int RESOURCE_TIER = GRID_DEFAULT_RESOURCE_TIER>")
    self.gen_add_code_line("__device__")
    self.gen_add_code_line("void self_collision_distance(T *s_dist, T *s_normal, int *s_partner, const T *s_q, const grid::robotModel<T> *d_robotModel, "
                           "T *s_sphere_pos, T *s_sphere_r, T *d_workspace = nullptr) {", True)
    self.gen_add_code_line("grid::multi_target_position_device<T, RESOURCE_TIER>(s_sphere_pos, s_q, d_robotModel, d_workspace);")
    self.gen_add_code_line("load_collision_radii<T>(s_sphere_r);")
    self.gen_add_sync()
    self.gen_add_code_line("self_collision_distance_from_positions(s_dist, s_normal, s_partner, s_sphere_pos, s_sphere_r);")
    self.gen_add_end_function()

    # REDUCED gradient
    self.gen_add_func_doc("self_collision_distance_gradient: per-sphere self-clearance Jacobian s_ddist[i*NV+vi] = n_i . (dp_i - dp_j*)/dq_vi",
                          ["Also returns s_dist/s_partner so a consumer has value + Jacobian + freeze seam in one call.",
                           "BOTH endpoints move (unlike the env rows): the row composes the argmin-pair normal with the "
                           "difference of the two spheres' W2a batched position-gradient columns.",
                           "Rows of spheres with no active self-pairs are ZERO (partner -1).",
                           "s_ddist layout is sphere-major: sphere i's NV-gradient is s_ddist[i*NV .. i*NV+NV-1]."],
                          ["s_dist is the per-sphere self-clearance output (size NUM_COLLISION_SPHERES)",
                           "s_ddist is the per-sphere self-clearance Jacobian output (size NUM_COLLISION_SPHERES*NUM_VEL, sphere-major)"] +
                          _sc_state_params +
                          ["s_normal is caller scratch of size 3*NUM_COLLISION_SPHERES (argmin-pair normals)",
                           "s_partner is caller scratch of size NUM_COLLISION_SPHERES (int; argmin partner per sphere)",
                           "s_pos_grad is caller scratch of size 3*NUM_VEL*NUM_COLLISION_SPHERES (batched dp/dq)"], None)
    self.gen_add_code_line("template <typename T, int RESOURCE_TIER = GRID_DEFAULT_RESOURCE_TIER>")
    self.gen_add_code_line("__device__")
    self.gen_add_code_line("void self_collision_distance_gradient(T *s_dist, T *s_ddist, const T *s_q, const grid::robotModel<T> *d_robotModel, "
                           "T *s_sphere_pos, T *s_sphere_r, T *s_normal, int *s_partner, T *s_pos_grad, "
                           "T *d_workspace = nullptr) {", True)
    self.gen_add_code_line("self_collision_distance<T, RESOURCE_TIER>(s_dist, s_normal, s_partner, s_q, d_robotModel, s_sphere_pos, s_sphere_r, d_workspace);")
    self.gen_add_code_line("grid::multi_target_position_gradient_device<T, RESOURCE_TIER>(s_pos_grad, s_q, d_robotModel, d_workspace);")
    self.gen_add_sync()
    self.gen_add_code_line("self_collision_gradient_from_partners(s_ddist, s_normal, s_partner, s_pos_grad);")
    self.gen_add_end_function()

    # PAIRS: un-reduced, compile-time-sized (the baked pair list, unlike the env's runtime n_obs)
    self.gen_add_func_doc("self_collision_distance_pairs: UN-REDUCED signed clearance + normal for every baked self-pair",
                          ["Each pair row is smooth in q (a single fixed sphere pair); the argmin non-smoothness of the "
                           "reduced form moves into the solver's own active-set/max, same reasoning as the env pairs emit.",
                           "Pair p = (g_collision_self_pair_i[p], g_collision_self_pair_j[p]); COMPILE-TIME count "
                           "NUM_SELF_COLLISION_PAIRS (the pair list is baked, unlike the env's runtime obstacle set).",
                           "n_p points TOWARD sphere i (from j)."],
                          ["s_dist is the per-PAIR clearance output (size NUM_SELF_COLLISION_PAIRS)",
                           "s_normal is the per-PAIR unit normal (size 3*NUM_SELF_COLLISION_PAIRS)"] + _sc_state_params, None)
    self.gen_add_code_line("template <typename T, int RESOURCE_TIER = GRID_DEFAULT_RESOURCE_TIER>")
    self.gen_add_code_line("__device__")
    self.gen_add_code_line("void self_collision_distance_pairs(T *s_dist, T *s_normal, const T *s_q, const grid::robotModel<T> *d_robotModel, "
                           "T *s_sphere_pos, T *s_sphere_r, T *d_workspace = nullptr) {", True)
    self.gen_add_code_line("grid::multi_target_position_device<T, RESOURCE_TIER>(s_sphere_pos, s_q, d_robotModel, d_workspace);")
    self.gen_add_code_line("load_collision_radii<T>(s_sphere_r);")
    self.gen_add_sync()
    self.gen_add_parallel_loop("p", "NUM_SELF_COLLISION_PAIRS")
    self.gen_add_code_lines([
        "const int i = g_collision_self_pair_i[p]; const int j = g_collision_self_pair_j[p];",
        "const T dx = s_sphere_pos[3*i+0] - s_sphere_pos[3*j+0];",
        "const T dy = s_sphere_pos[3*i+1] - s_sphere_pos[3*j+1];",
        "const T dz = s_sphere_pos[3*i+2] - s_sphere_pos[3*j+2];",
        "const T cn = sqrt(dx*dx + dy*dy + dz*dz);",
        "s_dist[p] = cn - s_sphere_r[i] - s_sphere_r[j];",
        "// coincident centers: deterministic +x fallback normal",
        "T nx = static_cast<T>(1), ny = static_cast<T>(0), nz = static_cast<T>(0);",
        "if (cn > static_cast<T>(1e-12)) { const T inv = static_cast<T>(1)/cn; nx = dx*inv; ny = dy*inv; nz = dz*inv; }",
        "s_normal[3*p+0] = nx; s_normal[3*p+1] = ny; s_normal[3*p+2] = nz;",
    ])
    self.gen_add_end_control_flow()
    self.gen_add_sync()
    self.gen_add_end_function()

    # PAIRS gradient
    self.gen_add_func_doc("self_collision_distance_pairs_gradient: per-PAIR Jacobian s_ddist[p*NV+vi] = n_p . (dp_i - dp_j)/dq_vi",
                          ["The un-reduced twin of self_collision_distance_gradient: one NV-row per baked self-pair, each "
                           "smooth in q. Also returns s_dist so a consumer has value + Jacobian in one call.",
                           "s_ddist layout is pair-major: pair p's NV-gradient is s_ddist[p*NV .. p*NV+NV-1]."],
                          ["s_dist is the per-PAIR clearance output (size NUM_SELF_COLLISION_PAIRS)",
                           "s_ddist is the per-PAIR Jacobian output (size NUM_SELF_COLLISION_PAIRS*NUM_VEL, pair-major)"] +
                          _sc_state_params +
                          ["s_normal is caller scratch of size 3*NUM_SELF_COLLISION_PAIRS (per-pair normals)",
                           "s_pos_grad is caller scratch of size 3*NUM_VEL*NUM_COLLISION_SPHERES (batched dp/dq)"], None)
    self.gen_add_code_line("template <typename T, int RESOURCE_TIER = GRID_DEFAULT_RESOURCE_TIER>")
    self.gen_add_code_line("__device__")
    self.gen_add_code_line("void self_collision_distance_pairs_gradient(T *s_dist, T *s_ddist, const T *s_q, const grid::robotModel<T> *d_robotModel, "
                           "T *s_sphere_pos, T *s_sphere_r, T *s_normal, T *s_pos_grad, "
                           "T *d_workspace = nullptr) {", True)
    self.gen_add_code_line("self_collision_distance_pairs<T, RESOURCE_TIER>(s_dist, s_normal, s_q, d_robotModel, s_sphere_pos, s_sphere_r, d_workspace);")
    self.gen_add_code_line("grid::multi_target_position_gradient_device<T, RESOURCE_TIER>(s_pos_grad, s_q, d_robotModel, d_workspace);")
    self.gen_add_sync()
    self.gen_add_parallel_loop("ind", "NUM_SELF_COLLISION_PAIRS * " + str(nv))
    self.gen_add_code_lines([
        "int vi = ind % " + str(nv) + "; int p = ind / " + str(nv) + ";",
        "const int i = g_collision_self_pair_i[p]; const int j = g_collision_self_pair_j[p];",
        "int ib = 3 * (" + str(nv) + " * i + vi); int jb = 3 * (" + str(nv) + " * j + vi);",
        "s_ddist[ind] = s_normal[3*p+0]*(s_pos_grad[ib+0]-s_pos_grad[jb+0]) + s_normal[3*p+1]*(s_pos_grad[ib+1]-s_pos_grad[jb+1]) + s_normal[3*p+2]*(s_pos_grad[ib+2]-s_pos_grad[jb+2]);",
    ])
    self.gen_add_end_control_flow()
    self.gen_add_sync()
    self.gen_add_end_function()


def _open_collision_namespace(self):
    # Keep the robot alias local. The shared geometry primitives always live
    # in ::grid_collision, even when the per-model code lives elsewhere.
    self.gen_add_code_line("namespace " + self.file_namespace + "_collision {", True)
    if self.file_namespace != "grid":
        self.gen_add_code_line(f"namespace grid = ::{self.file_namespace};")
        self.gen_add_code_line("using namespace ::grid_collision;")


def gen_collision_namespace(self, tiers):
    """Emit the sibling `namespace grid_collision { ... }` block (model = gen_grid_plant).

    Dispatch: a FINEST tier carrying "pb" (endpoint-b offsets) is a native CAPSULE-ROW tier
    -> the capsule emitter below. Otherwise the original sphere emission runs UNTOUCHED
    (byte-identical for every existing sphere-collision robot).

    Called AFTER the `grid` namespace closes, and ONLY when a collision batch is configured.
    The sphere set(s) ARE the multi_target batch(es), so this requires gen_multi_target_position
    to have been emitted per tier (NUM_COLLISION_SPHERES<CAP> == grid::NUM_MULTI_TARGETS<CAP>).
    Reopens the grid_collision namespace already opened by the static geometry header
    (collision/grid_collision_geometry.cuh, W3 Component E) and adds the per-robot BAKED data
    (fp32 radii + self_cc_ranges) plus `config_free` composed over the W1b batched extractor
    and the header's SDF checks.

    `tiers` = ORDERED list (COARSEST -> FINEST) of sphere-density tiers, each a dict:
        {"name": str, "suffix": str, "n": int, "radius": [float]*n,
         "self_cc_ranges": [(sphere_i, start_j, end_j)]}
    The FINEST (last) tier is the PUBLIC one: its suffix is "" so the differentiable
    collision API (collision_distance/cost/..., NUM_COLLISION_SPHERES) and the single-tier
    config_free keep stable, tier-count-invariant names. Coarser tiers are suffixed by name
    (e.g. "_broad") and used ONLY as the broad-phase reject inside the multi-tier config_free.
    A single tier (len==1) is the finest -> suffix "" -> byte-identical to the pre-tier emission.
    """
    assert len(tiers) >= 1, "collision: at least one sphere tier required"
    if "pb" in tiers[-1]:
        return _gen_collision_namespace_capsule(self, tiers)
    nv = self.robot.get_num_vel()
    fine = tiers[-1]  # finest tier = the public / differentiable batch (suffix "")
    for t in tiers:
        assert len(t["radius"]) == t["n"], "collision: radius count (%d) != sphere count (%d) [tier %s]" % (
            len(t["radius"]), t["n"], t["name"])
    assert fine["suffix"] == "", "collision: finest tier must be unsuffixed (the public batch)"

    # The geometry header must precede the reopened namespace (it defines the SDFs + opens
    # grid_collision). Emitted at file scope after the grid namespace closes.
    self.gen_add_code_line("")
    self.gen_add_code_line('#include "grid_collision_geometry.cuh"  // SDF primitives (grid_collision::)')
    self.gen_add_func_doc("Collision namespace: baked sphere data + config_free composed over "
                          "grid::multi_target_position + the static SDF geometry header")
    # consumers (and the warp runner) pick the config_free signature by tier count at preprocess time
    self.gen_add_code_line("#define GRID_COLLISION_NUM_TIERS " + str(len(tiers)))
    _open_collision_namespace(self)
    # Bring the tier enum into scope so GRID_DEFAULT_RESOURCE_TIER (a macro expanding to a
    # bare TIER_* name defined in namespace grid) resolves inside this sibling namespace,
    # incl. a -DGRID_DEFAULT_RESOURCE_TIER=TIER_LITE/MINIMAL override.
    self.gen_add_code_line("using " + self.file_namespace + "::TIER_SHARED; using " +
                           self.file_namespace + "::TIER_LITE; using " + self.file_namespace + "::TIER_MINIMAL;")
    # The broad->fine link_CC narrowing (Inc4a) keys a uint64 hit-mask by anchor (frame/joint) id,
    # so every collision-sphere anchor id must fit in 64 bits. A future >64-frame robot needs the
    # documented bool[NUM_JOINTS] fallback in grid_cc_config_free instead. Only the multi-tier driver
    # uses the mask, so this (and the per-tier sphere->link tables) are emitted only for 2+ tiers.
    if len(tiers) > 1:
        self.gen_add_code_line("static_assert(" + self.file_namespace + "::NUM_JOINTS <= 64, "
                               "\"link_CC broad-phase mask is a uint64 keyed by frame id; \"")
        self.gen_add_code_line("              \"robots with >64 frames need the bool[NUM_JOINTS] fallback\");")

    # --- baked per-robot data, PER TIER (finest is unsuffixed = the public batch) ---
    for t in tiers:
        sfx = t["suffix"]            # "" for finest, e.g. "_broad" for a coarse tier
        cap = sfx.upper()
        n = t["n"]
        rr = t["self_cc_ranges"]
        r = len(rr)
        flat_ranges = ", ".join(str(v) for row in rr for v in row) if r else "0"
        if len(tiers) > 1:
            self.gen_add_code_line("// collision tier '" + t["name"] + "' (" + str(n) + " spheres" +
                                   (", FINEST/public" if sfx == "" else ", broad-phase") + ")")
        self.gen_add_code_lines([
            "constexpr int NUM_COLLISION_SPHERES" + cap + " = " + str(n) + ";",
            "constexpr int NUM_COLLISION_SELF_CC_RANGES" + cap + " = " + str(r) + ";",
            "static_assert(NUM_COLLISION_SPHERES" + cap + " == grid::NUM_MULTI_TARGETS" + cap + ", "
            "\"collision sphere batch must be the multi_target batch\");",
            # fp32 radii (default collision precision, USER-CONFIRMED); ranges as {i, start_j, end_j} rows.
            "__device__ const float g_collision_sphere_r" + sfx + "[" + str(max(n, 1)) + "] = {" +
            ", ".join(_c_float_literal(rad) for rad in (t["radius"] or [0.0])) + "};",
            "__device__ const int g_collision_self_cc_ranges" + sfx + "[" + str(max(3 * r, 1)) + "] = {" + flat_ranges + "};",
        ])
        # G1 (HJCD asks 2026-10-04): the sphere batch as device data, so a consumer that already
        # holds the joint world transforms (e.g. a warp-scoped IK refinement) can place the
        # spheres itself: anchor = movable-joint slot (index into s_Xworld[16*slot], the same
        # table multi_target_position_inner bakes as mt_anchor), offset = local xyz in that frame
        # with welded frames folded in, radius == g_collision_sphere_r. Same order as the FK
        # extractor's batch; base-link spheres (anchor < 0) were dropped at bake time. fp32.
        self.gen_add_code_lines([
            "constexpr int NUM_SPHERES" + cap + " = NUM_COLLISION_SPHERES" + cap + ";",
            "__device__ __constant__ int   sphere_anchor" + sfx + "[" + str(max(n, 1)) + "] = {" +
            ", ".join(str(a) for a in (t["anchor"] or [0])) + "};",
            "__device__ __constant__ float sphere_offset" + sfx + "[" + str(max(3 * n, 1)) + "] = {" +
            ", ".join(_c_float_literal(v) for v in (t["offset"] or [0.0])) + "};",
            "__device__ __constant__ float sphere_radius" + sfx + "[" + str(max(n, 1)) + "] = {" +
            ", ".join(_c_float_literal(rad) for rad in (t["radius"] or [0.0])) + "};",
        ])
        if len(tiers) > 1:
            # sphere -> anchor (GRiD frame/joint) id: the bit index into the broad-phase link_CC
            # hit-mask (W3 Inc4a). The mask lets the fine pass skip spheres whose link the broad pass
            # didn't flag. Multi-tier only (the single-tier config_free doesn't narrow); the
            # NUM_JOINTS<=64 static_assert above (also multi-tier-gated) keeps every id in a uint64.
            self.gen_add_code_line(
                "__device__ const int g_collision_sphere_link" + sfx + "[" + str(max(n, 1)) + "] = {" +
                ", ".join(str(a) for a in (t["anchor"] or [0])) + "};")
        # --- fill a caller T-scratch with this tier's baked fp32 radii (cast to T) ---
        self.gen_add_func_doc("Fill s_r[NUM_COLLISION_SPHERES" + cap + "] with the baked fp32 radii cast to T",
                              [], ["s_r is caller shared memory of size NUM_COLLISION_SPHERES" + cap], None)
        self.gen_add_code_line("template <typename T>")
        self.gen_add_code_line("__device__ __forceinline__")
        self.gen_add_code_line("void load_collision_radii" + sfx + "(T *s_r) {", True)
        self.gen_add_parallel_loop("i", "NUM_COLLISION_SPHERES" + cap)
        self.gen_add_code_line("s_r[i] = static_cast<T>(g_collision_sphere_r" + sfx + "[i]);")
        self.gen_add_end_control_flow()
        self.gen_add_end_function()

    # --- config_free entry point ---
    if len(tiers) == 1:
        # Single tier: inline self + env check on the (finest, unsuffixed) batch. Byte-identical
        # to the pre-tier emission.
        func_params = [
            "s_q is the vector of joint positions",
            "d_robotModel is the initialized model-specific helpers on the GPU",
            "env is the runtime obstacle set (grid_collision::Environment<T>)",
            "s_sphere_pos is caller scratch of size 3*NUM_COLLISION_SPHERES (smem for small N, global for many)",
            "s_sphere_r is caller scratch of size NUM_COLLISION_SPHERES (filled here from the baked radii)",
            "d_workspace is the multi_target FK scratch at TIER_LITE+ (nullptr at TIER_SHARED)",
            MARGIN_PARAM_DOC, CHECK_SELF_PARAM_DOC]
        func_notes = [
            "Returns true iff the current configuration q is COLLISION-FREE (self + environment).",
            MARGIN_NOTE,
            "Sphere world positions via the W1b batched extractor; SDF self/env checks via the static header.",
            "Block-parallel (G4, 2026-10-04): thread-per-self-range + thread-per-sphere env checks OR-ed into a",
            "shared flag; every thread returns the same verdict; thread-count invariant; single block."]
        self.gen_add_func_doc("Collision-free test for configuration q (self + environment)", func_notes, func_params, None)
        self.gen_add_code_line("template <typename T, int RESOURCE_TIER = GRID_DEFAULT_RESOURCE_TIER>")
        self.gen_add_code_line("__device__")
        self.gen_add_code_line("bool config_free(const T *s_q, const grid::robotModel<T> *d_robotModel, "
                               "const Environment<T> &env, T *s_sphere_pos, T *s_sphere_r, T *d_workspace = nullptr, "
                               "typename CollisionMargins<T>::type margins = {}, bool check_self = true) {", True)
        self.gen_add_code_line("__shared__ int s_cc_hit;")
        self.gen_add_code_line("if (threadIdx.x == 0 && threadIdx.y == 0) s_cc_hit = 0;   // published by the extractor's barriers")
        self.gen_add_code_line("grid::multi_target_position_device<T, RESOURCE_TIER>(s_sphere_pos, s_q, d_robotModel, d_workspace);")
        self.gen_add_code_line("load_collision_radii<T>(s_sphere_r);")
        self.gen_add_sync()
        self.gen_add_code_line("if (check_self) {", True)
        self.gen_add_parallel_loop("k", "NUM_COLLISION_SELF_CC_RANGES")
        self.gen_add_code_line("const int i = g_collision_self_cc_ranges[3*k], j0 = g_collision_self_cc_ranges[3*k+1], j1 = g_collision_self_cc_ranges[3*k+2];")
        self.gen_add_code_line("const T ix = s_sphere_pos[3*i], iy = s_sphere_pos[3*i+1], iz = s_sphere_pos[3*i+2], ir = s_sphere_r[i] + margins.self_margin;")
        self.gen_add_code_line("for (int j = j0; j <= j1; ++j) {", True)
        self.gen_add_code_line("if (grid_cc_sphere_sphere<T>(ix, iy, iz, ir, s_sphere_pos[3*j], s_sphere_pos[3*j+1], s_sphere_pos[3*j+2], s_sphere_r[j]) < static_cast<T>(0)) { atomicExch(&s_cc_hit, 1); break; }")
        self.gen_add_end_control_flow()
        self.gen_add_end_control_flow()
        self.gen_add_end_control_flow()
        self.gen_add_parallel_loop("i", "NUM_COLLISION_SPHERES")
        self.gen_add_code_line("if (grid_cc_sphere_in_environment<T>(env, s_sphere_pos[3*i], s_sphere_pos[3*i+1], s_sphere_pos[3*i+2], s_sphere_r[i] + margins.environment_margin)) atomicExch(&s_cc_hit, 1);")
        self.gen_add_end_control_flow()
        self.gen_add_sync()
        self.gen_add_code_line("const bool is_free = (s_cc_hit == 0);")
        self.gen_add_sync()   # every thread has read the flag before a later call resets it
        self.gen_add_code_line("return is_free;")
        self.gen_add_end_function()
    else:
        # Multi-tier: broad-phase reject (COARSEST tier) -> fine confirm (FINEST tier) via the
        # header's grid_cc_config_free driver. The covering-sphere property (coarser => larger
        # spheres enclosing the fine geometry) makes "broad clear => definitely free" exact, so
        # the verdict is IDENTICAL to a fine-only check but skips the fine pass on clear configs.
        # Middle tiers (if any) are emitted + callable but not used by config_free (the driver is
        # coarsest+finest; a k-level cascade is a labeled header extension).
        broad = tiers[0]
        bsfx, bcap = broad["suffix"], broad["suffix"].upper()
        func_params = [
            "s_q is the vector of joint positions",
            "d_robotModel is the initialized model-specific helpers on the GPU",
            "env is the runtime obstacle set (grid_collision::Environment<T>)",
            "s_broad_pos is caller scratch of size 3*NUM_COLLISION_SPHERES" + bcap + " (broad-phase sphere positions)",
            "s_broad_r is caller scratch of size NUM_COLLISION_SPHERES" + bcap + " (filled here from broad baked radii)",
            "s_fine_pos is caller scratch of size 3*NUM_COLLISION_SPHERES (fine sphere positions)",
            "s_fine_r is caller scratch of size NUM_COLLISION_SPHERES (filled here from fine baked radii)",
            "d_workspace is the multi_target FK scratch at TIER_LITE+ (nullptr at TIER_SHARED)",
            "dbg_fine_rechecked (optional) receives the count of fine spheres the broad mask kept",
            MARGIN_PARAM_DOC, CHECK_SELF_PARAM_DOC]
        func_notes = [
            "Returns true iff the current configuration q is COLLISION-FREE (self + environment).",
            MARGIN_NOTE,
            "Broad tier '" + broad["name"] + "' rejects clear configs; only possible collisions run the fine tier '" +
            fine["name"] + "'. Verdict == fine-only (covering spheres make the broad reject conservative; a margin",
            "inflates broad and fine robot spheres alike, so the covering argument is unchanged).",
            "Block-parallel (G4, 2026-10-04): thread-per-range / thread-per-sphere for both tiers, the broad",
            "link hit-mask OR-reduced through shared memory (same mask semantics as grid_cc_config_free);",
            "every thread returns the same verdict; thread-count invariant; single block."]
        self.gen_add_func_doc("Collision-free test for configuration q (broad->fine, self + environment)", func_notes, func_params, None)
        self.gen_add_code_line("template <typename T, int RESOURCE_TIER = GRID_DEFAULT_RESOURCE_TIER>")
        self.gen_add_code_line("__device__")
        self.gen_add_code_line("bool config_free(const T *s_q, const grid::robotModel<T> *d_robotModel, "
                               "const Environment<T> &env, T *s_broad_pos, T *s_broad_r, "
                               "T *s_fine_pos, T *s_fine_r, T *d_workspace = nullptr, "
                               "int *dbg_fine_rechecked = nullptr, typename CollisionMargins<T>::type margins = {}, bool check_self = true) {", True)
        self.gen_add_code_line("// Optional debug output is one block-shared destination, written by thread zero.")
        self.gen_add_code_line("__shared__ int s_cc_hit;")
        self.gen_add_code_line("__shared__ unsigned long long s_cc_mask;")
        self.gen_add_code_line("if (threadIdx.x == 0 && threadIdx.y == 0) { s_cc_hit = 0; s_cc_mask = 0ull; }   // published by the extractor's barriers")
        self.gen_add_code_line("grid::multi_target_position" + bsfx + "_device<T, RESOURCE_TIER>(s_broad_pos, s_q, d_robotModel, d_workspace);")
        self.gen_add_code_line("load_collision_radii" + bsfx + "<T>(s_broad_r);")
        self.gen_add_sync()
        self.gen_add_code_line("grid::multi_target_position_device<T, RESOURCE_TIER>(s_fine_pos, s_q, d_robotModel, d_workspace);")
        self.gen_add_code_line("load_collision_radii<T>(s_fine_r);")
        self.gen_add_sync()
        self.gen_add_code_line("// broad tier in FULL (no early-out: the mask needs every hit), thread-per-range / thread-per-sphere")
        self.gen_add_code_line("unsigned long long my_mask = 0ull;")
        self.gen_add_code_line("if (check_self) {", True)
        self.gen_add_parallel_loop("k", "NUM_COLLISION_SELF_CC_RANGES" + bcap)
        self.gen_add_code_line("const int i = g_collision_self_cc_ranges" + bsfx + "[3*k], j0 = g_collision_self_cc_ranges" + bsfx + "[3*k+1], j1 = g_collision_self_cc_ranges" + bsfx + "[3*k+2];")
        self.gen_add_code_line("const T ix = s_broad_pos[3*i], iy = s_broad_pos[3*i+1], iz = s_broad_pos[3*i+2], ir = s_broad_r[i] + margins.self_margin;")
        self.gen_add_code_line("for (int j = j0; j <= j1; ++j) {", True)
        self.gen_add_code_line("if (grid_cc_sphere_sphere<T>(ix, iy, iz, ir, s_broad_pos[3*j], s_broad_pos[3*j+1], s_broad_pos[3*j+2], s_broad_r[j]) < static_cast<T>(0)) my_mask |= (1ull << g_collision_sphere_link" + bsfx + "[i]) | (1ull << g_collision_sphere_link" + bsfx + "[j]);")
        self.gen_add_end_control_flow()
        self.gen_add_end_control_flow()
        self.gen_add_end_control_flow()
        self.gen_add_parallel_loop("i", "NUM_COLLISION_SPHERES" + bcap)
        self.gen_add_code_line("if (grid_cc_sphere_in_environment<T>(env, s_broad_pos[3*i], s_broad_pos[3*i+1], s_broad_pos[3*i+2], s_broad_r[i] + margins.environment_margin)) my_mask |= 1ull << g_collision_sphere_link" + bsfx + "[i];")
        self.gen_add_end_control_flow()
        self.gen_add_code_line("if (my_mask) atomicOr(&s_cc_mask, my_mask);")
        self.gen_add_sync()
        self.gen_add_code_line("const unsigned long long hit_mask = s_cc_mask;")
        self.gen_add_sync()   # every thread holds the mask before a later call resets s_cc_mask
        self.gen_add_code_line("if (dbg_fine_rechecked != nullptr && threadIdx.x == 0 && threadIdx.y == 0) {", True)
        self.gen_add_code_line("int survive = 0;")
        self.gen_add_code_line("for (int i = 0; i < NUM_COLLISION_SPHERES; ++i) if ((hit_mask >> g_collision_sphere_link[i]) & 1ull) ++survive;")
        self.gen_add_code_line("*dbg_fine_rechecked = survive;")
        self.gen_add_end_control_flow()
        self.gen_add_sync()   # publish the single-writer optional debug output before return
        self.gen_add_code_line("if (hit_mask == 0ull) return true;                 // uniform: no link flagged -> definitely free")
        self.gen_add_code_line("// fine tier, NARROWED to flagged links (same rule as grid_cc_config_free)")
        self.gen_add_code_line("if (check_self) {", True)
        self.gen_add_parallel_loop("k", "NUM_COLLISION_SELF_CC_RANGES")
        self.gen_add_code_line("const int i = g_collision_self_cc_ranges[3*k], j0 = g_collision_self_cc_ranges[3*k+1], j1 = g_collision_self_cc_ranges[3*k+2];")
        self.gen_add_code_line("if (((hit_mask >> g_collision_sphere_link[i]) & 1ull) == 0ull) continue;")
        self.gen_add_code_line("const T ix = s_fine_pos[3*i], iy = s_fine_pos[3*i+1], iz = s_fine_pos[3*i+2], ir = s_fine_r[i] + margins.self_margin;")
        self.gen_add_code_line("for (int j = j0; j <= j1; ++j) {", True)
        self.gen_add_code_line("if (grid_cc_sphere_sphere<T>(ix, iy, iz, ir, s_fine_pos[3*j], s_fine_pos[3*j+1], s_fine_pos[3*j+2], s_fine_r[j]) < static_cast<T>(0)) { atomicExch(&s_cc_hit, 1); break; }")
        self.gen_add_end_control_flow()
        self.gen_add_end_control_flow()
        self.gen_add_end_control_flow()
        self.gen_add_parallel_loop("i", "NUM_COLLISION_SPHERES")
        self.gen_add_code_line("if (((hit_mask >> g_collision_sphere_link[i]) & 1ull) == 0ull) continue;")
        self.gen_add_code_line("if (grid_cc_sphere_in_environment<T>(env, s_fine_pos[3*i], s_fine_pos[3*i+1], s_fine_pos[3*i+2], s_fine_r[i] + margins.environment_margin)) atomicExch(&s_cc_hit, 1);")
        self.gen_add_end_control_flow()
        self.gen_add_sync()
        self.gen_add_code_line("const bool is_free = (s_cc_hit == 0);")
        self.gen_add_sync()   # every thread has read the flag before a later call resets it
        self.gen_add_code_line("return is_free;")
        self.gen_add_end_function()

    _gen_collision_warp_namespace(self, tiers)

    # ---- differentiable collision PRIMITIVES + cost (value / gradient / Gauss-Newton hessian) ----
    # The raw building blocks are exposed SEPARATELY from the cost so consumers can assemble any
    # collision objective (hinge, log-barrier, hard constraint) on the underlying derivatives:
    #   collision_distance          -> per-sphere signed clearance d_i(q) (min over env) + surface normal
    #   collision_distance_gradient -> per-sphere clearance Jacobian  d(d_i)/dq[vi] = n_i^T (dp_i/dq_vi)
    # d(d_i)/dq composes the SDF surface normal n_i (grid_cc_nearest_obstacle) with the W2a batched
    # position gradient (grid::multi_target_position_gradient_device, layout s_pos_grad[3*(NV*i+vi)+row]).
    # The cost fns below are thin reductions over these primitives (a hinge on a safety margin):
    #   viol_i = max(0, margin - d_i);  cost = 1/2 weight sum_i viol_i^2;  d(viol_i)/dq = -d(d_i)/dq.
    # Environment-only (self-collision stays the boolean config_free feasibility test). The hard argmin
    # over obstacles is non-smooth where the nearest obstacle switches; a consumer wanting a smooth MPC
    # Hessian can freeze the per-sphere active obstacle across a step (the normal pre-pass is the seam).
    _cc_state_params = [
        "s_q is the vector of joint positions",
        "d_robotModel is the initialized model-specific helpers on the GPU",
        "env is the runtime obstacle set (grid_collision::Environment<T>)",
        "s_sphere_pos is caller scratch of size 3*NUM_COLLISION_SPHERES (sphere world positions)",
        "s_sphere_r is caller scratch of size NUM_COLLISION_SPHERES (filled here from the baked radii)",
        "d_workspace is the multi_target FK scratch at TIER_LITE+ (nullptr at TIER_SHARED)"]

    # PRIMITIVE: per-sphere signed clearance + normal
    self.gen_add_func_doc("collision_distance: per-sphere nearest signed clearance d_i(q) + surface normal (env only)",
                          ["d_i = min over environment obstacles of the signed distance (>0 clear, <0 penetrating).",
                           "s_dist[i] = +1e30 sentinel when the environment is empty. Raw building block for any "
                           "collision objective; the cost fns below reduce over it."],
                          ["s_dist is the per-sphere clearance output (size NUM_COLLISION_SPHERES)",
                           "s_normal is the per-sphere nearest-obstacle unit normal (size 3*NUM_COLLISION_SPHERES)"] + _cc_state_params, None)
    self.gen_add_code_line("template <typename T, int RESOURCE_TIER = GRID_DEFAULT_RESOURCE_TIER>")
    self.gen_add_code_line("__device__")
    self.gen_add_code_line("void collision_distance(T *s_dist, T *s_normal, const T *s_q, const grid::robotModel<T> *d_robotModel, "
                           "const Environment<T> &env, T *s_sphere_pos, T *s_sphere_r, T *d_workspace = nullptr) {", True)
    self.gen_add_code_line("grid::multi_target_position_device<T, RESOURCE_TIER>(s_sphere_pos, s_q, d_robotModel, d_workspace);")
    self.gen_add_code_line("load_collision_radii<T>(s_sphere_r);")
    self.gen_add_sync()
    self.gen_add_parallel_loop("i", "NUM_COLLISION_SPHERES")
    self.gen_add_code_line("T nx, ny, nz;")
    self.gen_add_code_line("s_dist[i] = grid_cc_nearest_obstacle<T>(env, s_sphere_pos[3*i], s_sphere_pos[3*i+1], s_sphere_pos[3*i+2], s_sphere_r[i], &nx, &ny, &nz);")
    self.gen_add_code_line("s_normal[3*i+0] = nx; s_normal[3*i+1] = ny; s_normal[3*i+2] = nz;")
    self.gen_add_end_control_flow()
    self.gen_add_sync()
    self.gen_add_end_function()

    # PRIMITIVE: per-sphere clearance Jacobian d(d_i)/dq
    self.gen_add_func_doc("collision_distance_gradient: per-sphere clearance Jacobian s_ddist[i*NV+vi] = d(d_i)/dq_vi = n_i^T dp_i/dq_vi",
                          ["Also returns s_dist (the clearances) so a consumer has value + Jacobian in one call.",
                           "n_i^T (dp_i/dq) composes the SDF normal with grid::multi_target_position_gradient_device.",
                           "s_ddist layout is per-sphere-major: sphere i's NV-gradient is s_ddist[i*NV .. i*NV+NV-1]."],
                          ["s_dist is the per-sphere clearance output (size NUM_COLLISION_SPHERES)",
                           "s_ddist is the per-sphere clearance Jacobian output (size NUM_COLLISION_SPHERES*NUM_VEL, sphere-major)"] +
                          _cc_state_params +
                          ["s_normal is caller scratch of size 3*NUM_COLLISION_SPHERES (nearest-obstacle normals)",
                           "s_pos_grad is caller scratch of size 3*NUM_VEL*NUM_COLLISION_SPHERES (batched dp/dq)"], None)
    self.gen_add_code_line("template <typename T, int RESOURCE_TIER = GRID_DEFAULT_RESOURCE_TIER>")
    self.gen_add_code_line("__device__")
    self.gen_add_code_line("void collision_distance_gradient(T *s_dist, T *s_ddist, const T *s_q, const grid::robotModel<T> *d_robotModel, "
                           "const Environment<T> &env, T *s_sphere_pos, T *s_sphere_r, T *s_normal, T *s_pos_grad, "
                           "T *d_workspace = nullptr) {", True)
    self.gen_add_code_line("collision_distance<T, RESOURCE_TIER>(s_dist, s_normal, s_q, d_robotModel, env, s_sphere_pos, s_sphere_r, d_workspace);")
    self.gen_add_code_line("grid::multi_target_position_gradient_device<T, RESOURCE_TIER>(s_pos_grad, s_q, d_robotModel, d_workspace);")
    self.gen_add_sync()
    self.gen_add_parallel_loop("ind", "NUM_COLLISION_SPHERES * " + str(nv))
    self.gen_add_code_line("int vi = ind % " + str(nv) + "; int i = ind / " + str(nv) + ";")
    self.gen_add_code_line("int jb = 3 * (" + str(nv) + " * i + vi);")
    self.gen_add_code_line("s_ddist[i*" + str(nv) + " + vi] = s_normal[3*i+0]*s_pos_grad[jb+0] + s_normal[3*i+1]*s_pos_grad[jb+1] + s_normal[3*i+2]*s_pos_grad[jb+2];")
    self.gen_add_end_control_flow()
    self.gen_add_sync()
    self.gen_add_end_function()

    # PRIMITIVES: UN-REDUCED per-(sphere, obstacle) rows.
    # collision_distance above min-reduces over the environment, and that argmin is exactly where the
    # clearance stops being differentiable: as a sphere slides past two obstacles the winning obstacle
    # switches and d(d_i)/dq jumps. A solver that wants one smooth CONSTRAINT ROW PER PAIR (GATO's
    # obstacle rows) needs the reduction dropped, so these emit the full NUM_COLLISION_SPHERES x n_obs
    # block. Each row IS smooth in q (a single fixed primitive), so the non-smoothness moves out of the
    # dynamics and into the solver's own active-set/max, where it belongs.
    # n_obs = grid_cc_num_obstacles(env) is a RUNTIME count (the obstacle set is not baked), so the
    # output sizes are runtime too -- see the caller-contract notes on each param.
    _cc_pair_note = ("Obstacle o indexes the FLATTENED env: spheres | capsules | cuboids | planes, "
                     "o in [0, n_obs) with n_obs = grid_cc_num_obstacles(env). Pair index is "
                     "pair = i*n_obs + o (sphere-major).")

    self.gen_add_func_doc("collision_distance_pairs: UN-REDUCED signed clearance d_io(q) + normal, for every (sphere, obstacle) pair",
                          ["Same SDFs as collision_distance but WITHOUT the min-over-obstacles reduction, which is "
                           "non-smooth precisely where the nearest obstacle switches. Each pair row is smooth in q.",
                           _cc_pair_note,
                           "n_obs == 0 (empty environment) is well-defined: the loop bound is 0 and nothing is written."],
                          ["s_dist is the per-PAIR clearance output (size NUM_COLLISION_SPHERES*n_obs, RUNTIME-sized)",
                           "s_normal is the per-PAIR unit surface normal (size 3*NUM_COLLISION_SPHERES*n_obs, RUNTIME-sized)"] +
                          _cc_state_params, None)
    self.gen_add_code_line("template <typename T, int RESOURCE_TIER = GRID_DEFAULT_RESOURCE_TIER>")
    self.gen_add_code_line("__device__")
    self.gen_add_code_line("void collision_distance_pairs(T *s_dist, T *s_normal, const T *s_q, const grid::robotModel<T> *d_robotModel, "
                           "const Environment<T> &env, T *s_sphere_pos, T *s_sphere_r, T *d_workspace = nullptr) {", True)
    self.gen_add_code_line("grid::multi_target_position_device<T, RESOURCE_TIER>(s_sphere_pos, s_q, d_robotModel, d_workspace);")
    self.gen_add_code_line("load_collision_radii<T>(s_sphere_r);")
    self.gen_add_sync()
    self.gen_add_code_line("const int n_obs = grid_cc_num_obstacles<T>(env);")
    self.gen_add_parallel_loop("ind", "NUM_COLLISION_SPHERES * n_obs")
    self.gen_add_code_line("int o = ind % n_obs; int i = ind / n_obs;")
    self.gen_add_code_line("T nx, ny, nz;")
    self.gen_add_code_line("s_dist[ind] = grid_cc_obstacle_signed<T>(env, o, s_sphere_pos[3*i], s_sphere_pos[3*i+1], s_sphere_pos[3*i+2], s_sphere_r[i], &nx, &ny, &nz);")
    self.gen_add_code_line("s_normal[3*ind+0] = nx; s_normal[3*ind+1] = ny; s_normal[3*ind+2] = nz;")
    self.gen_add_end_control_flow()
    self.gen_add_sync()
    self.gen_add_end_function()

    self.gen_add_func_doc("collision_distance_pairs_gradient: per-PAIR clearance Jacobian s_ddist[pair*NV + vi] = d(d_io)/dq_vi = n_io^T dp_i/dq_vi",
                          ["The un-reduced twin of collision_distance_gradient: one NV-row per (sphere, obstacle) pair, "
                           "each smooth in q. Also returns s_dist so a consumer has value + Jacobian in one call.",
                           _cc_pair_note,
                           "s_ddist layout is pair-major: pair (i,o)'s NV-gradient is s_ddist[pair*NV .. pair*NV+NV-1]."],
                          ["s_dist is the per-PAIR clearance output (size NUM_COLLISION_SPHERES*n_obs, RUNTIME-sized)",
                           "s_ddist is the per-PAIR clearance Jacobian output (size NUM_COLLISION_SPHERES*n_obs*NUM_VEL, pair-major, RUNTIME-sized)"] +
                          _cc_state_params +
                          ["s_normal is caller scratch of size 3*NUM_COLLISION_SPHERES*n_obs (per-pair normals, RUNTIME-sized)",
                           "s_pos_grad is caller scratch of size 3*NUM_VEL*NUM_COLLISION_SPHERES (batched dp/dq)"], None)
    self.gen_add_code_line("template <typename T, int RESOURCE_TIER = GRID_DEFAULT_RESOURCE_TIER>")
    self.gen_add_code_line("__device__")
    self.gen_add_code_line("void collision_distance_pairs_gradient(T *s_dist, T *s_ddist, const T *s_q, const grid::robotModel<T> *d_robotModel, "
                           "const Environment<T> &env, T *s_sphere_pos, T *s_sphere_r, T *s_normal, T *s_pos_grad, "
                           "T *d_workspace = nullptr) {", True)
    self.gen_add_code_line("collision_distance_pairs<T, RESOURCE_TIER>(s_dist, s_normal, s_q, d_robotModel, env, s_sphere_pos, s_sphere_r, d_workspace);")
    self.gen_add_code_line("grid::multi_target_position_gradient_device<T, RESOURCE_TIER>(s_pos_grad, s_q, d_robotModel, d_workspace);")
    self.gen_add_sync()
    self.gen_add_code_line("const int n_obs = grid_cc_num_obstacles<T>(env);")
    self.gen_add_parallel_loop("ind", "NUM_COLLISION_SPHERES * n_obs * " + str(nv))
    self.gen_add_code_line("int vi = ind % " + str(nv) + "; int pair = ind / " + str(nv) + "; int i = pair / n_obs;")
    self.gen_add_code_line("int jb = 3 * (" + str(nv) + " * i + vi);")
    self.gen_add_code_line("s_ddist[ind] = s_normal[3*pair+0]*s_pos_grad[jb+0] + s_normal[3*pair+1]*s_pos_grad[jb+1] + s_normal[3*pair+2]*s_pos_grad[jb+2];")
    self.gen_add_end_control_flow()
    self.gen_add_sync()
    self.gen_add_end_function()

    _emit_self_collision_rows(self, fine, nv)

    _cc_cost_scalar_params = [
        "margin is the safety distance (cost is a hinge on clearance < margin)",
        "weight is the scalar quadratic penalty weight"]

    # COST value
    self.gen_add_func_doc("collision_cost: value = 1/2 * weight * sum_i max(0, margin - d_i)^2 (environment hinge)",
                          ["Self-contained (no gradient scratch); every thread returns after the serial reduction.",
                           "ACCUMULATE=false overwrites s_out[0]; true adds (fuse with other costs)."],
                          ["s_out is the scalar cost output (s_out[0])"] + _cc_state_params[0:3] + _cc_cost_scalar_params + _cc_state_params[3:], None)
    self.gen_add_code_line("template <typename T, int RESOURCE_TIER = GRID_DEFAULT_RESOURCE_TIER, bool ACCUMULATE = false>")
    self.gen_add_code_line("__device__")
    self.gen_add_code_line("void collision_cost(T *s_out, const T *s_q, const grid::robotModel<T> *d_robotModel, "
                           "const Environment<T> &env, T margin, T weight, "
                           "T *s_sphere_pos, T *s_sphere_r, T *d_workspace = nullptr) {", True)
    self.gen_add_code_line("grid::multi_target_position_device<T, RESOURCE_TIER>(s_sphere_pos, s_q, d_robotModel, d_workspace);")
    self.gen_add_code_line("load_collision_radii<T>(s_sphere_r);")
    self.gen_add_sync()
    self.gen_add_serial_ops()
    self.gen_add_code_line("T acc = static_cast<T>(0);")
    self.gen_add_code_line("for (int i = 0; i < NUM_COLLISION_SPHERES; ++i) {", True)
    self.gen_add_code_line("T nx, ny, nz;")
    self.gen_add_code_line("T d = grid_cc_nearest_obstacle<T>(env, s_sphere_pos[3*i], s_sphere_pos[3*i+1], s_sphere_pos[3*i+2], s_sphere_r[i], &nx, &ny, &nz);")
    self.gen_add_code_line("T viol = margin - d;")
    self.gen_add_code_line("if (viol > static_cast<T>(0)) acc += static_cast<T>(0.5) * weight * viol * viol;")
    self.gen_add_end_control_flow()
    self.gen_add_code_line("if (ACCUMULATE) { s_out[0] += acc; } else { s_out[0] = acc; }")
    self.gen_add_end_control_flow()
    self.gen_add_sync()
    self.gen_add_end_function()

    # COST gradient (over q; cost is q-only) -- reduction over the clearance Jacobian primitive
    self.gen_add_func_doc("collision_cost_gradient: grad_q[vi] = -sum_i (weight*viol_i) d(d_i)/dq_vi  (viol_i = max(0,margin-d_i))",
                          ["Gradient over q only (size NUM_VEL = " + str(nv) + "); built on collision_distance_gradient.",
                           "ACCUMULATE=false overwrites s_grad_q; true adds."],
                          ["s_grad_q is the q-gradient output (size NUM_VEL)"] + _cc_state_params[0:3] + _cc_cost_scalar_params + _cc_state_params[3:] +
                          ["s_normal is caller scratch of size 3*NUM_COLLISION_SPHERES",
                           "s_dist is caller scratch of size NUM_COLLISION_SPHERES",
                           "s_ddist is caller scratch of size NUM_COLLISION_SPHERES*NUM_VEL (sphere-major clearance Jacobian)",
                           "s_pos_grad is caller scratch of size 3*NUM_VEL*NUM_COLLISION_SPHERES (batched dp/dq)"], None)
    self.gen_add_code_line("template <typename T, int RESOURCE_TIER = GRID_DEFAULT_RESOURCE_TIER, bool ACCUMULATE = false>")
    self.gen_add_code_line("__device__")
    self.gen_add_code_line("void collision_cost_gradient(T *s_grad_q, const T *s_q, const grid::robotModel<T> *d_robotModel, "
                           "const Environment<T> &env, T margin, T weight, "
                           "T *s_sphere_pos, T *s_sphere_r, T *s_normal, T *s_dist, T *s_ddist, T *s_pos_grad, "
                           "T *d_workspace = nullptr) {", True)
    self.gen_add_code_line("collision_distance_gradient<T, RESOURCE_TIER>(s_dist, s_ddist, s_q, d_robotModel, env, s_sphere_pos, s_sphere_r, s_normal, s_pos_grad, d_workspace);")
    self.gen_add_code_line("// grad_q[vi] = sum_i (weight*viol_i) * d(viol_i)/dq_vi, with d(viol)/dq = -d(clearance)/dq = -s_ddist")
    self.gen_add_parallel_loop("vi", str(nv))
    self.gen_add_code_line("T g = static_cast<T>(0);")
    self.gen_add_code_line("for (int i = 0; i < NUM_COLLISION_SPHERES; ++i) {", True)
    self.gen_add_code_line("T viol = margin - s_dist[i];")
    self.gen_add_code_line("if (viol > static_cast<T>(0)) g += (weight * viol) * s_ddist[i*" + str(nv) + " + vi];")
    self.gen_add_end_control_flow()
    self.gen_add_code_line("if (ACCUMULATE) { s_grad_q[vi] += -g; } else { s_grad_q[vi] = -g; }")
    self.gen_add_end_control_flow()
    self.gen_add_sync()
    self.gen_add_end_function()

    # COST Gauss-Newton hessian (over q; PSD) -- outer product of the clearance Jacobian over active spheres
    self.gen_add_func_doc("collision_cost_hessian: GN hessian H[vi,vj] = sum_{active i} weight d(d_i)/dq_vi d(d_i)/dq_vj",
                          ["NUM_VEL x NUM_VEL (= " + str(nv) + "x" + str(nv) + ") column-major; PSD by construction; built on "
                           "collision_distance_gradient. GN term only (residual-weighted SDF curvature dropped -- the "
                           "ratified PSD choice; full-Newton collision hessian = labeled TODO).",
                           "ACCUMULATE=false overwrites; true adds."],
                          ["s_hess is the NUM_VEL x NUM_VEL column-major hessian output"] + _cc_state_params[0:3] + _cc_cost_scalar_params + _cc_state_params[3:] +
                          ["s_normal is caller scratch of size 3*NUM_COLLISION_SPHERES",
                           "s_dist is caller scratch of size NUM_COLLISION_SPHERES",
                           "s_ddist is caller scratch of size NUM_COLLISION_SPHERES*NUM_VEL (sphere-major clearance Jacobian)",
                           "s_pos_grad is caller scratch of size 3*NUM_VEL*NUM_COLLISION_SPHERES (batched dp/dq)"], None)
    self.gen_add_code_line("template <typename T, int RESOURCE_TIER = GRID_DEFAULT_RESOURCE_TIER, bool ACCUMULATE = false>")
    self.gen_add_code_line("__device__")
    self.gen_add_code_line("void collision_cost_hessian(T *s_hess, const T *s_q, const grid::robotModel<T> *d_robotModel, "
                           "const Environment<T> &env, T margin, T weight, "
                           "T *s_sphere_pos, T *s_sphere_r, T *s_normal, T *s_dist, T *s_ddist, T *s_pos_grad, "
                           "T *d_workspace = nullptr) {", True)
    self.gen_add_code_line("collision_distance_gradient<T, RESOURCE_TIER>(s_dist, s_ddist, s_q, d_robotModel, env, s_sphere_pos, s_sphere_r, s_normal, s_pos_grad, d_workspace);")
    self.gen_add_parallel_loop("ind", str(nv * nv))
    self.gen_add_code_line("int row = ind % " + str(nv) + "; int col = ind / " + str(nv) + ";")
    self.gen_add_code_line(GRAM_INDICES)
    self.gen_add_code_line("T h = static_cast<T>(0);")
    self.gen_add_code_line("for (int i = 0; i < NUM_COLLISION_SPHERES; ++i) {", True)
    self.gen_add_code_line("if ((margin - s_dist[i]) > static_cast<T>(0)) h += weight * s_ddist[i*" + str(nv) + " + gram_i] * s_ddist[i*" + str(nv) + " + gram_j];")
    self.gen_add_end_control_flow()
    self.gen_add_code_line("if (ACCUMULATE) { s_hess[ind] += h; } else { s_hess[ind] = h; }")
    self.gen_add_end_control_flow()
    self.gen_add_sync()
    self.gen_add_end_function()

    self.gen_add_end_control_flow()  # close namespace grid_collision


# --------------------------------------------------------------------------- capsule namespace emitter
def _gen_collision_warp_namespace(self, tiers):
    """G2 (HJCD asks 2026-10-04): warp-scoped collision verdict + per-sphere clearance from
    joint world transforms the caller already holds (`s_Xworld[16*slot]`, column-major 4x4 per
    movable joint — what ee_pose_inner_warp / the multi_target chain-up fill). The FULL warp
    enters, lanes stride spheres / self ranges, `__any_sync` reduces, every lane returns the
    same verdict; a trailing `__syncwarp` lets the caller reuse `w_scratch` immediately. Sphere
    positions are formed in float even for T = double (lifted verbatim from HJCD-IK's
    `warp_config_free`, hjcd_kernel.cu 33d312f). With 2+ tiers the verdict runs the broad
    tier first and the fine spheres only for anchors the broad pass flagged (G3 cascade; the
    covering-sphere property keeps the verdict identical to a fine-only check)."""
    fine = tiers[-1]
    broad = tiers[0] if len(tiers) > 1 else None
    self.gen_add_code_line("")
    self.gen_add_func_doc("Warp-scoped collision API over caller-held joint world transforms (G2/G3, 2026-10-04)",
                          ["The whole warp calls these; lanes stride the sphere batch, the verdict is warp-uniform.",
                           "s_Xworld = column-major 4x4 per movable joint (what ee_pose_inner_warp / the multi_target chain-up fill).",
                           "w_scratch = per-warp float scratch of 3*NUM_SPHERES" + (" + 3*NUM_SPHERES" + broad["suffix"].upper() if broad else "") + " floats.",
                           "Sphere positions are float even for T = double (HJCD-IK convention)."], [], None)
    self.gen_add_code_line("namespace warp {", True)
    self.gen_add_code_line("constexpr unsigned FULL_MASK = 0xffffffffu;")
    self.gen_add_code_line("constexpr int W_SCRATCH_FLOATS = 3*NUM_SPHERES" + (" + 3*NUM_SPHERES" + broad["suffix"].upper() if broad else "") + ";")

    def emit_place(sfx, cap, dst):
        # lanes stride spheres: world position of sphere s = R[anchor] @ offset + p (same expression
        # order as multi_target_position_inner, so the float path is bit-identical to the block path)
        self.gen_add_code_line("for (int s = lane; s < NUM_SPHERES" + cap + "; s += 32) {", True)
        self.gen_add_code_line("const T *X = &s_Xworld[16 * sphere_anchor" + sfx + "[s]];")
        self.gen_add_code_line("const float ox = sphere_offset" + sfx + "[3*s], oy = sphere_offset" + sfx + "[3*s+1], oz = sphere_offset" + sfx + "[3*s+2];")
        self.gen_add_code_line(dst + "[3*s]   = static_cast<float>(X[0]*ox + X[4]*oy + X[8]*oz  + X[12]);")
        self.gen_add_code_line(dst + "[3*s+1] = static_cast<float>(X[1]*ox + X[5]*oy + X[9]*oz  + X[13]);")
        self.gen_add_code_line(dst + "[3*s+2] = static_cast<float>(X[2]*ox + X[6]*oy + X[10]*oz + X[14]);")
        self.gen_add_end_control_flow()

    # --- config_free ---
    self.gen_add_func_doc("config_free: warp-uniform collision-free verdict from caller-held joint world transforms",
                          [MARGIN_NOTE,
                           "check_self = false skips the baked self-pair ranges (environment only); identical verdict at true."],
                          ["s_Xworld is the column-major 4x4 world transform per movable joint",
                           "env is the runtime obstacle set (float)",
                           "w_scratch is the per-warp float scratch of W_SCRATCH_FLOATS",
                           MARGIN_PARAM_DOC + "; warp margins use float",
                           "check_self = false skips the self-pair ranges (default true)"], None)
    self.gen_add_code_line("template <typename T>")
    self.gen_add_code_line("__device__ bool config_free(const T *s_Xworld, const Environment<float> &env, float *w_scratch, "
                           "CollisionMargins<float> margins = {}, bool check_self = true) {", True)
    self.gen_add_code_line("const int lane = threadIdx.x & 31;")
    self.gen_add_code_line("float *w_pos = w_scratch;")
    self.gen_add_code_line("bool hit = false;")
    if broad is None:
        emit_place("", "", "w_pos")
        self.gen_add_code_line("for (int s = lane; s < NUM_SPHERES; s += 32) {", True)
        self.gen_add_code_line("hit |= grid_cc_sphere_in_environment<float>(env, w_pos[3*s], w_pos[3*s+1], w_pos[3*s+2], sphere_radius[s] + margins.environment_margin);")
        self.gen_add_end_control_flow()
        self.gen_add_code_line("__syncwarp(FULL_MASK);")
        self.gen_add_code_line("if (check_self) {", True)
        self.gen_add_code_line("for (int k = lane; k < NUM_COLLISION_SELF_CC_RANGES; k += 32) {", True)
        self.gen_add_code_line("const int i = g_collision_self_cc_ranges[3*k], j0 = g_collision_self_cc_ranges[3*k+1], j1 = g_collision_self_cc_ranges[3*k+2];")
        self.gen_add_code_line("const float ix = w_pos[3*i], iy = w_pos[3*i+1], iz = w_pos[3*i+2], ir = sphere_radius[i] + margins.self_margin;")
        self.gen_add_code_line("for (int j = j0; j <= j1 && !hit; ++j) {", True)
        self.gen_add_code_line("hit |= grid_cc_sphere_sphere<float>(ix, iy, iz, ir, w_pos[3*j], w_pos[3*j+1], w_pos[3*j+2], sphere_radius[j]) < 0.0f;")
        self.gen_add_end_control_flow()
        self.gen_add_end_control_flow()
        self.gen_add_end_control_flow()
    else:
        bsfx, bcap = broad["suffix"], broad["suffix"].upper()
        # G3 cascade: broad spheres first -> per-anchor hit mask (env hits and self-pair hits both
        # flag their anchors); fine spheres only for flagged anchors. Covering spheres make a
        # clear broad sphere a proof of clearance for every fine sphere it covers, so the verdict
        # equals the fine-only one.
        self.gen_add_code_line("float *w_broad = w_scratch + 3*NUM_SPHERES;")
        emit_place(bsfx, bcap, "w_broad")
        self.gen_add_code_line("unsigned long long flagged = 0ull;")
        self.gen_add_code_line("for (int s = lane; s < NUM_SPHERES" + bcap + "; s += 32) {", True)
        self.gen_add_code_line("if (grid_cc_sphere_in_environment<float>(env, w_broad[3*s], w_broad[3*s+1], w_broad[3*s+2], sphere_radius" + bsfx + "[s] + margins.environment_margin)) flagged |= 1ull << sphere_anchor" + bsfx + "[s];")
        self.gen_add_end_control_flow()
        self.gen_add_code_line("__syncwarp(FULL_MASK);")
        self.gen_add_code_line("if (check_self) {", True)
        self.gen_add_code_line("for (int k = lane; k < NUM_COLLISION_SELF_CC_RANGES" + bcap + "; k += 32) {", True)
        self.gen_add_code_line("const int i = g_collision_self_cc_ranges" + bsfx + "[3*k], j0 = g_collision_self_cc_ranges" + bsfx + "[3*k+1], j1 = g_collision_self_cc_ranges" + bsfx + "[3*k+2];")
        self.gen_add_code_line("const float ix = w_broad[3*i], iy = w_broad[3*i+1], iz = w_broad[3*i+2], ir = sphere_radius" + bsfx + "[i] + margins.self_margin;")
        self.gen_add_code_line("for (int j = j0; j <= j1; ++j) {", True)
        self.gen_add_code_line("if (grid_cc_sphere_sphere<float>(ix, iy, iz, ir, w_broad[3*j], w_broad[3*j+1], w_broad[3*j+2], sphere_radius" + bsfx + "[j]) < 0.0f) flagged |= (1ull << sphere_anchor" + bsfx + "[i]) | (1ull << sphere_anchor" + bsfx + "[j]);")
        self.gen_add_end_control_flow()
        self.gen_add_end_control_flow()
        self.gen_add_end_control_flow()
        self.gen_add_code_line("// warp-OR the per-lane masks (butterfly; every lane ends with the full mask)")
        self.gen_add_code_line("for (int o = 16; o > 0; o >>= 1) flagged |= __shfl_xor_sync(FULL_MASK, flagged, o);")
        self.gen_add_code_line("if (flagged == 0ull) { __syncwarp(FULL_MASK); return true; }")
        # fine pass, narrowed exactly like grid_cc_config_free: every fine sphere is placed (cheap,
        # lanes stride), env-tested only when its anchor is flagged; a self range {i, j0..j1} is
        # skipped when link(i) is unflagged and otherwise scans all its j.
        self.gen_add_code_line("for (int s = lane; s < NUM_SPHERES; s += 32) {", True)
        self.gen_add_code_line("const int a = sphere_anchor[s];")
        self.gen_add_code_line("const T *X = &s_Xworld[16 * a];")
        self.gen_add_code_line("const float ox = sphere_offset[3*s], oy = sphere_offset[3*s+1], oz = sphere_offset[3*s+2];")
        self.gen_add_code_line("const float px = static_cast<float>(X[0]*ox + X[4]*oy + X[8]*oz  + X[12]);")
        self.gen_add_code_line("const float py = static_cast<float>(X[1]*ox + X[5]*oy + X[9]*oz  + X[13]);")
        self.gen_add_code_line("const float pz = static_cast<float>(X[2]*ox + X[6]*oy + X[10]*oz + X[14]);")
        self.gen_add_code_line("w_pos[3*s] = px; w_pos[3*s+1] = py; w_pos[3*s+2] = pz;")
        self.gen_add_code_line("if ((flagged >> a) & 1ull) hit |= grid_cc_sphere_in_environment<float>(env, px, py, pz, sphere_radius[s] + margins.environment_margin);")
        self.gen_add_end_control_flow()
        self.gen_add_code_line("__syncwarp(FULL_MASK);")
        self.gen_add_code_line("if (check_self) {", True)
        self.gen_add_code_line("for (int k = lane; k < NUM_COLLISION_SELF_CC_RANGES; k += 32) {", True)
        self.gen_add_code_line("const int i = g_collision_self_cc_ranges[3*k], j0 = g_collision_self_cc_ranges[3*k+1], j1 = g_collision_self_cc_ranges[3*k+2];")
        self.gen_add_code_line("if (!((flagged >> sphere_anchor[i]) & 1ull)) continue;")
        self.gen_add_code_line("const float ix = w_pos[3*i], iy = w_pos[3*i+1], iz = w_pos[3*i+2], ir = sphere_radius[i] + margins.self_margin;")
        self.gen_add_code_line("for (int j = j0; j <= j1 && !hit; ++j) {", True)
        self.gen_add_code_line("hit |= grid_cc_sphere_sphere<float>(ix, iy, iz, ir, w_pos[3*j], w_pos[3*j+1], w_pos[3*j+2], sphere_radius[j]) < 0.0f;")
        self.gen_add_end_control_flow()
        self.gen_add_end_control_flow()
        self.gen_add_end_control_flow()
    self.gen_add_code_line("const bool any_hit = __any_sync(FULL_MASK, hit);")
    self.gen_add_code_line("__syncwarp(FULL_MASK);   // scratch reads done before the caller reuses it")
    self.gen_add_code_line("return !any_hit;")
    self.gen_add_end_function()

    # --- collision_distance (per-sphere min signed env distance + unit normal) ---
    self.gen_add_code_line("template <typename T>")
    self.gen_add_code_line("__device__ void collision_distance(const T *s_Xworld, const Environment<float> &env, float *s_dist, float *s_normal, float *w_scratch) {", True)
    self.gen_add_code_line("const int lane = threadIdx.x & 31;")
    self.gen_add_code_line("float *w_pos = w_scratch;")
    emit_place("", "", "w_pos")
    self.gen_add_code_line("__syncwarp(FULL_MASK);")
    self.gen_add_code_line("for (int s = lane; s < NUM_SPHERES; s += 32) {", True)
    self.gen_add_code_line("float nx, ny, nz;")
    self.gen_add_code_line("s_dist[s] = grid_cc_nearest_obstacle<float>(env, w_pos[3*s], w_pos[3*s+1], w_pos[3*s+2], sphere_radius[s], &nx, &ny, &nz);")
    self.gen_add_code_line("s_normal[3*s] = nx; s_normal[3*s+1] = ny; s_normal[3*s+2] = nz;")
    self.gen_add_end_control_flow()
    self.gen_add_code_line("__syncwarp(FULL_MASK);")
    self.gen_add_end_function()
    self.gen_add_end_control_flow()  # namespace warp
    self.gen_add_code_line("")


def _gen_collision_namespace_capsule(self, tiers):
    """Native CAPSULE-ROW twin of the sphere emission above (dispatched when the finest tier
    carries "pb"). Public shapes: NUM_COLLISION_ROWS rows; the row's two endpoints ride the
    multi_target batch as targets 2i/2i+1, so the extractor output s_seg_pos is 6*ROWS and
    grid::NUM_MULTI_TARGETS == 2*NUM_COLLISION_ROWS (static_asserted). Coarser tiers must be
    covering-SPHERE tiers (enforced in normalize_collision_tiers) and emit exactly like the
    sphere path; config_free pairs them via grid_cc_config_free_capsule. The differentiable
    API adds the robot-side closest-point parameter t* per row (s_t) and composes gradients
    over BOTH endpoints: d(d_i)/dq = n_i^T [(1-t*) da_i/dq + t* db_i/dq] (envelope theorem)."""
    nv = self.robot.get_num_vel()
    fine = tiers[-1]
    for t in tiers:
        assert len(t["radius"]) == t["n"], "collision: radius count (%d) != row count (%d) [tier %s]" % (
            len(t["radius"]), t["n"], t["name"])
    assert fine["suffix"] == "", "collision: finest tier must be unsuffixed (the public batch)"
    n_rows = fine["n"]

    self.gen_add_code_line("")
    self.gen_add_code_line('#include "grid_collision_geometry.cuh"  // SDF primitives (grid_collision::)')
    self.gen_add_func_doc("Collision namespace (NATIVE capsule rows): baked row data + config_free composed over "
                          "grid::multi_target_position + the static SDF geometry header")
    _open_collision_namespace(self)
    self.gen_add_code_line("using " + self.file_namespace + "::TIER_SHARED; using " +
                           self.file_namespace + "::TIER_LITE; using " + self.file_namespace + "::TIER_MINIMAL;")
    if len(tiers) > 1:
        self.gen_add_code_line("static_assert(" + self.file_namespace + "::NUM_JOINTS <= 64, "
                               "\"link_CC broad-phase mask is a uint64 keyed by frame id; \"")
        self.gen_add_code_line("              \"robots with >64 frames need the bool[NUM_JOINTS] fallback\");")

    # --- coarse (covering-sphere) tiers: same emission as the sphere path ---
    for t in tiers[:-1]:
        sfx = t["suffix"]
        cap = sfx.upper()
        n = t["n"]
        rr = t["self_cc_ranges"]
        r = len(rr)
        flat_ranges = ", ".join(str(v) for row in rr for v in row) if r else "0"
        self.gen_add_code_line("// collision tier '" + t["name"] + "' (" + str(n) + " covering spheres, broad-phase)")
        self.gen_add_code_lines([
            "constexpr int NUM_COLLISION_SPHERES" + cap + " = " + str(n) + ";",
            "constexpr int NUM_COLLISION_SELF_CC_RANGES" + cap + " = " + str(r) + ";",
            "static_assert(NUM_COLLISION_SPHERES" + cap + " == grid::NUM_MULTI_TARGETS" + cap + ", "
            "\"collision sphere batch must be the multi_target batch\");",
            "__device__ const float g_collision_sphere_r" + sfx + "[" + str(max(n, 1)) + "] = {" +
            ", ".join(_c_float_literal(rad) for rad in (t["radius"] or [0.0])) + "};",
            "__device__ const int g_collision_self_cc_ranges" + sfx + "[" + str(max(3 * r, 1)) + "] = {" + flat_ranges + "};",
            "__device__ const int g_collision_sphere_link" + sfx + "[" + str(max(n, 1)) + "] = {" +
            ", ".join(str(a) for a in (t["anchor"] or [0])) + "};",
        ])
        self.gen_add_func_doc("Fill s_r[NUM_COLLISION_SPHERES" + cap + "] with the baked fp32 radii cast to T",
                              [], ["s_r is caller shared memory of size NUM_COLLISION_SPHERES" + cap], None)
        self.gen_add_code_line("template <typename T>")
        self.gen_add_code_line("__device__ __forceinline__")
        self.gen_add_code_line("void load_collision_radii" + sfx + "(T *s_r) {", True)
        self.gen_add_parallel_loop("i", "NUM_COLLISION_SPHERES" + cap)
        self.gen_add_code_line("s_r[i] = static_cast<T>(g_collision_sphere_r" + sfx + "[i]);")
        self.gen_add_end_control_flow()
        self.gen_add_end_function()

    # --- fine CAPSULE tier (the public batch) ---
    rr = fine["self_cc_ranges"]
    r = len(rr)
    flat_ranges = ", ".join(str(v) for row in rr for v in row) if r else "0"
    self.gen_add_code_line("// collision rows: NATIVE capsules {a, b, r}; a == b degenerates to a sphere. Row i's")
    self.gen_add_code_line("// endpoints are multi_target targets 2i (a) and 2i+1 (b) -> s_seg_pos[6i..6i+5].")
    self.gen_add_code_lines([
        "constexpr int NUM_COLLISION_ROWS = " + str(n_rows) + ";",
        "constexpr int NUM_COLLISION_SELF_CC_RANGES = " + str(r) + ";",
        "static_assert(2 * NUM_COLLISION_ROWS == grid::NUM_MULTI_TARGETS, "
        "\"each capsule row contributes TWO multi_target endpoints\");",
        "__device__ const float g_collision_row_r[" + str(max(n_rows, 1)) + "] = {" +
        ", ".join(_c_float_literal(rad) for rad in (fine["radius"] or [0.0])) + "};",
        "__device__ const int g_collision_self_cc_ranges[" + str(max(3 * r, 1)) + "] = {" + flat_ranges + "};",
    ])
    if len(tiers) > 1:
        self.gen_add_code_line(
            "__device__ const int g_collision_row_link[" + str(max(n_rows, 1)) + "] = {" +
            ", ".join(str(a) for a in (fine["anchor"] or [0])) + "};")
    self.gen_add_func_doc("Fill s_r[NUM_COLLISION_ROWS] with the baked fp32 row radii cast to T",
                          [], ["s_r is caller shared memory of size NUM_COLLISION_ROWS"], None)
    self.gen_add_code_line("template <typename T>")
    self.gen_add_code_line("__device__ __forceinline__")
    self.gen_add_code_line("void load_collision_row_radii(T *s_r) {", True)
    self.gen_add_parallel_loop("i", "NUM_COLLISION_ROWS")
    self.gen_add_code_line("s_r[i] = static_cast<T>(g_collision_row_r[i]);")
    self.gen_add_end_control_flow()
    self.gen_add_end_function()

    # --- config_free entry point ---
    if len(tiers) == 1:
        func_params = [
            "s_q is the vector of joint positions",
            "d_robotModel is the initialized model-specific helpers on the GPU",
            "env is the runtime obstacle set (grid_collision::Environment<T>)",
            "s_seg_pos is caller scratch of size 6*NUM_COLLISION_ROWS (both endpoints per row)",
            "s_row_r is caller scratch of size NUM_COLLISION_ROWS (filled here from the baked radii)",
            "d_workspace is the multi_target FK scratch at TIER_LITE+ (nullptr at TIER_SHARED)",
            MARGIN_PARAM_DOC.replace("a sphere", "a row"), CHECK_SELF_PARAM_DOC]
        func_notes = [
            "Returns true iff the current configuration q is COLLISION-FREE (self + environment).",
            MARGIN_NOTE,
            "Row endpoint world positions via the W1b batched extractor; capsule SDF checks via the static header.",
            "Every thread computes the same verdict; the self/env range loops are serial (parallelize = W3 perf TODO)."]
        self.gen_add_func_doc("Collision-free test for configuration q (self + environment, capsule rows)", func_notes, func_params, None)
        self.gen_add_code_line("template <typename T, int RESOURCE_TIER = GRID_DEFAULT_RESOURCE_TIER>")
        self.gen_add_code_line("__device__")
        self.gen_add_code_line("bool config_free(const T *s_q, const grid::robotModel<T> *d_robotModel, "
                               "const Environment<T> &env, T *s_seg_pos, T *s_row_r, T *d_workspace = nullptr, "
                               "typename CollisionMargins<T>::type margins = {}, bool check_self = true) {", True)
        self.gen_add_code_line("grid::multi_target_position_device<T, RESOURCE_TIER>(s_seg_pos, s_q, d_robotModel, d_workspace);")
        self.gen_add_code_line("load_collision_row_radii<T>(s_row_r);")
        self.gen_add_sync()
        self.gen_add_code_line("if (check_self && grid_cc_self_collision_capsules<T>(s_seg_pos, s_row_r, g_collision_self_cc_ranges, NUM_COLLISION_SELF_CC_RANGES, margins.self_margin)) return false;")
        self.gen_add_code_line("for (int i = 0; i < NUM_COLLISION_ROWS; ++i) {", True)
        self.gen_add_code_line("if (grid_cc_capsule_in_environment<T>(env, grid_cc_row_capsule<T>(s_seg_pos, s_row_r, i, margins.environment_margin))) return false;")
        self.gen_add_end_control_flow()
        self.gen_add_code_line("return true;")
        self.gen_add_end_function()
    else:
        broad = tiers[0]
        bsfx, bcap = broad["suffix"], broad["suffix"].upper()
        func_params = [
            "s_q is the vector of joint positions",
            "d_robotModel is the initialized model-specific helpers on the GPU",
            "env is the runtime obstacle set (grid_collision::Environment<T>)",
            "s_broad_pos is caller scratch of size 3*NUM_COLLISION_SPHERES" + bcap + " (broad-phase sphere positions)",
            "s_broad_r is caller scratch of size NUM_COLLISION_SPHERES" + bcap + " (filled here from broad baked radii)",
            "s_seg_pos is caller scratch of size 6*NUM_COLLISION_ROWS (both endpoints per fine row)",
            "s_row_r is caller scratch of size NUM_COLLISION_ROWS (filled here from fine baked radii)",
            "d_workspace is the multi_target FK scratch at TIER_LITE+ (nullptr at TIER_SHARED)",
            "dbg_fine_rechecked (optional) receives the count of fine rows the broad mask kept",
            MARGIN_PARAM_DOC.replace("a sphere", "a row"), CHECK_SELF_PARAM_DOC]
        func_notes = [
            "Returns true iff the current configuration q is COLLISION-FREE (self + environment).",
            MARGIN_NOTE,
            "Broad tier '" + broad["name"] + "' (covering spheres derived from the rows) rejects clear configs; "
            "only possible collisions run the fine capsule rows. Verdict == fine-only.",
            "Every thread computes the same verdict; the self/env range loops are serial (parallelize = W3 perf TODO)."]
        self.gen_add_func_doc("Collision-free test for configuration q (broad spheres -> fine capsule rows)", func_notes, func_params, None)
        self.gen_add_code_line("template <typename T, int RESOURCE_TIER = GRID_DEFAULT_RESOURCE_TIER>")
        self.gen_add_code_line("__device__")
        self.gen_add_code_line("bool config_free(const T *s_q, const grid::robotModel<T> *d_robotModel, "
                               "const Environment<T> &env, T *s_broad_pos, T *s_broad_r, "
                               "T *s_seg_pos, T *s_row_r, T *d_workspace = nullptr, "
                               "int *dbg_fine_rechecked = nullptr, typename CollisionMargins<T>::type margins = {}, bool check_self = true) {", True)
        self.gen_add_code_line("grid::multi_target_position" + bsfx + "_device<T, RESOURCE_TIER>(s_broad_pos, s_q, d_robotModel, d_workspace);")
        self.gen_add_code_line("load_collision_radii" + bsfx + "<T>(s_broad_r);")
        self.gen_add_sync()
        self.gen_add_code_line("grid::multi_target_position_device<T, RESOURCE_TIER>(s_seg_pos, s_q, d_robotModel, d_workspace);")
        self.gen_add_code_line("load_collision_row_radii<T>(s_row_r);")
        self.gen_add_sync()
        self.gen_add_code_line("return grid_cc_config_free_capsule<T>(env,")
        self.gen_add_code_line("    s_broad_pos, s_broad_r, g_collision_self_cc_ranges" + bsfx + ", NUM_COLLISION_SELF_CC_RANGES" + bcap + ", NUM_COLLISION_SPHERES" + bcap + ", g_collision_sphere_link" + bsfx + ",")
        self.gen_add_code_line("    s_seg_pos, s_row_r, g_collision_self_cc_ranges, NUM_COLLISION_SELF_CC_RANGES, NUM_COLLISION_ROWS, g_collision_row_link, dbg_fine_rechecked, margins, check_self);")
        self.gen_add_end_function()

    # ---- differentiable collision PRIMITIVES + cost, capsule rows ----
    # Same architecture as the sphere path (distance / gradient / pairs / cost value+grad+GN-hess);
    # the row clearance adds the robot-side closest-point parameter t* (s_t) and the gradient
    # composes BOTH endpoint position gradients: d(d_i)/dq = n^T [(1-t*) da/dq + t* db/dq].
    # s_pos_grad is the 2N-target batched gradient; endpoint a of row i is target 2i, b is 2i+1.
    _cc_state_params = [
        "s_q is the vector of joint positions",
        "d_robotModel is the initialized model-specific helpers on the GPU",
        "env is the runtime obstacle set (grid_collision::Environment<T>)",
        "s_seg_pos is caller scratch of size 6*NUM_COLLISION_ROWS (both endpoints per row)",
        "s_row_r is caller scratch of size NUM_COLLISION_ROWS (filled here from the baked radii)",
        "d_workspace is the multi_target FK scratch at TIER_LITE+ (nullptr at TIER_SHARED)"]

    self.gen_add_func_doc("collision_distance: per-row nearest signed clearance d_i(q) + surface normal + robot-side t* (env only)",
                          ["d_i = min over environment obstacles of the signed capsule clearance (>0 clear, <0 penetrating).",
                           "s_t[i] = the core-segment parameter of row i's closest point (the envelope-theorem weight for",
                           "the endpoint gradients). s_dist[i] = +1e30 sentinel when the environment is empty."],
                          ["s_dist is the per-row clearance output (size NUM_COLLISION_ROWS)",
                           "s_normal is the per-row nearest-obstacle unit normal (size 3*NUM_COLLISION_ROWS)",
                           "s_t is the per-row closest-point segment parameter output (size NUM_COLLISION_ROWS)"] + _cc_state_params, None)
    self.gen_add_code_line("template <typename T, int RESOURCE_TIER = GRID_DEFAULT_RESOURCE_TIER>")
    self.gen_add_code_line("__device__")
    self.gen_add_code_line("void collision_distance(T *s_dist, T *s_normal, T *s_t, const T *s_q, const grid::robotModel<T> *d_robotModel, "
                           "const Environment<T> &env, T *s_seg_pos, T *s_row_r, T *d_workspace = nullptr) {", True)
    self.gen_add_code_line("grid::multi_target_position_device<T, RESOURCE_TIER>(s_seg_pos, s_q, d_robotModel, d_workspace);")
    self.gen_add_code_line("load_collision_row_radii<T>(s_row_r);")
    self.gen_add_sync()
    self.gen_add_parallel_loop("i", "NUM_COLLISION_ROWS")
    self.gen_add_code_line("T nx, ny, nz, tt;")
    self.gen_add_code_line("s_dist[i] = grid_cc_nearest_obstacle_capsule<T>(env, grid_cc_row_capsule<T>(s_seg_pos, s_row_r, i), &nx, &ny, &nz, &tt);")
    self.gen_add_code_line("s_normal[3*i+0] = nx; s_normal[3*i+1] = ny; s_normal[3*i+2] = nz; s_t[i] = tt;")
    self.gen_add_end_control_flow()
    self.gen_add_sync()
    self.gen_add_end_function()

    self.gen_add_func_doc("collision_distance_gradient: per-row clearance Jacobian s_ddist[i*NV+vi] = n_i^T [(1-t*) da_i/dq_vi + t* db_i/dq_vi]",
                          ["Also returns s_dist/s_t so a consumer has value + Jacobian in one call.",
                           "Endpoint gradients come from the 2N-target grid::multi_target_position_gradient_device batch.",
                           "s_ddist layout is per-row-major: row i's NV-gradient is s_ddist[i*NV .. i*NV+NV-1]."],
                          ["s_dist is the per-row clearance output (size NUM_COLLISION_ROWS)",
                           "s_ddist is the per-row clearance Jacobian output (size NUM_COLLISION_ROWS*NUM_VEL, row-major)"] +
                          _cc_state_params +
                          ["s_normal is caller scratch of size 3*NUM_COLLISION_ROWS (nearest-obstacle normals)",
                           "s_t is caller scratch of size NUM_COLLISION_ROWS (closest-point segment parameters)",
                           "s_pos_grad is caller scratch of size 3*NUM_VEL*2*NUM_COLLISION_ROWS (batched endpoint dp/dq)"], None)
    self.gen_add_code_line("template <typename T, int RESOURCE_TIER = GRID_DEFAULT_RESOURCE_TIER>")
    self.gen_add_code_line("__device__")
    self.gen_add_code_line("void collision_distance_gradient(T *s_dist, T *s_ddist, const T *s_q, const grid::robotModel<T> *d_robotModel, "
                           "const Environment<T> &env, T *s_seg_pos, T *s_row_r, T *s_normal, T *s_t, T *s_pos_grad, "
                           "T *d_workspace = nullptr) {", True)
    self.gen_add_code_line("collision_distance<T, RESOURCE_TIER>(s_dist, s_normal, s_t, s_q, d_robotModel, env, s_seg_pos, s_row_r, d_workspace);")
    self.gen_add_code_line("grid::multi_target_position_gradient_device<T, RESOURCE_TIER>(s_pos_grad, s_q, d_robotModel, d_workspace);")
    self.gen_add_sync()
    self.gen_add_parallel_loop("ind", "NUM_COLLISION_ROWS * " + str(nv))
    self.gen_add_code_line("int vi = ind % " + str(nv) + "; int i = ind / " + str(nv) + ";")
    self.gen_add_code_line("int jba = 3 * (" + str(nv) + " * (2*i) + vi); int jbb = 3 * (" + str(nv) + " * (2*i+1) + vi);")
    self.gen_add_code_line("T t = s_t[i]; T wa = static_cast<T>(1) - t;")
    self.gen_add_code_line("T gx = wa*s_pos_grad[jba+0] + t*s_pos_grad[jbb+0];")
    self.gen_add_code_line("T gy = wa*s_pos_grad[jba+1] + t*s_pos_grad[jbb+1];")
    self.gen_add_code_line("T gz = wa*s_pos_grad[jba+2] + t*s_pos_grad[jbb+2];")
    self.gen_add_code_line("s_ddist[i*" + str(nv) + " + vi] = s_normal[3*i+0]*gx + s_normal[3*i+1]*gy + s_normal[3*i+2]*gz;")
    self.gen_add_end_control_flow()
    self.gen_add_sync()
    self.gen_add_end_function()

    _cc_pair_note = ("Obstacle o indexes the FLATTENED env: spheres | capsules | cuboids | planes, "
                     "o in [0, n_obs) with n_obs = grid_cc_num_obstacles(env). Pair index is "
                     "pair = i*n_obs + o (row-major).")

    self.gen_add_func_doc("collision_distance_pairs: UN-REDUCED signed clearance d_io(q) + normal + t*, for every (row, obstacle) pair",
                          ["Same SDFs as collision_distance but WITHOUT the min-over-obstacles reduction, which is "
                           "non-smooth precisely where the nearest obstacle switches. Each pair row is smooth in q.",
                           _cc_pair_note,
                           "n_obs == 0 (empty environment) is well-defined: the loop bound is 0 and nothing is written."],
                          ["s_dist is the per-PAIR clearance output (size NUM_COLLISION_ROWS*n_obs, RUNTIME-sized)",
                           "s_normal is the per-PAIR unit surface normal (size 3*NUM_COLLISION_ROWS*n_obs, RUNTIME-sized)",
                           "s_t is the per-PAIR robot-side segment parameter (size NUM_COLLISION_ROWS*n_obs, RUNTIME-sized)"] +
                          _cc_state_params, None)
    self.gen_add_code_line("template <typename T, int RESOURCE_TIER = GRID_DEFAULT_RESOURCE_TIER>")
    self.gen_add_code_line("__device__")
    self.gen_add_code_line("void collision_distance_pairs(T *s_dist, T *s_normal, T *s_t, const T *s_q, const grid::robotModel<T> *d_robotModel, "
                           "const Environment<T> &env, T *s_seg_pos, T *s_row_r, T *d_workspace = nullptr) {", True)
    self.gen_add_code_line("grid::multi_target_position_device<T, RESOURCE_TIER>(s_seg_pos, s_q, d_robotModel, d_workspace);")
    self.gen_add_code_line("load_collision_row_radii<T>(s_row_r);")
    self.gen_add_sync()
    self.gen_add_code_line("const int n_obs = grid_cc_num_obstacles<T>(env);")
    self.gen_add_parallel_loop("ind", "NUM_COLLISION_ROWS * n_obs")
    self.gen_add_code_line("int o = ind % n_obs; int i = ind / n_obs;")
    self.gen_add_code_line("T nx, ny, nz, tt;")
    self.gen_add_code_line("s_dist[ind] = grid_cc_capsule_obstacle_signed<T>(env, o, grid_cc_row_capsule<T>(s_seg_pos, s_row_r, i), &nx, &ny, &nz, &tt);")
    self.gen_add_code_line("s_normal[3*ind+0] = nx; s_normal[3*ind+1] = ny; s_normal[3*ind+2] = nz; s_t[ind] = tt;")
    self.gen_add_end_control_flow()
    self.gen_add_sync()
    self.gen_add_end_function()

    self.gen_add_func_doc("collision_distance_pairs_gradient: per-PAIR clearance Jacobian s_ddist[pair*NV + vi] = n_io^T [(1-t*) da_i/dq_vi + t* db_i/dq_vi]",
                          ["The un-reduced twin of collision_distance_gradient: one NV-row per (row, obstacle) pair, "
                           "each smooth in q. Also returns s_dist/s_t so a consumer has value + Jacobian in one call.",
                           _cc_pair_note,
                           "s_ddist layout is pair-major: pair (i,o)'s NV-gradient is s_ddist[pair*NV .. pair*NV+NV-1]."],
                          ["s_dist is the per-PAIR clearance output (size NUM_COLLISION_ROWS*n_obs, RUNTIME-sized)",
                           "s_ddist is the per-PAIR clearance Jacobian output (size NUM_COLLISION_ROWS*n_obs*NUM_VEL, pair-major, RUNTIME-sized)"] +
                          _cc_state_params +
                          ["s_normal is caller scratch of size 3*NUM_COLLISION_ROWS*n_obs (per-pair normals, RUNTIME-sized)",
                           "s_t is caller scratch of size NUM_COLLISION_ROWS*n_obs (per-pair segment parameters, RUNTIME-sized)",
                           "s_pos_grad is caller scratch of size 3*NUM_VEL*2*NUM_COLLISION_ROWS (batched endpoint dp/dq)"], None)
    self.gen_add_code_line("template <typename T, int RESOURCE_TIER = GRID_DEFAULT_RESOURCE_TIER>")
    self.gen_add_code_line("__device__")
    self.gen_add_code_line("void collision_distance_pairs_gradient(T *s_dist, T *s_ddist, const T *s_q, const grid::robotModel<T> *d_robotModel, "
                           "const Environment<T> &env, T *s_seg_pos, T *s_row_r, T *s_normal, T *s_t, T *s_pos_grad, "
                           "T *d_workspace = nullptr) {", True)
    self.gen_add_code_line("collision_distance_pairs<T, RESOURCE_TIER>(s_dist, s_normal, s_t, s_q, d_robotModel, env, s_seg_pos, s_row_r, d_workspace);")
    self.gen_add_code_line("grid::multi_target_position_gradient_device<T, RESOURCE_TIER>(s_pos_grad, s_q, d_robotModel, d_workspace);")
    self.gen_add_sync()
    self.gen_add_code_line("const int n_obs = grid_cc_num_obstacles<T>(env);")
    self.gen_add_parallel_loop("ind", "NUM_COLLISION_ROWS * n_obs * " + str(nv))
    self.gen_add_code_line("int vi = ind % " + str(nv) + "; int pair = ind / " + str(nv) + "; int i = pair / n_obs;")
    self.gen_add_code_line("int jba = 3 * (" + str(nv) + " * (2*i) + vi); int jbb = 3 * (" + str(nv) + " * (2*i+1) + vi);")
    self.gen_add_code_line("T t = s_t[pair]; T wa = static_cast<T>(1) - t;")
    self.gen_add_code_line("T gx = wa*s_pos_grad[jba+0] + t*s_pos_grad[jbb+0];")
    self.gen_add_code_line("T gy = wa*s_pos_grad[jba+1] + t*s_pos_grad[jbb+1];")
    self.gen_add_code_line("T gz = wa*s_pos_grad[jba+2] + t*s_pos_grad[jbb+2];")
    self.gen_add_code_line("s_ddist[ind] = s_normal[3*pair+0]*gx + s_normal[3*pair+1]*gy + s_normal[3*pair+2]*gz;")
    self.gen_add_end_control_flow()
    self.gen_add_sync()
    self.gen_add_end_function()

    _cc_cost_scalar_params = [
        "margin is the safety distance (cost is a hinge on clearance < margin)",
        "weight is the scalar quadratic penalty weight"]

    self.gen_add_func_doc("collision_cost: value = 1/2 * weight * sum_i max(0, margin - d_i)^2 (environment hinge, capsule rows)",
                          ["Self-contained (no gradient scratch); every thread returns after the serial reduction.",
                           "ACCUMULATE=false overwrites s_out[0]; true adds (fuse with other costs)."],
                          ["s_out is the scalar cost output (s_out[0])"] + _cc_state_params[0:3] + _cc_cost_scalar_params + _cc_state_params[3:], None)
    self.gen_add_code_line("template <typename T, int RESOURCE_TIER = GRID_DEFAULT_RESOURCE_TIER, bool ACCUMULATE = false>")
    self.gen_add_code_line("__device__")
    self.gen_add_code_line("void collision_cost(T *s_out, const T *s_q, const grid::robotModel<T> *d_robotModel, "
                           "const Environment<T> &env, T margin, T weight, "
                           "T *s_seg_pos, T *s_row_r, T *d_workspace = nullptr) {", True)
    self.gen_add_code_line("grid::multi_target_position_device<T, RESOURCE_TIER>(s_seg_pos, s_q, d_robotModel, d_workspace);")
    self.gen_add_code_line("load_collision_row_radii<T>(s_row_r);")
    self.gen_add_sync()
    self.gen_add_serial_ops()
    self.gen_add_code_line("T acc = static_cast<T>(0);")
    self.gen_add_code_line("for (int i = 0; i < NUM_COLLISION_ROWS; ++i) {", True)
    self.gen_add_code_line("T nx, ny, nz, tt;")
    self.gen_add_code_line("T d = grid_cc_nearest_obstacle_capsule<T>(env, grid_cc_row_capsule<T>(s_seg_pos, s_row_r, i), &nx, &ny, &nz, &tt);")
    self.gen_add_code_line("T viol = margin - d;")
    self.gen_add_code_line("if (viol > static_cast<T>(0)) acc += static_cast<T>(0.5) * weight * viol * viol;")
    self.gen_add_end_control_flow()
    self.gen_add_code_line("if (ACCUMULATE) { s_out[0] += acc; } else { s_out[0] = acc; }")
    self.gen_add_end_control_flow()
    self.gen_add_sync()
    self.gen_add_end_function()

    self.gen_add_func_doc("collision_cost_gradient: grad_q[vi] = -sum_i (weight*viol_i) d(d_i)/dq_vi  (viol_i = max(0,margin-d_i))",
                          ["Gradient over q only (size NUM_VEL = " + str(nv) + "); built on collision_distance_gradient.",
                           "ACCUMULATE=false overwrites s_grad_q; true adds."],
                          ["s_grad_q is the q-gradient output (size NUM_VEL)"] + _cc_state_params[0:3] + _cc_cost_scalar_params + _cc_state_params[3:] +
                          ["s_normal is caller scratch of size 3*NUM_COLLISION_ROWS",
                           "s_t is caller scratch of size NUM_COLLISION_ROWS",
                           "s_dist is caller scratch of size NUM_COLLISION_ROWS",
                           "s_ddist is caller scratch of size NUM_COLLISION_ROWS*NUM_VEL (row-major clearance Jacobian)",
                           "s_pos_grad is caller scratch of size 3*NUM_VEL*2*NUM_COLLISION_ROWS (batched endpoint dp/dq)"], None)
    self.gen_add_code_line("template <typename T, int RESOURCE_TIER = GRID_DEFAULT_RESOURCE_TIER, bool ACCUMULATE = false>")
    self.gen_add_code_line("__device__")
    self.gen_add_code_line("void collision_cost_gradient(T *s_grad_q, const T *s_q, const grid::robotModel<T> *d_robotModel, "
                           "const Environment<T> &env, T margin, T weight, "
                           "T *s_seg_pos, T *s_row_r, T *s_normal, T *s_t, T *s_dist, T *s_ddist, T *s_pos_grad, "
                           "T *d_workspace = nullptr) {", True)
    self.gen_add_code_line("collision_distance_gradient<T, RESOURCE_TIER>(s_dist, s_ddist, s_q, d_robotModel, env, s_seg_pos, s_row_r, s_normal, s_t, s_pos_grad, d_workspace);")
    self.gen_add_parallel_loop("vi", str(nv))
    self.gen_add_code_line("T g = static_cast<T>(0);")
    self.gen_add_code_line("for (int i = 0; i < NUM_COLLISION_ROWS; ++i) {", True)
    self.gen_add_code_line("T viol = margin - s_dist[i];")
    self.gen_add_code_line("if (viol > static_cast<T>(0)) g += (weight * viol) * s_ddist[i*" + str(nv) + " + vi];")
    self.gen_add_end_control_flow()
    self.gen_add_code_line("if (ACCUMULATE) { s_grad_q[vi] += -g; } else { s_grad_q[vi] = -g; }")
    self.gen_add_end_control_flow()
    self.gen_add_sync()
    self.gen_add_end_function()

    self.gen_add_func_doc("collision_cost_hessian: GN hessian H[vi,vj] = sum_{active i} weight d(d_i)/dq_vi d(d_i)/dq_vj",
                          ["NUM_VEL x NUM_VEL (= " + str(nv) + "x" + str(nv) + ") column-major; PSD by construction; built on "
                           "collision_distance_gradient. GN term only (residual-weighted SDF curvature dropped -- the "
                           "ratified PSD choice; full-Newton collision hessian = labeled TODO).",
                           "ACCUMULATE=false overwrites; true adds."],
                          ["s_hess is the NUM_VEL x NUM_VEL column-major hessian output"] + _cc_state_params[0:3] + _cc_cost_scalar_params + _cc_state_params[3:] +
                          ["s_normal is caller scratch of size 3*NUM_COLLISION_ROWS",
                           "s_t is caller scratch of size NUM_COLLISION_ROWS",
                           "s_dist is caller scratch of size NUM_COLLISION_ROWS",
                           "s_ddist is caller scratch of size NUM_COLLISION_ROWS*NUM_VEL (row-major clearance Jacobian)",
                           "s_pos_grad is caller scratch of size 3*NUM_VEL*2*NUM_COLLISION_ROWS (batched endpoint dp/dq)"], None)
    self.gen_add_code_line("template <typename T, int RESOURCE_TIER = GRID_DEFAULT_RESOURCE_TIER, bool ACCUMULATE = false>")
    self.gen_add_code_line("__device__")
    self.gen_add_code_line("void collision_cost_hessian(T *s_hess, const T *s_q, const grid::robotModel<T> *d_robotModel, "
                           "const Environment<T> &env, T margin, T weight, "
                           "T *s_seg_pos, T *s_row_r, T *s_normal, T *s_t, T *s_dist, T *s_ddist, T *s_pos_grad, "
                           "T *d_workspace = nullptr) {", True)
    self.gen_add_code_line("collision_distance_gradient<T, RESOURCE_TIER>(s_dist, s_ddist, s_q, d_robotModel, env, s_seg_pos, s_row_r, s_normal, s_t, s_pos_grad, d_workspace);")
    self.gen_add_parallel_loop("ind", str(nv * nv))
    self.gen_add_code_line("int row = ind % " + str(nv) + "; int col = ind / " + str(nv) + ";")
    self.gen_add_code_line(GRAM_INDICES)
    self.gen_add_code_line("T h = static_cast<T>(0);")
    self.gen_add_code_line("for (int i = 0; i < NUM_COLLISION_ROWS; ++i) {", True)
    self.gen_add_code_line("if ((margin - s_dist[i]) > static_cast<T>(0)) h += weight * s_ddist[i*" + str(nv) + " + gram_i] * s_ddist[i*" + str(nv) + " + gram_j];")
    self.gen_add_end_control_flow()
    self.gen_add_code_line("if (ACCUMULATE) { s_hess[ind] += h; } else { s_hess[ind] = h; }")
    self.gen_add_end_control_flow()
    self.gen_add_sync()
    self.gen_add_end_function()

    self.gen_add_end_control_flow()  # close namespace grid_collision
