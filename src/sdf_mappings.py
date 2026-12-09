import math
import torch
from dataclasses import replace

from model import SDFNode
from sdf import sdBox, sdRingSegment, sdSegment, sdCappedCylinder, sdCappedCone, sdPoint, SdfType
from utils import quat_apply, quat_multiply, quat_from_axis_angle, quat_between_vectors


# =====================================================================
# Geometric & Quaternion Helpers
# =====================================================================
# Note on SDFNode transform convention:
#   transformed = quat_apply(self.rotation, p) - self.translation
#   => local_origin in world = quat_apply(quat_inv(rotation), translation)
#   => local_vec v in world = quat_apply(quat_inv(rotation), v)
#   To shift local origin by local_offset (so new local p' = old local p - local_offset):
#   new_translation = old_translation + local_offset
#   To left-multiply local frame by q_delta (so new local p' = quat_apply(q_delta, old local p)):
#   new_rotation = quat_mul(q_delta, old_rotation)
#   new_translation = quat_apply(q_delta, old_translation)

def _transform_local_frame(node: SDFNode, local_offset: torch.Tensor | None = None, q_delta: torch.Tensor | None = None):
    """
    Updates node's (rotation, translation) when local coordinates change via:
      p_new = quat_apply(q_delta, p_old - local_offset)
    local_offset: (1, 1, 3) in old local frame
    q_delta: (1, 1, 4) rotation mapping old local axes to new local axes
    """
    rot = node.rotation
    trans = node.translation
    if local_offset is not None:
        trans = trans + local_offset
    if q_delta is not None:
        rot = quat_multiply(q_delta, rot)
        trans = quat_apply(q_delta, trans)
    return rot, trans

def _make_node(src: SDFNode, func: SdfType, params_list: list[torch.Tensor], inflate: torch.Tensor, rotation: torch.Tensor | None = None, translation: torch.Tensor | None = None) -> SDFNode:
    params = torch.stack([p.reshape(1, 1, 1) for p in params_list], dim=1) if params_list else src.params[:, :0]
    return SDFNode(
        func=func,
        id=src.id.clone(),
        rotation=rotation if rotation is not None else src.rotation.clone(),
        translation=translation if translation is not None else src.translation.clone(),
        inflate=inflate.reshape(1, 1),
        smoothing=src.smoothing.clone(),
        sign=src.sign.clone(),
        params=params,
    )

# Primitive local geometry conventions (verified from SDF implementations):
# - sdPoint:          origin (0,0,0), params: []
# - sdBox(h,w,l):     half-extents (h, w, l) along (X, Y, Z), centered at (0,0,0)
# - sdRingSegment(theta, r): arc in XY plane, symmetric around +Y axis, angle theta in [-pi, pi],
#                     radius r along Y, ring axis along Z. Endpoints at ( +-r*sin(theta/2), r*cos(theta/2), 0 ).
#                     Arc midpoint at (0, r, 0).
# - sdSegment(h):     segment along +Y from (0,0,0) to (0, h, 0), midpoint at (0, h/2, 0).
# - sdCappedCylinder(r, h): axis along Z, half-height h (Z in [-h, h]), radius r in XY.
# - sdCappedCone(h, r1, r2): axis along Z, half-height h (Z in [-h, h]), radius r1 at Z=-h, r2 at Z=+h.


# =====================================================================
# 1. ALL -> BOX (Oriented bounding rounded box, half the original inflate)
# =====================================================================

def ring_segment_to_box(node: SDFNode) -> SDFNode:
    theta = node.params[:, 0].abs().clamp(max=math.pi)
    r = node.params[:, 1].abs()
    inf = node.inflate.abs()
    new_inf = 0.5 * inf
    pad = inf - new_inf  # 0.5 * inf

    half_t = 0.5 * theta
    # Tight AABB in XY plane of ring segment spine:
    # X spans [-r*sin(half_t), +r*sin(half_t)]
    # Y spans [r*cos(half_t), r]
    hx = r * torch.sin(half_t) + pad
    y_min = r * torch.cos(half_t)
    y_max = r
    hy = 0.5 * (y_max - y_min) + pad
    hz = pad.clone()
    y_center = 0.5 * (y_min + y_max)

    offset = torch.cat([torch.zeros_like(y_center), y_center, torch.zeros_like(y_center)], dim=-1).reshape(1, 1, 3)
    rot, trans = _transform_local_frame(node, local_offset=offset)
    return _make_node(node, sdBox, [hx, hy, hz], new_inf, rot, trans)

def segment_to_box(node: SDFNode) -> SDFNode:
    h = node.params[:, 0].abs()
    # review: inf / new_inf / pad boilerplate repeats in every *_to_box (and others)
    inf = node.inflate.abs()
    new_inf = 0.5 * inf
    pad = 0.5 * inf

    hx = pad
    hy = 0.5 * h + pad
    hz = pad
    # review: the `zeros_like + [..., 1:2] = v.reshape(1,1,1)` offset pattern repeats throughout this file; add a helper
    offset = torch.zeros_like(node.translation)
    offset[..., 1:2] = 0.5 * h.reshape(1, 1, 1)
    rot, trans = _transform_local_frame(node, local_offset=offset)
    return _make_node(node, sdBox, [hx, hy, hz], new_inf, rot, trans)

def cylinder_to_box(node: SDFNode) -> SDFNode:
    r = node.params[:, 0].abs()
    h = node.params[:, 1].abs()
    inf = node.inflate.abs()
    new_inf = 0.5 * inf
    pad = 0.5 * inf

    hx = r + pad
    hy = r + pad
    hz = h + pad
    return _make_node(node, sdBox, [hx, hy, hz], new_inf)

def cone_to_box(node: SDFNode) -> SDFNode:
    h = node.params[:, 0].abs()
    r1 = node.params[:, 1].abs()
    r2 = node.params[:, 2].abs()
    inf = node.inflate.abs()
    new_inf = 0.5 * inf
    pad = 0.5 * inf

    r_max = torch.maximum(r1, r2)
    hx = r_max + pad
    hy = r_max + pad
    hz = h + pad
    return _make_node(node, sdBox, [hx, hy, hz], new_inf)

def point_to_box(node: SDFNode) -> SDFNode:
    inf = node.inflate.abs()
    new_inf = 0.5 * inf
    pad = 0.5 * inf
    return _make_node(node, sdBox, [pad, pad, pad], new_inf)


# =====================================================================
# 2. ALL -> RING SEGMENT
# =====================================================================

def box_to_ring_segment(node: SDFNode) -> SDFNode:
    # Box half-extents (hx, hy, hz), full dims (2*hx, 2*hy, 2*hz)
    # Ring axis along shortest dim; inflate = 1/2 shortest dim; best fitting ring segment
    dims = node.params[:, :3].abs().reshape(1, 3)  # half-extents (hx, hy, hz)
    inf = node.inflate.abs().reshape(1, 1)

    short_idx = torch.argmin(dims, dim=-1).item()
    # Permute axes so shortest dim maps to Z (ring axis), and of the remaining two,
    # the longer becomes X (chord width) and the shorter becomes Y (sagitta/depth).
    rem = [i for i in range(3) if i != short_idx]
    if dims[0, rem[0]] >= dims[0, rem[1]]:
        x_idx, y_idx = rem[0], rem[1]
    else:
        x_idx, y_idx = rem[1], rem[0]
    z_idx = short_idx

    # Build orthonormal basis mapping old (x_idx, y_idx, z_idx) -> new (X, Y, Z)
    basis = torch.zeros((1, 1, 3, 3), dtype=dims.dtype, device=dims.device)
    basis[0, 0, 0, x_idx] = 1.0
    basis[0, 0, 1, y_idx] = 1.0
    basis[0, 0, 2, z_idx] = 1.0
    # Ensure right-handedness (det = +1) by flipping X if needed
    if torch.linalg.det(basis[0, 0]) < 0:
        basis[0, 0, 0, :] *= -1.0

    # review: hand-rolled matrix->quat builds (w,x,y,z) at the end, but the codebase uses (x,y,z,w) (see utils.quat_apply), so the rotation is wrong for some axis permutations (e.g. box half-extents (0.4, 0.05, 0.25): IoU with the box 0.03 as-is vs 0.29 with quat_from_matrix). It also duplicates utils.quat_from_matrix: use quat_from_matrix(m)
    # Convert rotation matrix to quaternion (w, x, y, z)
    m = basis[0, 0]
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = 0.5 / torch.sqrt(tr + 1.0)
        qw = 0.25 / s
        qx = (m[2, 1] - m[1, 2]) * s
        qy = (m[0, 2] - m[2, 0]) * s
        qz = (m[1, 0] - m[0, 1]) * s
    elif (m[0, 0] > m[1, 1]) and (m[0, 0] > m[2, 2]):
        s = 2.0 * torch.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        qw = (m[2, 1] - m[1, 2]) / s
        qx = 0.25 * s
        qy = (m[0, 1] + m[1, 0]) / s
        qz = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * torch.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        qw = (m[0, 2] - m[2, 0]) / s
        qx = (m[0, 1] + m[1, 0]) / s
        qy = 0.25 * s
        qz = (m[1, 2] + m[2, 1]) / s
    else:
        s = 2.0 * torch.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        qw = (m[1, 0] - m[0, 1]) / s
        qx = (m[0, 2] + m[2, 0]) / s
        qy = (m[1, 2] + m[2, 1]) / s
        qz = 0.25 * s
    q_delta = torch.stack([qw, qx, qy, qz]).reshape(1, 1, 4)

    # Full dimensions including original inflate
    full_x = 2.0 * (dims[:, x_idx:x_idx+1] + inf)
    full_y = 2.0 * (dims[:, y_idx:y_idx+1] + inf)
    full_z = 2.0 * (dims[:, z_idx:z_idx+1] + inf)

    # New inflate = 1/2 shortest dim
    new_inf = 0.5 * full_z

    # Fit arc spine inside the (full_x, full_y) rectangle:
    # Spine half-chord c = max(full_x/2 - new_inf, eps), sagitta s = max(full_y - 2*new_inf, eps)
    # review: there is no square-ish special case; a semicircle only comes from the s_sag <= c clamp
    # If square-ish (full_x ~= full_y), forms a semi-circle (theta = pi, r = c).
    # Otherwise, circular arc with chord 2c and sagitta s: r = (c^2 + s^2) / (2s), theta = 2*atan2(c, r - s).
    c = (0.5 * full_x - new_inf).clamp_min(1e-4)
    s_sag = (full_y - 2.0 * new_inf).clamp_min(1e-4)
    # Clamp sagitta <= c so theta <= pi
    s_sag = torch.minimum(s_sag, c)
    r = (c * c + s_sag * s_sag) / (2.0 * s_sag)
    theta = (2.0 * torch.atan2(c, (r - s_sag).clamp_min(0.0))).clamp(max=math.pi)

    # Ring center sits at y_offset = -(r - s_sag/2) in the rotated box frame so the arc's
    # bounding box [r*cos(theta/2), r] is centered at the box origin (0,0,0).
    y_arc_center = 0.5 * (r * torch.cos(0.5 * theta) + r)
    # In rotated frame, box center is at 0; shifting local origin by -y_arc_center puts arc at 0
    rot, trans = _transform_local_frame(node, q_delta=q_delta)
    offset_after_rot = torch.zeros_like(trans)
    offset_after_rot[..., 1:2] = -y_arc_center.reshape(1, 1, 1)
    # review: two-step 'rotate then offset' via replace() repeats in segment_to_ring_segment, box_to_segment, cylinder_to_segment, cone_to_segment; add a post-rotation offset arg to _transform_local_frame
    rot, trans = _transform_local_frame(
        replace(node, rotation=rot, translation=trans),
        local_offset=offset_after_rot,
    )
    return _make_node(node, sdRingSegment, [theta, r], new_inf, rot, trans)

def segment_to_ring_segment(node: SDFNode) -> SDFNode:
    # Represent segment (along +Y from 0 to h) by a ~15 degree arc with endpoints matching (0,0,0) and (0,h,0)
    h = node.params[:, 0].abs().clamp_min(1e-5)
    theta = torch.full_like(h, math.radians(15.0))
    half_t = 0.5 * theta
    # Chord length = 2 * r * sin(theta/2) = h  =>  r = h / (2 * sin(theta/2))
    r = h / (2.0 * torch.sin(half_t))

    # In RingSegment frame, endpoints are (-r*sin(half_t), r*cos(half_t), 0) and (+r*sin(half_t), r*cos(half_t), 0).
    # Rotate by +90 deg around Z so RingSegment +X aligns with Segment +Y, and RingSegment +Y aligns with Segment -X.
    # Then endpoints become (r*cos(half_t), -h/2, 0) and (r*cos(half_t), +h/2, 0).
    # Shift by (-r*cos(half_t), +h/2, 0) so endpoints sit at (0,0,0) and (0,h,0).
    # review: unit-axis tensor construction repeats in many mappers (x/y/z_axis); add a helper
    z_axis = torch.tensor([[[0.0, 0.0, 1.0]]], dtype=h.dtype, device=h.device)
    q_delta = quat_from_axis_angle(z_axis, torch.full((1, 1, 1), 0.5 * math.pi, dtype=h.dtype, device=h.device))

    # First translate segment so midpoint (0, h/2, 0) is at origin, then rotate, then offset ring center
    mid_offset = torch.zeros_like(node.translation)
    mid_offset[..., 1:2] = 0.5 * h.reshape(1, 1, 1)
    rot, trans = _transform_local_frame(node, local_offset=mid_offset, q_delta=q_delta)

    ring_offset = torch.zeros_like(trans)
    ring_offset[..., 1:2] = -(r * torch.cos(half_t)).reshape(1, 1, 1)
    rot, trans = _transform_local_frame(
        replace(node, rotation=rot, translation=trans),
        local_offset=ring_offset,
    )
    return _make_node(node, sdRingSegment, [theta, r], node.inflate.abs(), rot, trans)

def cylinder_to_ring_segment(node: SDFNode) -> SDFNode:
    # review: 'full/near-full ring' / 'torus-like' is wrong: theta = pi is clipped to a semicircle by sdRingSegment, so a stubby cylinder becomes half a torus
    # Use segment mapping if long (h > r), or use torus (full/near-full ring) if stubby (h <= r)
    r_cyl = node.params[:, 0].abs()
    h_cyl = node.params[:, 1].abs()
    inf = node.inflate.abs()

    if (h_cyl > r_cyl).item():
        seg = cylinder_to_segment(node)
        return segment_to_ring_segment(seg)
    else:
        # Stubby cylinder -> torus-like ring segment in XY plane (axis already Z!)
        theta = torch.full_like(r_cyl, math.pi)
        # Tube radius = half-height + inf; major radius = max(r_cyl - half-height, 0)
        new_inf = h_cyl + inf
        r_ring = (r_cyl - h_cyl).clamp_min(1e-4)
        return _make_node(node, sdRingSegment, [theta, r_ring], new_inf)

def cone_to_ring_segment(node: SDFNode) -> SDFNode:
    cyl = cone_to_cylinder(node)
    return cylinder_to_ring_segment(cyl)

def point_to_ring_segment(node: SDFNode) -> SDFNode:
    inf = node.inflate.abs()
    # review: rand is pointless: 180 + rand*180 deg is always clamped to pi
    # angle = random >= 180 deg (clamped to pi since sdRingSegment clips |theta| to pi)
    rand_deg = 180.0 + 180.0 * torch.rand_like(inf)
    theta = torch.deg2rad(rand_deg).clamp(max=math.pi)
    radius = 0.5 * inf
    new_inf = 0.5 * inf
    return _make_node(node, sdRingSegment, [theta, radius], new_inf)


# =====================================================================
# 3. ALL -> CYLINDER
# =====================================================================

def box_to_cylinder(node: SDFNode) -> SDFNode:
    # Squarest face becomes end cap; length is remaining axis; same inflate
    dims = node.params[:, :3].abs().reshape(1, 3)  # (hx, hy, hz)
    # Pairwise aspect ratios of faces: (1,2)->axis 0, (0,2)->axis 1, (0,1)->axis 2
    d0, d1, d2 = dims[0, 0], dims[0, 1], dims[0, 2]
    diff_0 = (d1 - d2).abs() / (d1 + d2).clamp_min(1e-8)
    diff_1 = (d0 - d2).abs() / (d0 + d2).clamp_min(1e-8)
    diff_2 = (d0 - d1).abs() / (d0 + d1).clamp_min(1e-8)
    axis_idx = torch.argmin(torch.stack([diff_0, diff_1, diff_2])).item()

    rem = [i for i in range(3) if i != axis_idx]
    # review: comment says geometric mean, but the code uses the arithmetic mean
    # Geometric mean of the two cap half-extents preserves cross-sectional area (pi*r^2 ~= 4*a*b or inscribed/avg)
    r = 0.5 * (dims[:, rem[0]:rem[0]+1] + dims[:, rem[1]:rem[1]+1])
    h = dims[:, axis_idx:axis_idx+1]

    # Rotate chosen axis to Z
    src_axis = torch.zeros((1, 1, 3), dtype=dims.dtype, device=dims.device)
    src_axis[0, 0, axis_idx] = 1.0
    z_axis = torch.tensor([[[0.0, 0.0, 1.0]]], dtype=dims.dtype, device=dims.device)
    q_delta = quat_between_vectors(src_axis, z_axis)
    rot, trans = _transform_local_frame(node, q_delta=q_delta)
    return _make_node(node, sdCappedCylinder, [r, h], node.inflate.abs(), rot, trans)

def ring_segment_to_cylinder(node: SDFNode) -> SDFNode:
    theta = node.params[:, 0].abs().clamp(max=math.pi)
    r = node.params[:, 1].abs()
    inf = node.inflate.abs()

    if (theta < math.pi).item():
        # Cylinder between endpoints:
        # Endpoints in RingSegment frame: (-r*sin(t/2), r*cos(t/2), 0) and (+r*sin(t/2), r*cos(t/2), 0)
        # Chord vector is along +X, length = 2*r*sin(t/2), midpoint = (0, r*cos(t/2), 0)
        half_t = 0.5 * theta
        h_cyl = r * torch.sin(half_t)
        r_cyl = 0.5 * inf
        new_inf = 0.5 * inf

        mid = torch.zeros_like(node.translation)
        mid[..., 1:2] = (r * torch.cos(half_t)).reshape(1, 1, 1)
        x_axis = torch.tensor([[[1.0, 0.0, 0.0]]], dtype=r.dtype, device=r.device)
        z_axis = torch.tensor([[[0.0, 0.0, 1.0]]], dtype=r.dtype, device=r.device)
        q_delta = quat_between_vectors(x_axis, z_axis)
        rot, trans = _transform_local_frame(node, local_offset=mid, q_delta=q_delta)
        return _make_node(node, sdCappedCylinder, [r_cyl, h_cyl], new_inf, rot, trans)
    # review: at theta == pi this builds a full-circle cylinder around the ring center for a semicircle, a discontinuous jump from the theta < pi branch
    else:
        # Bounding cylinder (axis already Z)
        r_cyl = r + 0.5 * inf
        h_cyl = 0.5 * inf
        new_inf = 0.5 * inf
        return _make_node(node, sdCappedCylinder, [r_cyl, h_cyl], new_inf)

def segment_to_cylinder(node: SDFNode) -> SDFNode:
    # Segment along +Y from 0 to h -> Cylinder along Z from -h/2 to +h/2
    h_seg = node.params[:, 0].abs()
    inf = node.inflate.abs()
    h_cyl = 0.5 * h_seg
    r_cyl = 0.5 * inf
    new_inf = 0.5 * inf

    mid = torch.zeros_like(node.translation)
    mid[..., 1:2] = h_cyl.reshape(1, 1, 1)
    y_axis = torch.tensor([[[0.0, 1.0, 0.0]]], dtype=h_seg.dtype, device=h_seg.device)
    z_axis = torch.tensor([[[0.0, 0.0, 1.0]]], dtype=h_seg.dtype, device=h_seg.device)
    q_delta = quat_between_vectors(y_axis, z_axis)
    rot, trans = _transform_local_frame(node, local_offset=mid, q_delta=q_delta)
    return _make_node(node, sdCappedCylinder, [r_cyl, h_cyl], new_inf, rot, trans)

def cone_to_cylinder(node: SDFNode) -> SDFNode:
    h = node.params[:, 0].abs()
    r1 = node.params[:, 1].abs()
    r2 = node.params[:, 2].abs()
    r_avg = 0.5 * (r1 + r2)
    return _make_node(node, sdCappedCylinder, [r_avg, h], node.inflate.abs())

def point_to_cylinder(node: SDFNode) -> SDFNode:
    inf = node.inflate.abs()
    r = 0.5 * inf
    h = 0.5 * inf
    new_inf = 0.5 * inf
    return _make_node(node, sdCappedCylinder, [r, h], new_inf)


# =====================================================================
# 4. ALL -> CONE (Same mapping as cylinder, then convert to truncated cone)
# =====================================================================

def _cylinder_node_to_cone(cyl: SDFNode) -> SDFNode:
    # sdCappedCylinder(r, h) -> sdCappedCone(h, r1, r2) with r1 = r2 = r
    r = cyl.params[:, 0].abs()
    h = cyl.params[:, 1].abs()
    return _make_node(cyl, sdCappedCone, [h, r, r], cyl.inflate.abs())

def box_to_cone(node: SDFNode) -> SDFNode:
    return _cylinder_node_to_cone(box_to_cylinder(node))

def ring_segment_to_cone(node: SDFNode) -> SDFNode:
    return _cylinder_node_to_cone(ring_segment_to_cylinder(node))

def segment_to_cone(node: SDFNode) -> SDFNode:
    return _cylinder_node_to_cone(segment_to_cylinder(node))

def cylinder_to_cone(node: SDFNode) -> SDFNode:
    return _cylinder_node_to_cone(node)

def point_to_cone(node: SDFNode) -> SDFNode:
    return _cylinder_node_to_cone(point_to_cylinder(node))


# =====================================================================
# 5. ALL -> POINT
# =====================================================================

def box_to_point(node: SDFNode) -> SDFNode:
    # review: radius = mean *full* dimension + inflate, about 2x the mean half-extent, so the sphere is usually much bigger than the source (same in cylinder_to_point)
    # Center point; inflate = avg size + inflate (full size = 2 * half-extent)
    dims = node.params[:, :3].abs()
    avg_size = (2.0 * dims).mean(dim=1)
    new_inf = avg_size + node.inflate.abs()
    return _make_node(node, sdPoint, [], new_inf)

def ring_segment_to_point(node: SDFNode) -> SDFNode:
    # Center of mass of uniform circular arc of angle theta, radius r:
    # y_cm = r * sin(theta/2) / (theta/2) along +Y (or r when theta -> 0)
    theta = node.params[:, 0].abs().clamp(max=math.pi)
    r = node.params[:, 1].abs()
    half_t = 0.5 * theta
    sinc = torch.where(half_t > 1e-5, torch.sin(half_t) / half_t.clamp_min(1e-5), torch.ones_like(half_t))
    y_cm = r * sinc

    offset = torch.zeros_like(node.translation)
    offset[..., 1:2] = y_cm.reshape(1, 1, 1)
    rot, trans = _transform_local_frame(node, local_offset=offset)
    return _make_node(node, sdPoint, [], node.inflate.abs(), rot, trans)

def segment_to_point(node: SDFNode) -> SDFNode:
    # Center of mass at (0, h/2, 0); same inflate
    h = node.params[:, 0].abs()
    offset = torch.zeros_like(node.translation)
    offset[..., 1:2] = (0.5 * h).reshape(1, 1, 1)
    rot, trans = _transform_local_frame(node, local_offset=offset)
    return _make_node(node, sdPoint, [], node.inflate.abs(), rot, trans)

def cylinder_to_point(node: SDFNode) -> SDFNode:
    # See box: avg size + inflate (full dims: 2*r, 2*r, 2*h)
    r = node.params[:, 0].abs()
    h = node.params[:, 1].abs()
    avg_size = (2.0 * r + 2.0 * r + 2.0 * h) / 3.0
    new_inf = avg_size + node.inflate.abs()
    return _make_node(node, sdPoint, [], new_inf)

def cone_to_point(node: SDFNode) -> SDFNode:
    # See cylinder
    return cylinder_to_point(cone_to_cylinder(node))


# =====================================================================
# 6. ALL -> SEGMENT
# =====================================================================

def box_to_segment(node: SDFNode) -> SDFNode:
    # l = longest dim; inflate = 1/2 shortest dim + inflate
    dims = node.params[:, :3].abs().reshape(1, 3)  # half-extents
    inf = node.inflate.abs().reshape(1, 1)

    long_idx = torch.argmax(dims, dim=-1).item()
    short_idx = torch.argmin(dims, dim=-1).item()

    # Full longest dim = 2 * half_long; 1/2 shortest dim = half_short
    l_seg = 2.0 * dims[:, long_idx:long_idx+1]
    new_inf = dims[:, short_idx:short_idx+1] + inf

    # Rotate longest axis to +Y, then shift origin to start of segment (0, -l_seg/2, 0)
    src_axis = torch.zeros((1, 1, 3), dtype=dims.dtype, device=dims.device)
    src_axis[0, 0, long_idx] = 1.0
    y_axis = torch.tensor([[[0.0, 1.0, 0.0]]], dtype=dims.dtype, device=dims.device)
    q_delta = quat_between_vectors(src_axis, y_axis)
    rot, trans = _transform_local_frame(node, q_delta=q_delta)

    start_offset = torch.zeros_like(trans)
    start_offset[..., 1:2] = (-0.5 * l_seg).reshape(1, 1, 1)
    rot, trans = _transform_local_frame(
        replace(node, rotation=rot, translation=trans),
        local_offset=start_offset,
    )
    return _make_node(node, sdSegment, [l_seg], new_inf, rot, trans)

def ring_segment_to_segment(node: SDFNode) -> SDFNode:
    # Segment between endpoints with same inflate
    # Endpoints: p1 = (-r*sin(t/2), r*cos(t/2), 0), p2 = (+r*sin(t/2), r*cos(t/2), 0)
    theta = node.params[:, 0].abs().clamp(max=math.pi)
    r = node.params[:, 1].abs()
    half_t = 0.5 * theta
    l_seg = 2.0 * r * torch.sin(half_t)

    # Start at p1, align +X (p2 - p1 direction) to +Y
    p1 = torch.zeros_like(node.translation)
    p1[..., 0:1] = (-0.5 * l_seg).reshape(1, 1, 1)
    p1[..., 1:2] = (r * torch.cos(half_t)).reshape(1, 1, 1)
    x_axis = torch.tensor([[[1.0, 0.0, 0.0]]], dtype=r.dtype, device=r.device)
    y_axis = torch.tensor([[[0.0, 1.0, 0.0]]], dtype=r.dtype, device=r.device)
    q_delta = quat_between_vectors(x_axis, y_axis)
    rot, trans = _transform_local_frame(node, local_offset=p1, q_delta=q_delta)
    return _make_node(node, sdSegment, [l_seg], node.inflate.abs(), rot, trans)

def cylinder_to_segment(node: SDFNode) -> SDFNode:
    # Bounding capsule along cylinder Z axis:
    # Cylinder spans Z in [-h - inf, h + inf] with radius r + inf.
    # Capsule of radius R_cap = r + inf has hemispherical caps extending R_cap past endpoints,
    # so spine half-length is max(h + inf - R_cap, 0) = max(h - r, 0).
    r = node.params[:, 0].abs()
    h = node.params[:, 1].abs()
    inf = node.inflate.abs()

    new_inf = r + inf
    half_spine = (h - r).clamp_min(0.0)
    l_seg = 2.0 * half_spine

    # Rotate Z to +Y, shift origin to -half_spine along +Y
    z_axis = torch.tensor([[[0.0, 0.0, 1.0]]], dtype=r.dtype, device=r.device)
    y_axis = torch.tensor([[[0.0, 1.0, 0.0]]], dtype=r.dtype, device=r.device)
    q_delta = quat_between_vectors(z_axis, y_axis)
    rot, trans = _transform_local_frame(node, q_delta=q_delta)

    start_offset = torch.zeros_like(trans)
    start_offset[..., 1:2] = (-half_spine).reshape(1, 1, 1)
    rot, trans = _transform_local_frame(
        replace(node, rotation=rot, translation=trans),
        local_offset=start_offset,
    )
    return _make_node(node, sdSegment, [l_seg], new_inf, rot, trans)

def cone_to_segment(node: SDFNode) -> SDFNode:
    # Bounding capsule along cone Z axis:
    # Radius R_cap = max(r1, r2) + inf; spine endpoints shifted inward from +/- (h + inf)
    # by R_cap at each end (clamped so endpoints don't cross).
    h = node.params[:, 0].abs()
    r1 = node.params[:, 1].abs()
    r2 = node.params[:, 2].abs()
    inf = node.inflate.abs()

    r_max = torch.maximum(r1, r2)
    new_inf = r_max + inf
    z_min = (-h + r_max).clamp(max=0.0)
    z_max = (h - r_max).clamp(min=0.0)
    l_seg = (z_max - z_min).clamp_min(0.0)

    z_axis = torch.tensor([[[0.0, 0.0, 1.0]]], dtype=h.dtype, device=h.device)
    y_axis = torch.tensor([[[0.0, 1.0, 0.0]]], dtype=h.dtype, device=h.device)
    q_delta = quat_between_vectors(z_axis, y_axis)
    rot, trans = _transform_local_frame(node, q_delta=q_delta)

    start_offset = torch.zeros_like(trans)
    start_offset[..., 1:2] = z_min.reshape(1, 1, 1)
    rot, trans = _transform_local_frame(
        replace(node, rotation=rot, translation=trans),
        local_offset=start_offset,
    )
    return _make_node(node, sdSegment, [l_seg], new_inf, rot, trans)

def point_to_segment(node: SDFNode) -> SDFNode:
    inf = node.inflate.abs()
    l_seg = 0.5 * inf
    new_inf = 0.5 * inf
    # Center segment around original point
    start_offset = torch.zeros_like(node.translation)
    start_offset[..., 1:2] = (-0.5 * l_seg).reshape(1, 1, 1)
    rot, trans = _transform_local_frame(node, local_offset=start_offset)
    return _make_node(node, sdSegment, [l_seg], new_inf, rot, trans)


# =====================================================================
# Dispatch Table
# =====================================================================

SHAPE_MAPPERS = {
    (sdRingSegment, sdBox): ring_segment_to_box,
    (sdSegment, sdBox): segment_to_box,
    (sdCappedCylinder, sdBox): cylinder_to_box,
    (sdCappedCone, sdBox): cone_to_box,
    (sdPoint, sdBox): point_to_box,

    (sdBox, sdRingSegment): box_to_ring_segment,
    (sdSegment, sdRingSegment): segment_to_ring_segment,
    (sdCappedCylinder, sdRingSegment): cylinder_to_ring_segment,
    (sdCappedCone, sdRingSegment): cone_to_ring_segment,
    (sdPoint, sdRingSegment): point_to_ring_segment,

    (sdBox, sdCappedCylinder): box_to_cylinder,
    (sdRingSegment, sdCappedCylinder): ring_segment_to_cylinder,
    (sdSegment, sdCappedCylinder): segment_to_cylinder,
    (sdCappedCone, sdCappedCylinder): cone_to_cylinder,
    (sdPoint, sdCappedCylinder): point_to_cylinder,

    (sdBox, sdCappedCone): box_to_cone,
    (sdRingSegment, sdCappedCone): ring_segment_to_cone,
    (sdSegment, sdCappedCone): segment_to_cone,
    (sdCappedCylinder, sdCappedCone): cylinder_to_cone,
    (sdPoint, sdCappedCone): point_to_cone,

    (sdBox, sdPoint): box_to_point,
    (sdRingSegment, sdPoint): ring_segment_to_point,
    (sdSegment, sdPoint): segment_to_point,
    (sdCappedCylinder, sdPoint): cylinder_to_point,
    (sdCappedCone, sdPoint): cone_to_point,

    (sdBox, sdSegment): box_to_segment,
    (sdRingSegment, sdSegment): ring_segment_to_segment,
    (sdCappedCylinder, sdSegment): cylinder_to_segment,
    (sdCappedCone, sdSegment): cone_to_segment,
    (sdPoint, sdSegment): point_to_segment,
}