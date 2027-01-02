"""Mesh support for demonstrated object trajectories, evaluated before the IK fit."""

from __future__ import annotations

import numpy as np
import torch

from eden.utils.geom import quat_to_R


def tabletop(poses, meshes):
    basis = quat_to_R(poses[..., 3:])
    bounds = poses.new_tensor(np.stack([mesh.bounds for mesh in meshes]))
    axis = (bounds[:, 1] - bounds[:, 0]).argmin(-1)
    thin = torch.arange(3, device=poses.device) == axis[:, None]
    normal = (basis * thin[:, None, None, :]).sum(-1)
    normal = normal * normal[..., 2:].sign()
    centre = bounds.mean(1)
    half = (bounds[:, 1] - bounds[:, 0]) * 0.5
    top = (half * thin).sum(-1, keepdim=True)
    origin = poses[..., :3] + (centre[:, None, None] @ basis.mT).squeeze(-2) + top[..., None] * normal
    return origin, normal, basis, half.masked_fill(thin, torch.inf)


def above_table(poses, meshes, raw, valid, fps):
    """Detect patches on the top side from the demonstration, before robot IK."""
    origin, normal, basis, half = tabletop(poses, meshes)
    delta = raw.mean(-2) - origin[:, :, None]
    outside = ((delta @ basis).abs() - half[:, None, None]).amax(-1)
    height = (delta * normal[:, :, None]).sum(-1)
    active = (outside < 0.025) & (height > -0.015) & (normal[..., 2:] > 0.9)
    # The robot may approach earlier or open its hand later. Keep the top
    # side through that transition, even on a thin two-sided collision mesh.
    radius = max(1, round(fps * 0.25))
    mask = (active & valid[..., None]).mT.to(raw)
    active = torch.nn.functional.max_pool1d(mask, 2 * radius + 1, 1, radius).mT.bool()
    return origin + 0.004 * normal, normal, active


def reach_scale(mapping, clips):
    """Use the same standing dimensions as the body landmarks. Never enlarge a motion."""
    height = np.asarray([np.ptp(h.rest_vertices[:, 2]) for h in clips], dtype=np.float64)
    if not np.isfinite(height).all() or (height <= 1e-6).any():
        raise ValueError("scale_object_motion needs a positive, finite human rest height in every clip.")
    if not np.isfinite(mapping.standing_height) or mapping.standing_height <= 1e-6:
        raise ValueError("scale_object_motion needs a positive, finite calibrated robot height.")
    return mapping.rig.tensor(np.minimum(mapping.standing_height / height, 1.0))[:, None, None]


def _smooth(x):
    x = x.clamp(0, 1)
    return x.square() * (3 - 2 * x)


def _reach_gain(shoulder, wrist, contact, span, valid, fps):
    """Measure sustained extension, ignoring release, padding and short contact spikes."""
    extension = (wrist - shoulder).norm(dim=-1) / span.clamp_min(1e-6)
    demand = _smooth((extension - 0.94) / 0.34) * contact * valid[..., None]
    width = min(valid.shape[1], max(1, round(0.15 * fps)))
    return torch.nn.functional.avg_pool1d(demand.mT, width, 1).amax((1, 2))[:, None, None]


def adaptive_scale(mapping, clips, obj, root, valid, ratio, meshes, table):
    """Shorten only a sustained grasp that extends past the comfortable wrist radius.

    Preserve the human wrist-to-grip offset. Predict the shoulder from the
    grounded root and scaled torso before arm IK. One scalar per object and
    lane keeps changes in finger confidence out of the prop trajectory.
    """
    joints = ("left_shoulder", "right_shoulder", "left_wrist", "right_wrist")
    ids = [clips[0].joint_index(n) for n in joints]
    hands = [next(i for i, n in enumerate(mapping.link_names) if n.startswith(s)) for s in ("l_", "r_")]
    poses = obj.poses
    xyz = np.empty((*valid.shape, 5, 3), dtype=np.float32 if poses.dtype == torch.float32 else np.float64)
    pelvis = clips[0].joint_index(mapping.preset.human_root)
    for lane, h in enumerate(clips):
        xyz[lane, : h.num_frames] = h.joint_pos[:, [*ids, pelvis]]
        xyz[lane, h.num_frames :] = xyz[lane, h.num_frames - 1]
    points = mapping.rig.tensor(xyz)
    shoulder = root[:, :, None, :3] + ratio[..., None] * (points[:, :, :2] - points[:, :, 4:])
    return _reach_bound(
        shoulder,
        points[:, :, 2:4],
        obj.hand_frame[1][:, :, hands],
        mapping.arm_span,
        valid,
        clips[0].fps,
        ratio,
        poses,
        meshes,
        table,
    )


def _reach_bound(shoulder, wrist, contact, span, valid, fps, ratio, poses, meshes, table):
    """Largest admissible factor for a sustained grasp on a compact object."""
    gain = _reach_gain(shoulder, wrist, contact, span, valid, fps)

    # Large carried props can already span both arms or surround the
    # base. Shrinking the distance to their origin can trap the torso.
    sizes = poses.new_tensor(np.stack([mesh.extents for mesh in meshes])).sort(-1).values
    length = span.mean()
    compact = _smooth((0.65 - sizes[:, 1] / length) / 0.20) * _smooth((1.2 - sizes[:, 2] / length) / 0.3)
    # Reserve height scaling for an actual size mismatch.
    gain = gain * compact[:, None, None] * _smooth((1 - ratio - 0.06) / 0.12)
    if table is not None:
        # A handoff below the table plane can cross its side. Do not
        # pull that part of a demonstration back through the slab.
        origin, normal, _, _ = table
        rise = ((poses[..., :3] - origin) * normal).sum(-1)
        lowest = rise.masked_fill(~valid, torch.inf).amin(1)
        # Thin tools can rest with their origin only a centimetre above
        # the top. Keep full reach authority for these pickups.
        gain = gain * _smooth(lowest / 0.010)[:, None, None]
    return 1 - (1 - ratio) * gain


def _vertices(mesh, poses):
    # Submit host geometry in stream order. Waiting for the GPU between
    # individual meshes serializes every support query in a mixed batch.
    return torch.as_tensor(np.asarray(mesh.vertices), dtype=poses.dtype).to(poses.device, non_blocking=True)


def _support_gap(poses, meshes, table, floor, t):
    """Signed mesh clearance and vertical projection at one frame per clip."""
    row = torch.arange(len(poses), device=poses.device)
    p = poses[row, t]
    rot = quat_to_R(p[:, 3:])
    direction = rot[:, 2]
    height = p[:, 2] - floor if floor is not None else p.new_full((len(p),), torch.inf)
    vertical = torch.ones_like(height)
    on_table = torch.zeros_like(height, dtype=torch.bool)
    if table is not None:
        origin, normal, basis, half = table
        offset = p[:, :3] - origin[row, t]
        up = normal[row, t]
        inside = ((offset[:, None] @ basis[row, t]).squeeze(1).abs() <= half).all(-1)
        above = (offset * up).sum(-1)
        on_table = inside & (above >= 0) & (up[:, 2] > 0.9)
        direction = torch.where(on_table[:, None], (up[:, None] @ rot).squeeze(1), direction)
        height = torch.where(on_table, above, height)
        vertical = torch.where(on_table, up[:, 2], vertical)
    low = torch.stack([(_vertices(m, poses) @ n).amin() for m, n in zip(meshes, direction, strict=True)])
    return height + low, vertical, on_table


def _pickup_height(poses, meshes, table, valid, floor):
    """Keep the lowest resting surface in place without shrinking the mesh."""
    t = poses[..., 2].masked_fill(~valid, torch.inf).argmin(1)
    gap, _, on_table = _support_gap(poses, meshes, table, floor, t)
    resting = gap.abs() <= 0.015
    z = poses[..., 2].gather(1, t[:, None])
    return torch.where(resting[:, None], z, floor)[..., None], resting & on_table


def _table_shift(pos, delta, table, resting, start):
    """Limit the reach change along its ray when a pickup is close to an edge."""
    origin, normal, basis, half = table
    local = ((pos - origin).unsqueeze(-2) @ basis).squeeze(-2)
    outside = (local.abs() - half[:, None]).amax(-1)
    shift = torch.nn.functional.pad(delta[..., :2], (0, 1))
    direction = (shift.unsqueeze(-2) @ basis).squeeze(-2)
    room = (half[:, None] - 0.003 - local * direction.sign()).clamp_min(0)
    limit = torch.where(direction.abs() > 1e-8, room / direction.abs().clamp_min(1e-8), 1.0).amin(-1).clamp_max(1)
    # Return smoothly to full reach scaling as the prop leaves the slab.
    lift = ((pos[..., 2] - start[..., 0]) / 0.12).clamp(0, 1)
    # Do not drop the edge constraint in one frame when the original
    # centre leaves the slab. Fade by the travel of the intended shift.
    width = shift.norm(dim=-1).clamp_min(0.08)
    support = (1 - _smooth(lift)) * resting[:, None] * (1 - _smooth(outside / width))
    shift = shift * (1 - (1 - limit) * support)[..., None]
    slope = (shift * normal).sum(-1) / normal[..., 2].clamp_min(0.9)
    shift[..., 2] = delta[..., 2] - support * slope
    return shift


def motion_pivot(poses, root, floor, valid, meshes, table):
    """Compute the same travel-weighted pivot for selection and the full-rate fit."""
    pos = poses[..., :3]
    xy = root[..., :2]
    step = pos.diff(dim=1).norm(dim=-1).masked_fill(~valid[:, 1:], 0)
    distance = torch.nn.functional.pad(step.cumsum(1), (1, 0))
    # Average root samples within 5 mm of path length. Weight by travel
    # on both sides so the duration of a rest cannot bias the pickup.
    travel = torch.nn.functional.pad(step, (1, 0)) + torch.nn.functional.pad(step, (0, 1))
    separation = (distance[:, :, None] - distance[:, None, :]).abs()
    kernel = (1 - separation / 0.005).clamp_min(0).square() * travel[:, None]
    mass = kernel.sum(-1, keepdim=True)
    center = torch.where(mass > 0, (kernel @ xy) / mass.clamp_min(1e-12), xy[:, :1])
    z = torch.full_like(pos[..., 2:], floor)
    resting = None
    if meshes is not None:
        z, resting = _pickup_height(poses, meshes, table, valid, floor)
    pivot = torch.cat((center, z.expand_as(pos[..., 2:])), dim=-1)
    return pivot, resting


def scale_motion(poses, root, scale, floor, valid, *, meshes=None, table=None, prepared=None):
    """Scale translations about the moving root projected onto the ground.

    Parameterize the horizontal pivot by prop travel. During a pause the
    pivot stays at the same point even if the actor bends or walks away.
    The support check below still uses the full-size, rotated prop.
    """
    pos = poses[..., :3]
    pivot, resting = motion_pivot(poses, root, floor, valid, meshes, table) if prepared is None else prepared
    delta = (pivot - pos) * (1 - scale)
    if table is not None and meshes is not None:
        delta = _table_shift(pos, delta, table, resting, pivot[:, :1, 2:])
    out = poses.clone()
    out[..., :3] = torch.where(valid[..., None], pos + delta, pos)
    return out


def _footprint(pos, rot, meshes, table):
    """Conservatively project rotated local mesh bounds into the finite tabletop."""
    origin, _, basis, half = table
    bounds = pos.new_tensor(np.stack([m.bounds for m in meshes]))
    center = bounds.mean(1)
    extent = 0.5 * (bounds[:, 1] - bounds[:, 0])
    axes = rot.mT @ basis
    local = ((pos - origin).unsqueeze(-2) @ basis).squeeze(-2)
    offset = (center[:, None, None] @ axes).squeeze(-2)
    radius = (extent[:, None, None] @ axes.abs()).squeeze(-2)
    return ((local + offset).abs() - radius - half[:, None]).amax(-1)


def _anticipate(lift, valid, fps):
    """Least envelope above the required lift with bounded first differences."""
    x = lift.masked_fill(~valid, 0)
    t = torch.arange(x.shape[1], device=x.device, dtype=x.dtype) * (0.30 / fps)
    forward = (x + t).cummax(1).values - t
    backward = (x - t).flip(1).cummax(1).values.flip(1) + t
    value = torch.maximum(forward, backward)
    return torch.maximum(x, value).masked_fill(~valid, 0)


def _pickup_path(source, fitted, meshes, floor, table, valid, fps, limited_lift=None):
    """Follow a supported start, then release the anchor once as the source departs."""
    first = torch.zeros(len(source), dtype=torch.long, device=source.device)
    gap, vertical, _ = _support_gap(source, meshes, table, floor, first)
    resting = (gap.abs() <= 0.015) & valid[:, 0]
    # Ignore tracking noise at pickup. Use maximum excursion, not elapsed
    # time or accumulated jitter, so a later return cannot snap back.
    travel = (source[..., :3] - source[:, :1, :3]).norm(dim=-1).masked_fill(~valid, 0).cummax(1).values
    # A cropped lift can begin just above the table, already moving.
    # Require a quiet start before treating it as a pickup.
    quiet = travel[:, : max(2, round(0.10 * fps))].amax(1) <= 0.005
    resting &= quiet
    weight = (1 - _smooth((travel - 0.005) / 0.60)) * (resting[:, None] & valid)
    target = source[..., :3].clone()
    target[..., 2] -= torch.where(resting, gap / vertical, 0)[:, None]
    out = fitted.clone()
    out[..., :3] = torch.lerp(fitted[..., :3], target, weight[..., None])
    if limited_lift is not None:
        # Release the initial support offset, not the full human rise.
        # Blending that larger rise back in can reverse the guided lift.
        start_offset = out[:, :1, 2] - fitted[:, :1, 2]
        vertical = fitted[..., 2] + weight * start_offset
        out[..., 2] = torch.where(limited_lift, vertical, out[..., 2])
    return out, weight


def supported_poses(
    name,
    objects,
    meshes,
    floor,
    valid,
    fps,
    poses=None,
    *,
    scale=None,
    adaptive=False,
    preserve_pickup=False,
    limited_lift=None,
):
    """Optionally anchor the pickup, then lift the rotated mesh to clear its support.

    GRAB's fixed table is a finite, possibly tilted rectangular slab. Its thin
    local axis need not be z. Work in its coordinates to find the top plane.
    """
    if poses is None:
        poses = objects[name][0]
    table = objects.get("table")
    on_table = table is not None and table[2]
    if floor is None and not on_table:
        return poses, torch.full_like(poses[..., 0], torch.inf)
    slab = tabletop(table[0], meshes["table"]) if on_table else None
    if preserve_pickup:
        poses, anchor = _pickup_path(objects[name][0], poses, meshes[name], floor, slab, valid, fps, limited_lift)
    pos, rot = poses[..., :3], quat_to_R(poses[..., 3:])
    if on_table:
        origin, normal, basis, half = slab
        offset = pos - origin
        local = (offset.unsqueeze(-2) @ basis).squeeze(-2)
        inside = (local.abs() <= half[:, None]).all(-1)
        height = (normal * offset).sum(-1)
        direction = (normal.unsqueeze(-2) @ rot).squeeze(-2)
        if scale is not None:
            # A scaled centre can already lie below the slab. Preserve
            # which side of the table the original demonstration occupied.
            src_height = ((objects[name][0][..., :3] - origin) * normal).sum(-1)
            outside = _footprint(pos, rot, meshes[name], (origin, normal, basis, half))
            # Even a reachable demonstration can graze the slab. Keep the
            # same support rule as the gain approaches zero in reach mode.
            protect = torch.ones_like(valid[:, 0]) if adaptive else scale[:, 0, 0] < 1
            from_top = ((src_height >= 0) & inside & valid).any(1)
    corrections = []
    gaps = []
    for i, mesh in enumerate(meshes[name]):
        vertices = _vertices(mesh, poses)
        lift = pos.new_zeros(poses.shape[1])
        margin = torch.full_like(lift, torch.inf)
        if floor is not None:
            low = (rot[i, :, 2] @ vertices.T).amin(-1) + pos[i, :, 2]
            margin = low - floor
            lift = (-margin).clamp_min(0)
        if on_table:
            gap = height[i] + (direction[i] @ vertices.T).amin(-1)
            needed = -gap / normal[i, :, 2].clamp_min(0.9)
            over = height[i] >= 0
            above = inside[i] & over
            if scale is not None:
                # Support the complete projected footprint, including
                # off-centre meshes. Taper only outside the slab.
                # A prop descending past an edge may drop below the top
                # before its rear clears. Continue support until it has
                # cleared the slab, including on the way back up.
                above = torch.where(protect[i], over | (src_height[i] >= 0) | from_top[i], above)
                fade = 1 - _smooth((outside[i] - 0.004) / 0.12)
                needed = torch.where(protect[i], needed * fade, needed)
            lift = torch.where(above & (normal[i, :, 2] > 0.9), torch.maximum(lift, needed), lift)
            # Conservative even over an edge. A translation smaller than
            # this plane distance cannot carry any vertex through the top.
            margin = torch.minimum(margin, gap)
        gaps.append(margin)
        corrections.append(lift)
    lift = torch.stack(corrections).masked_fill(~valid, 0)
    # Ease in and out of support without smoothing the source trajectory
    # or lowering any frame below its feasible height.
    radius = min(max(1, round(0.1 * fps)), poses.shape[1])

    def average(x):
        return torch.nn.functional.avg_pool1d(x[:, None], 2 * radius + 1, 1, radius)[:, 0]

    required = lift
    if scale is not None and on_table:
        lift = torch.where(protect[:, None], _anticipate(lift, valid, fps), lift)
    mean = average(lift) / average(valid.to(lift)).clamp_min(1e-6)
    result = poses.clone()
    lift = torch.maximum(lift, mean)
    if preserve_pickup:
        # Keep clearance mandatory, but do not pre-lift a resting object.
        lift = torch.lerp(lift, required, anchor)
    result[..., 2] += lift.masked_fill(~valid, 0)
    return result, torch.stack(gaps)


def guide(source, delta, strength, valid, fps, *, return_limited=False):
    """Transfer a single head offset to the lift, optionally returning its reach-limited frames."""
    z = source[..., 2]
    lift = z - z.masked_fill(~valid, torch.inf).amin(1, keepdim=True)
    weight = strength.square().masked_fill(~valid, 0)
    # A 150-float row starts on alternating CUDA vector boundaries. Give
    # every lane the same reduction alignment, including the final partial
    # tile. One ulp in a face offset can change a later collision branch.
    pad = (-weight.shape[1]) % 4
    if pad:
        weight = torch.nn.functional.pad(weight, (0, pad))
        delta = torch.nn.functional.pad(delta, (0, 0, 0, pad))
        lift = torch.nn.functional.pad(lift, (0, pad))
    weight = weight / weight.sum(1, keepdim=True).clamp_min(1.0)
    delta = (delta * weight[..., None]).sum(1, keepdim=True)
    high = (lift * weight).sum(1, keepdim=True)
    if pad:
        weight = weight[:, :-pad]
        lift = lift[:, :-pad]
    height = high.clamp_min(0.20)
    fraction = (lift / height).clamp(0, 1)
    amount = fraction.square() * (3 - 2 * fraction)
    # An unrelated lift in the same recording must not inherit this offset.
    radius = max(1, round(fps))
    near = torch.nn.functional.max_pool1d((weight > 0).to(source)[:, None], 2 * radius + 1, 1, radius)
    span = max(1, round(0.25 * fps))
    fade = torch.nn.functional.avg_pool1d(near, 2 * span + 1, 1, span, count_include_pad=False)
    amount = amount * fade[:, 0] * valid
    out = source.clone()
    out[..., :3] += amount[..., None] * delta

    # A short rig can put the face target at or below the starting
    # height. Limit only these collapsed lifts. Smaller corrections keep
    # the original timing and contact fit.
    collapsed = -delta[..., 2] >= height
    travel = (lift - 0.004).clamp_min(0)
    airborne = valid & (travel > 0)
    segment = (~airborne).long().cumsum(1).clamp_max(z.shape[1] - 1)
    contact = torch.zeros_like(weight).scatter_reduce_(1, segment, weight * airborne, "amax")
    limited = collapsed & airborne & (contact.gather(1, segment) > 0)
    # Leave 30 mm of rise per reference lift, easing in over the first
    # centimetre. Keep the same positive slope above the contact height
    # so the final tilt does not force the robot up off its feet.
    ramp = 0.010
    shift = (1 - 0.030 / height) * (travel - 0.5 * ramp + (ramp - travel).relu().square() / (2 * ramp))
    out[..., 2] = torch.where(collapsed, z - shift * limited, out[..., 2])
    return (out, limited) if return_limited else out
