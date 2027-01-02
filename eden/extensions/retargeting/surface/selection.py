"""Clip-wise object translation search before the full whole-body solve."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch.nn import functional as F

from eden.extensions.retargeting.surface.support import _reach_bound, _smooth, _table_shift
from eden.utils.geom import quat_to_R


def calibrate(rig, p, q, shoulders, elbows, wrists, joints, names):
    """Two-link dimensions and feasible bend interval for each arm in the calibrated T-pose."""
    arms = []
    ids = []
    for s, e, w, j in zip(shoulders, elbows, wrists, joints, strict=True):
        i = rig.joints.index(j)
        a, b, c = (p[rig.names.index(n)] for n in (s, e, w))
        arms.append([np.linalg.norm(b - a), np.linalg.norm(c - b), q[rig.offset + i]])
        ids.append(i)
    length = rig.tensor(arms)
    ix = rig.index(ids)
    # Both rigs seed their elbows at the rest angle minus flexion.
    minimum = (length[:, 2] - rig.upper[ix]).clamp(0, math.pi)
    maximum = (length[:, 2] - rig.lower[ix]).clamp(0, math.pi)
    tips = [
        [i for i, n in enumerate(names) if n.startswith(side) and n.endswith(("_distal", "_tip"))]
        for side in ("l_", "r_")
    ]
    if not tips[0] or len(tips[0]) != len(tips[1]):
        return None
    return length[:, 0], length[:, 1], minimum, maximum, rig.index(tips)


def _arms(vector, hint, lengths):
    """Solve a two-link chain in the demonstrated swivel plane for every candidate."""
    upper, lower, lo, hi = lengths
    radius = vector.norm(dim=-1)
    cosine = ((radius.square() - upper.square() - lower.square()) / (2 * upper * lower).clamp_min(1e-8)).clamp(-1, 1)
    bend = cosine.acos().clamp(lo, hi)
    reach = (upper.square() + lower.square() + 2 * upper * lower * bend.cos()).clamp_min(1e-10).sqrt()
    axis = F.normalize(vector, dim=-1)
    axis = torch.where(radius[..., None] > 1e-8, axis, (torch.arange(3, device=vector.device) == 0).to(axis))
    plane = hint - (hint * axis).sum(-1, keepdim=True) * axis
    # Preserve a finite elbow when the observed arm is exactly straight.
    fallback = F.one_hot(axis.abs().argmin(-1), 3).to(axis)
    fallback = fallback - (fallback * axis).sum(-1, keepdim=True) * axis
    transverse = F.normalize(torch.where(plane.norm(dim=-1, keepdim=True) > 1e-5, plane, fallback), dim=-1)
    along = (upper.square() - lower.square() + reach.square()) / (2 * reach)
    across = (upper.square() - along.square()).clamp_min(0).sqrt()
    elbow = along[..., None] * axis + across[..., None] * transverse
    return elbow, bend, reach - radius


def _paths(pos, pivot, ratio, table, resting, bounds, rotation, floor):
    """Use the full-rate pickup pivot and the same edge taper for all five paths."""
    batch = len(pos)
    steps = torch.arange(5, device=pos.device, dtype=pos.dtype)[None] * 0.25
    scales = 1 - (1 - ratio.reshape(batch, 1)) * steps
    delta = (pivot - pos)[:, None] * (1 - scales)[:, :, None, None]
    # The rotated box is a conservative proxy. Exact support is computed
    # once for the selected path by supported_poses using all mesh vertices.
    centre = bounds.mean(1)[:, None]
    extent = (bounds[:, 1] - bounds[:, 0])[:, None] * 0.5
    low = (centre * rotation[:, :, 2]).sum(-1) - (extent * rotation[:, :, 2].abs()).sum(-1)
    floor_gap = pos[..., 2] + low - floor
    floor_cost = (-floor_gap[:, None] - delta[..., 2]).relu()
    if table is None:
        return scales, delta, floor_cost
    origin, normal, basis, half = table

    def tile(x):
        return x[:, None].expand(-1, 5, *x.shape[1:]).flatten(0, 1)

    delta = _table_shift(
        tile(pos), delta.flatten(0, 1), tuple(tile(x) for x in table), tile(resting), tile(pivot[:, :1, 2:])
    ).view_as(delta)
    axes = rotation.mT @ basis
    center = (centre[:, :, None] @ axes).squeeze(-2)
    radius = (extent[:, :, None] @ axes.abs()).squeeze(-2)
    rel = (pos - origin)[:, None] + delta
    projected = (rel.unsqueeze(-2) @ basis[:, None]).squeeze(-2) + center[:, None]
    outside = (projected.abs() - radius[:, None] - half[:, None, None]).amax(-1)
    local = (normal.unsqueeze(-2) @ rotation).squeeze(-2)
    bottom = (centre * local - extent * local.abs()).sum(-1)
    gap = (rel * normal[:, None]).sum(-1) + bottom[:, None]
    lift = (-gap).relu() * (1 - _smooth((outside - 0.004) / 0.12))
    return scales, delta, torch.maximum(floor_cost, lift)


def _choose(scales, score, active, *, bound=None):
    """Prefer the original trajectory on ties and on clips without a demonstrated grasp."""
    best = score.argmin(1, keepdim=True)
    factor = scales.gather(1, best)[..., None]
    if bound is not None:
        factor = torch.minimum(factor, bound)
    return torch.where(active[:, None, None], factor, torch.ones_like(factor))


def select_scale(
    mapping, clips, obj, root, valid, ratio, meshes, table, prepared, raw, goal, floor, *, fit_tool_height=False
):
    """Minimize a per-clip cost over five factors, from original to height-matched.

    The candidate and hand axes are independent of the batch. Work at
    roughly 10 Hz, preserving raw mesh offsets and the original time base.
    The accepted ratio is constant, even through releases and hand changes.
    """
    lengths = mapping.scale_arms[:4]
    tips = mapping.scale_arms[4]
    stride = max(1, round(clips[0].fps / 10))
    sl = slice(None, None, stride)
    mask = valid[:, sl]
    batch, frames = mask.shape
    poses = obj.poses[:, sl]
    rot = quat_to_R(poses[..., 3:])
    pos = poses[..., :3]
    pivot, resting = prepared
    bounds = mapping.rig.tensor(np.stack([m.bounds for m in meshes]))
    slab = None if table is None else (*[x[:, sl] for x in table[:3]], table[3])
    scales, delta, repair = _paths(pos, pivot[:, sl], ratio, slab, resting, bounds, rot, floor)

    # Contact evidence and finger correspondences are always from the
    # unmodified demonstration. A rigid translation carries every digit.
    strength = obj.hand_frame[1].index_select(2, tips[:, 0])
    contact = strength[:, sl] * mask[..., None]
    idx = tips.flatten()
    source = raw[:, sl].index_select(2, idx).mean(-2)
    desired = goal[:, sl].index_select(2, idx).mean(-2)
    grip = (desired - source).view(batch, frames, 2, -1, 3).mean(-2)
    names = [s + "_" + part for part in ("shoulder", "elbow", "wrist") for s in ("left", "right")]
    ids = [clips[0].joint_index(n) for n in (*names, mapping.preset.human_root)]
    joints = np.empty((*valid.shape, 7, 3), dtype=clips[0].joint_pos.dtype)
    for i, h in enumerate(clips):
        pts = h.joint_pos[:, ids]
        joints[i, : len(pts)] = pts
        joints[i, len(pts) :] = pts[-1]
    xyz = mapping.rig.tensor(joints)
    # The coarse objective penalizes average error. A brief but sustained
    # extension near release can still control the feasibility of a handoff.
    # Project the winning factor onto the full-rate reach interval.
    shoulder = root[:, :, None, :3] + ratio[..., None] * (xyz[:, :, :2] - xyz[:, :, 6:])
    bound = _reach_bound(
        shoulder,
        xyz[:, :, 4:6],
        strength,
        mapping.arm_span,
        valid,
        clips[0].fps,
        ratio,
        obj.poses,
        meshes,
        table,
    )
    base = root[:, sl, :3]
    shoulder, xyz = shoulder[:, sl], xyz[:, sl]
    hint = ratio[..., None] * (xyz[:, :, 2:4] - xyz[:, :, :2])
    vector = (xyz[:, :, 4:6] - shoulder)[:, None] + delta[:, :, :, None]
    elbow, bend, error = _arms(vector, hint[:, None], lengths)
    # Penalize out-of-reach targets, straight-arm singularities, changes
    # in elbow pose, and deviation from corresponding robot fingertip patches.
    near_limit = (0.30 - (bend - lengths[2])).relu()
    grip_error = (delta[:, :, :, None] - grip[:, None]).square().sum(-1)
    posture = (elbow - hint[:, None]).square().sum(-1)
    arm = 8 * error.square() + 0.035 * near_limit.square() + 0.32 * posture + grip_error

    # Probe the torso and elbows against the actual prop SDF. New intrusions
    # cost more than existing ones, including on an unattended part of a path.
    chest = shoulder.mean(2)
    spine = torch.stack((base, (base + chest) * 0.5, chest), 2)
    points = torch.cat((spine[:, None].expand(-1, 5, -1, -1, -1), elbow + shoulder[:, None]), 3)
    local = (points - (pos[:, None] + delta)[:, :, :, None]) @ rot[:, None]
    dist = obj.field.query(local)[0]
    intrusion = torch.maximum((0.10 - dist[..., :3]).relu().amax(-1), (0.045 - dist[..., 3:]).relu().amax(-1))
    added = (intrusion - intrusion[:, :1]).relu()
    extra_lift = (repair - repair[:, :1]).relu()
    risk = 12 * added.square() + 6 * extra_lift.square()
    peak = (risk * mask[:, None]).amax(-1)

    # Keep the same preferred scale through pickup, transport and release.
    # Penalize excess elbow acceleration and rapid change in correction.
    if frames >= 3:
        a = bend.diff(n=2, dim=2).abs()
        smooth = (a - a[:, :1]).relu().square() * contact[:, None, 1:-1] * (mask[:, None, 2:, None])
        change = (delta.diff(n=2, dim=2).square().sum(-1) * mask[:, None, 2:]).sum(-1)
        temporal = (0.012 * smooth.sum((2, 3)) + change) * (clips[0].fps / (10 * stride)) ** 4
    else:
        temporal = 0.0
    # If the robot is nearly human-sized, require stronger evidence before
    # moving the prop away from the demonstrated position.
    deviation = delta.square().sum(-1)
    prior = 0.09 + 1.6 * _smooth((ratio - 0.82) / 0.10)
    weight = contact[:, None]
    mass = contact.sum((1, 2))[:, None]
    costs = arm + (deviation * prior)[..., None]
    score = ((costs * weight).sum((2, 3)) + temporal) / mass.clamp_min(1) + peak
    active = mass[:, 0] > 0.5
    if fit_tool_height:
        from eden.extensions.retargeting.surface.swing import fit_height

        # If the dedicated stroke fit already restores reach, avoid
        # shortening the same stroke twice and attenuating its swing.
        fitted = fit_height(mapping.solver, obj, valid, clips[0].fps, floor, mapping.tool_reach, selecting_scale=True)
        active = active & ~((fitted[..., 2] != obj.poses[..., 2]) & valid).any(1)
    return _choose(scales, score, active, bound=bound)
