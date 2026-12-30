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


def supported_poses(name, objects, meshes, floor, valid, fps, poses=None):
    """Only change height, by the clearance needed under the rotated mesh.

    GRAB's fixed table is a finite, possibly tilted rectangular slab. Its thin
    local axis need not be z. Work in its coordinates to find the top plane.
    """
    if poses is None:
        poses = objects[name][0]
    table = objects.get("table")
    on_table = table is not None and table[2]
    if floor is None and not on_table:
        return poses, torch.full_like(poses[..., 0], torch.inf)
    pos, rot = poses[..., :3], quat_to_R(poses[..., 3:])
    if on_table:
        origin, normal, basis, half = tabletop(table[0], meshes["table"])
        offset = pos - origin
        local = (offset.unsqueeze(-2) @ basis).squeeze(-2)
        inside = (local.abs() <= half[:, None]).all(-1)
        height = (normal * offset).sum(-1)
        direction = (normal.unsqueeze(-2) @ rot).squeeze(-2)
    corrections = []
    gaps = []
    for i, mesh in enumerate(meshes[name]):
        vertices = torch.as_tensor(np.asarray(mesh.vertices), device=poses.device, dtype=poses.dtype)
        lift = pos.new_zeros(poses.shape[1])
        margin = torch.full_like(lift, torch.inf)
        if floor is not None:
            low = (rot[i, :, 2] @ vertices.T).amin(-1) + pos[i, :, 2]
            margin = low - floor
            lift = (-margin).clamp_min(0)
        if on_table:
            gap = height[i] + (direction[i] @ vertices.T).amin(-1)
            needed = -gap / normal[i, :, 2].clamp_min(0.9)
            above = inside[i] & (height[i] >= 0) & (normal[i, :, 2] > 0.9)
            lift = torch.where(above, torch.maximum(lift, needed), lift)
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

    mean = average(lift) / average(valid.to(lift)).clamp_min(1e-6)
    result = poses.clone()
    result[..., 2] += torch.maximum(lift, mean).masked_fill(~valid, 0)
    return result, torch.stack(gaps)


def guide(source, delta, strength, valid, fps):
    # Transfer a single head offset to the lift, anchoring the endpoints.
    z = source[..., 2]
    lift = z - z.masked_fill(~valid, torch.inf).amin(1, keepdim=True)
    weight = strength.square().masked_fill(~valid, 0)
    weight = weight / weight.sum(1, keepdim=True).clamp_min(1.0)
    delta = (delta * weight[..., None]).sum(1, keepdim=True)
    high = (lift * weight).sum(1, keepdim=True)
    fraction = (lift / high.clamp_min(0.20)).clamp(0, 1)
    amount = fraction.square() * (3 - 2 * fraction)
    # An unrelated lift in the same recording must not inherit this offset.
    radius = max(1, round(fps))
    near = torch.nn.functional.max_pool1d((weight > 0).to(source)[:, None], 2 * radius + 1, 1, radius)
    span = max(1, round(0.25 * fps))
    fade = torch.nn.functional.avg_pool1d(near, 2 * span + 1, 1, span, count_include_pad=False)
    amount = amount * fade[:, 0] * valid
    out = source.clone()
    out[..., :3] += amount[..., None] * delta
    return out
