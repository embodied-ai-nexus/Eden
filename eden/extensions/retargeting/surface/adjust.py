"""Contact-driven translations around a supported source trajectory."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from eden.extensions.retargeting.surface.constraints import deepest, link_confidence
from eden.extensions.retargeting.surface.rig import mv
from eden.extensions.retargeting.surface.temporal import TemporalFilter
from eden.utils.geom import quat_to_R


def shift_limit(gap, weight, valid, fps, maximum):
    """A ball inside the support half-spaces, tapered around each grasp."""
    active = (weight > 0).any(-1) & valid
    radius = max(1, round(fps * 0.12))
    window = F.avg_pool1d(active[:, None].to(weight), 2 * radius + 1, 1, radius)[:, 0]
    # Make every unattended frame and every support contact immovable.
    reach = ((gap - 0.004) / (2 * maximum)).clamp(0, 1)
    return maximum * (reach.square() * (3 - 2 * reach)) * (2 * window - 1).clamp_min(0).square() * active


def project(x, limit):
    return x * (limit / x.norm(dim=-1).clamp_min(1e-9)).clamp_max(1)[..., None]


def follow(local, confidence, valid, fps, *, prior=0.01, smoothing=0.65):
    """Find the least-sliding translation in the object frame over the whole clip."""
    weight = torch.minimum(confidence[:, :-1], confidence[:, 1:])
    total = weight.sum(-1)
    velocity = (local.diff(dim=1) * weight[..., None]).sum(-2) / total.clamp_min(1e-6)[..., None]
    strength = (total * 0.5).clamp_max(1) * valid[:, 1:]
    eye = torch.eye(valid.shape[1], device=local.device, dtype=local.dtype)
    D = eye.diff(dim=0)
    A = (D.T * strength[:, None]) @ D + (prior * (30.0 / fps) ** 2) * eye
    if valid.shape[1] > 2:
        D2 = D.diff(dim=0)
        A = A + (smoothing * (fps / 30.0) ** 2) * ((D2.T * valid[:, None, 2:]) @ D2)
    result, info = torch.linalg.solve_ex(A, D.T @ (strength[..., None] * velocity))
    return torch.where((info == 0)[:, None, None], result, 0)


def _limit_motion(path, delta, valid, fps):
    """Cap correction speed and bound the resulting trajectory's RMS jerk."""
    step = delta.diff(dim=1).norm(dim=-1).masked_fill(~valid[:, 1:], 0).amax(-1)
    scale = (0.24 / fps / step.clamp_min(1e-8)).clamp_max(1)
    if valid.shape[1] > 3:
        # Solve ||j + s*d||^2 <= ||j||^2 + budget for a single scale s.
        # Permit 1 m/s³ RMS on a static input, and up to 1% on a fast tool.
        j = path.diff(n=3, dim=1).masked_fill(~valid[:, 3:, None], 0)
        d = delta.diff(n=3, dim=1).masked_fill(~valid[:, 3:, None], 0)
        # The third difference removes three frames. Restore vector
        # alignment before each row reduction so the jerk budget is
        # independent of the clip's position in a CUDA batch.
        pad = (-d.shape[1]) % 4
        if pad:
            d = F.pad(d, (0, 0, 0, pad))
            j = F.pad(j, (0, 0, 0, pad))
        a = d.square().sum((1, 2))
        b = (j * d).sum((1, 2))
        budget = 3 * valid[:, 3:].sum(1).to(path) / fps**6 + 0.0201 * j.square().sum((1, 2))
        root = (b.square() + a * budget).sqrt()
        bound = torch.where(a > 0, (root - b) / a.clamp_min(1.0e-24), 1)
        scale = torch.minimum(scale, bound)
    return delta * scale[:, None, None]


def _safe(before, after):
    """Choose one trajectory per clip. Never splice branches frame by frame."""
    keep = after.amax(1) <= before.amax(1) + 1e-6
    pad = (-after.shape[1]) % 4
    if pad:
        before = F.pad(before, (0, pad))
        after = F.pad(after, (0, pad))
    keep &= after.square().sum(1) <= before.square().sum(1) + 1e-12
    for threshold in (0.005, 0.010):
        keep &= (after > threshold).sum(1) <= (before > threshold).sum(1)
    return keep


def adjust(mapping, result, tracks, graphs, limits, fps):
    """Translate held props after the full-rate robot fit, without changing joints."""
    solver = mapping.solver
    rig = mapping.rig
    valid = result.valid
    B, T = valid.shape
    if T < 2:
        return
    guards = torch.cat((solver.collision_offsets, mapping.check_offsets), 1)
    p, R = rig.fk(result.qpos.flatten(0, 1), fused=True)
    rot = R.index_select(1, solver.links)
    centers = p.index_select(1, solver.links) + mv(rot, solver.center)
    fused = centers.is_cuda and centers.dtype == torch.float32
    if fused:
        from eden.extensions.retargeting.surface._cuda import deepest as reduce_guards
    else:
        points = centers[:, :, None] + guards @ rot.mT
    temporal = TemporalFilter(valid, centers.dtype, fps, 0.65, velocity=0)
    peak = torch.zeros_like(result.checked_depth_m)
    for name, limit in limits.items():
        obj = tracks[name]
        # Leave less room to drift at a demonstrated lower-face interaction.
        if name in graphs:
            limit = limit * (1 - 0.7 * graphs[name].strength[..., 0])
        pose = result.object_poses[name]
        Q = quat_to_R(pose[..., 3:]).flatten(0, 1)
        path = pose[..., :3]

        def measure(x, last=False, field=obj.field, Q=Q):
            origin = x.reshape(-1, 1, 3)
            if fused:
                depth, _, normals = reduce_guards(guards, field, (centers, rot, origin, Q), depth_only=last)
            else:
                depth, _, normals = deepest((points - origin[:, :, None]) @ Q[:, None], field)
            return depth, normals

        def worst(depth):
            return depth.amax(-1).clamp_min(0).reshape(B, T).masked_fill(~valid, 0)

        def smooth(x, Q=Q, path=path, limit=limit):
            # Penalize acceleration of the resulting world trajectory. Filtering
            # just the offset penalizes compensation for source acceleration.
            delta = mv(Q, x.reshape(-1, 3)).reshape(B, T, 3)
            change = temporal.apply(delta + path) - path
            return project(mv(Q.mT, change.flatten(0, 1)).reshape(B, T, 3), limit)

        depth, normal = measure(path)
        before = worst(depth)
        confidence = link_confidence(obj.anchors, solver.k, len(solver.links))
        close = ((depth + 0.016) / 0.012).clamp(0, 1)
        w = (confidence / 5).clamp_max(1) * close
        local = (centers - path.reshape(-1, 1, 3)) @ Q
        displacement = follow(local.reshape(B, T, -1, 3), w.reshape(B, T, -1), valid, fps)
        goal = project(displacement, limit)
        shift = torch.zeros_like(goal)
        # Re-linearize the deepest witness per link. With the robot fixed,
        # the gradient of penetration w.r.t. prop translation is the outward
        # normal. A small attraction at active contacts discourages separation.
        for i in range(4):
            if i:
                depth, normal = measure(path + mv(Q, shift.flatten(0, 1)).reshape(B, T, 3))
            penetration = depth + 0.001
            weight = (penetration * 800 + 1).clamp(0, 8) + 0.12 * w
            mat = normal.mT * (weight * 1.25)[:, None]
            rhs = (goal - shift).reshape(-1, 3) - mv(mat, penetration.clamp(-0.005, 0.020))
            step, info = torch.linalg.solve_ex(rig.eye + mat @ normal, rhs[..., None])
            step = torch.where((info == 0)[:, None, None], step, 0).reshape(B, T, 3)
            shift = smooth(shift + step * (0.65 if i else 1.0))
        shift = smooth(shift)
        delta = mv(Q, shift.flatten(0, 1)).reshape(B, T, 3)

        # Fade out on both sides of a new peak or a deep collision. Limit
        # the correction's speed independently of the prop's own velocity.
        trial = worst(measure(path + delta, True)[0])
        bad = trial > before.amax(1, keepdim=True)
        bad |= (trial > 0.005) & (trial > before + 0.0002)
        bad |= trial > before.clamp_min(0.001) + 0.002
        radius = max(1, round(fps / 10))
        size = 2 * radius + 1
        near = F.max_pool1d(bad.to(path)[:, None], size, 1, radius)
        taper = F.avg_pool1d(near, size, 1, radius, count_include_pad=False)[:, 0]
        taper = taper.square() * (3 - 2 * taper)
        delta = _limit_motion(path, delta * (1 - taper[..., None]), valid, fps)
        candidate = path + delta
        after = worst(measure(candidate, True)[0])
        keep = _safe(before, after)
        xyz = torch.where(keep[:, None, None], candidate, path)
        result.object_poses[name] = torch.cat((xyz, pose[..., 3:]), -1)
        peak = torch.maximum(peak, torch.where(keep[:, None], after, before))
    result.checked_depth_m = peak
