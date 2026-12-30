"""Hierarchical grasp refinement for prescribed whole-body motion."""

from __future__ import annotations

import torch

from eden.extensions.retargeting.surface.adjust import _safe
from eden.extensions.retargeting.surface.constraints import deepest
from eden.extensions.retargeting.surface.rig import mv
from eden.extensions.retargeting.surface.swing import _fit_wrist
from eden.extensions.retargeting.surface.temporal import TemporalFilter
from eden.utils.geom import quat_to_R


def _interval(held, valid, miss, fps):
    """Recover around a loss of grasp, with no interpolation across releases."""
    T = valid.shape[1]
    t = torch.arange(T, device=valid.device, dtype=miss.dtype)[None]
    peak = miss.masked_fill(~held, 0).argmax(1, keepdim=True)
    segment = (~held).long().cumsum(1)
    same = held & (segment == segment.gather(1, peak))
    bad = same & (miss > 0.030)
    # A missing observation at a clip boundary is not a release. Taper
    # inside real contact transitions, including in padded batches.
    first = t.masked_fill(~bad, T).amin(1, keepdim=True)
    last = t.masked_fill(~bad, -1).amax(1, keepdim=True)
    margin = max(1, round(fps * 0.13))
    fade = max(2, round(fps * 0.45))
    x = 1 - (torch.maximum(first - t, t - last) - margin) / fade
    enter = t.masked_fill(~same, T).amin(1, keepdim=True)
    leave = t.masked_fill(~same, -1).amax(1, keepdim=True)
    x = torch.where(enter > 0, torch.minimum(x, (t - enter) / fade), x)
    x = torch.where(leave + 1 < valid.sum(1, keepdim=True), torch.minimum(x, (leave - t) / fade), x)
    x = x.clamp(0, 1) * same * (bad.sum(1, keepdim=True) >= max(2, round(fps * 0.10)))
    return same, x.square() * (3 - 2 * x)


def _surface(centers, rot, guards, pose, field):
    Q = quat_to_R(pose[:, 3:])
    origin = pose[:, None, :3]
    if centers.is_cuda and centers.dtype == torch.float32:
        from eden.extensions.retargeting.surface._cuda import deepest as reduce_guards

        depth, _, normal = reduce_guards(guards, field, (centers, rot, origin, Q))
    else:
        points = centers[:, :, None] + guards @ rot.mT
        depth, _, normal = deepest((points - origin[:, :, None]) @ Q[:, None], field)
    return depth, normal


def _clearance(solver, centers, rot, guards, tracks, poses, floor, self_collision):
    """Check static obstacles, support planes and enabled self collisions."""
    gaps = []
    if floor is not None:
        gaps.append(centers[..., 2] + _support(guards, rot[..., 2, :]) - floor)
    for name, obj in tracks.items():
        if not obj.fixed:
            continue
        gaps.append(-_surface(centers, rot, guards, poses[name], obj.field)[0])
        if obj.tabletop is not None:
            origin, up, active = (v.flatten(0, 1) for v in obj.tabletop)
            axis = up[:, None].expand_as(centers)
            gap = ((centers - origin[:, None]) * axis).sum(-1) + _support(guards, mv(rot.mT, axis))
            gaps.append((gap + 0.004).masked_fill(~active, torch.inf))
    if self_collision and len(solver.self_collision.pairs):
        gaps.append(solver.self_collision.distances(centers, rot, solver.center)[2])
    return torch.cat(gaps, 1) if gaps else centers.new_empty((len(centers), 0))


def _support(guards, direction):
    if direction.is_cuda and direction.dtype == torch.float32:
        from eden.extensions.retargeting.surface._cuda import support as plane_support

        return plane_support(guards, direction)[0]
    return (guards @ direction.unsqueeze(-1)).squeeze(-1).amin(-1)


def _support_offset(centers, rot, pose, key, guards, hand, tracks, floor, T):
    """Limit approach from above by the underside of the carried grasp."""
    Q = quat_to_R(pose[:, 3:])
    ref = (torch.arange(len(key), device=pose.device) * T + key).repeat_interleave(T)
    delta = Q @ Q[ref].mT
    c = (centers[ref] - pose[ref, None, :3]) @ delta.mT + pose[:, None, :3]
    rotation = delta[:, None] @ rot[ref]
    offset = torch.zeros_like(pose[:, :3])

    def lift(gap, up):
        low = gap.masked_fill(~hand, torch.inf).amin(1)
        return (0.003 - low).relu()[:, None] * up

    if floor is not None:
        z = c[..., 2] + _support(guards, rotation[..., 2, :]) - floor
        offset[:, 2] = (0.003 - z.masked_fill(~hand, torch.inf).amin(1)).relu()
    for obj in tracks.values():
        if obj.tabletop is None:
            continue
        origin, up, active = (v.flatten(0, 1) for v in obj.tabletop)
        direction = mv(rotation.mT, up[:, None].expand_as(c))
        gap = ((c + offset[:, None] - origin[:, None]) * up[:, None]).sum(-1) + _support(guards, direction) + 0.004
        offset += lift(gap.masked_fill(~active, torch.inf), up)
    return offset


def _seat(solver, q, pose, obj, guards, weights, side, blend, valid, fps):
    """Re-seat the fingers after blending by translating the wrist, never the prop."""
    rig = solver.rig
    wrist = rig.index([rig.names.index(n) for n in ("l_wrist", "r_wrist")])
    free = rig.moves[wrist].sum(0) == 1
    smoothing = TemporalFilter(valid, q.dtype, fps, 0.4, velocity=0, jerk=0.2)
    Q = quat_to_R(pose[:, 3:])
    for _ in range(3):
        p, R = rig.fk(q, fused=True)
        rot = R.index_select(1, solver.links)
        centers = p.index_select(1, solver.links) + mv(rot, solver.center)
        d, n = _surface(centers, rot, guards, pose, obj.field)
        depth = d + 0.0005
        strength = (weights > 0) * ((800 * depth + 1).clamp(0, 8) + 0.1 * (d > -0.005).to(d))
        mat = n.mT * strength[:, None]
        rhs = mv(mat, depth.clamp(-0.005, 0.015))
        delta, info = torch.linalg.solve_ex(0.25 * rig.eye + mat @ n, rhs[..., None])
        target = Q @ torch.where((info == 0)[:, None, None], delta, 0)
        point = weights @ centers
        jv, _ = rig.jacobian(q, p, R, wrist[side : side + 1], point[:, None])
        J = jv[:, 0, :, 6:] * free
        sol, info = torch.linalg.solve_ex(J @ J.mT + 0.004 * rig.eye, target)
        step = torch.where((info == 0)[:, None], mv(J.mT, sol.squeeze(-1)), 0)
        delta = smoothing.apply(step) * ((5 * blend).clamp_max(1))[..., None]
        q[:, 7:] = (q[:, 7:] + delta.flatten(0, 1).clamp(-0.04, 0.04)).clamp(rig.lower, rig.upper)
    return q


def _grip(depth, normal, thumb, fingers):
    """Distance of opposing surfaces, penalizing both gaps and penetration."""

    def witness(mask):
        amount, index = depth.masked_fill(~mask, -torch.inf).max(-1)
        axis = normal.gather(-2, index[..., None, None].expand(*index.shape, 1, 3)).squeeze(-2)
        return amount, axis

    a, u = witness(thumb)
    b, v = witness(fingers)
    # Opposed normals distinguish a pinch from touching the same face twice.
    cosine = (u * v).sum(-1)
    return a.abs() + b.abs() + 0.010 * (cosine + 0.2).relu()


def prioritize_grasps(mapping, result, tracks, goal, fps, floor, self_collision, *, cuda_graphs=False):
    """Hold the prop fixed, correct lost grasps, then prefer the original posture."""
    solver, rig = mapping.solver, mapping.rig
    valid = result.valid
    B, T = valid.shape
    moving = [name for name, obj in tracks.items() if not obj.fixed]
    if not moving or T < 4 or not rig.floating or not all(n in rig.names for n in ("l_wrist", "r_wrist")):
        return result
    poses = {name: x.flatten(0, 1) for name, x in result.object_poses.items()}
    q = result.qpos.flatten(0, 1)
    guards = torch.cat((solver.collision_offsets, mapping.check_offsets), 1)
    checked = result.checked_depth_m
    for name in moving:
        obj = tracks[name]
        if obj.hand_frame is None:
            continue
        pose = poses[name]
        demo = obj.hand_frame[0]
        for side, prefix in enumerate(("l_", "r_")):
            hand = [n.startswith(prefix) for n in mapping.link_names]
            thumb = [n.startswith(prefix + "thumb") for n in mapping.link_names]
            fingers = [
                h and n[2:].startswith(("index", "middle", "ring", "pinky"))
                for h, n in zip(hand, mapping.link_names, strict=True)
            ]
            if not any(thumb) or not any(fingers):
                continue
            groups = rig.tensor([thumb, fingers])
            mass = obj.anchors.weight @ groups.mT[obj.anchors.sample // solver.k]
            held = valid & (mass[..., 0] > 5) & (mass[..., 1] > 20)
            for other in moving:
                if other != name:
                    anchors = tracks[other].anchors
                    held &= (anchors.weight @ groups.mT[anchors.sample // solver.k]).sum(-1) < 5
            if not held.any():
                continue
            weights = rig.tensor(
                [float(h) * (5 if "distal" in n else 1) for h, n in zip(hand, mapping.link_names, strict=True)]
            )
            weights = weights / weights.sum()
            p, R = rig.fk(q, fused=True)
            rot = R.index_select(1, solver.links)
            centers = p.index_select(1, solver.links) + mv(rot, solver.center)
            Q = quat_to_R(pose[:, 3:])
            local = ((centers - pose[:, None, :3]) @ Q).reshape(B, T, -1, 3)
            err = ((local - demo).norm(dim=-1) * weights).sum(-1)
            same, blend = _interval(held, valid, err, fps)
            if not blend.any():
                continue
            depth, normal = _surface(centers, rot, guards, pose, obj.field)
            grip = _grip(depth, normal, *groups.bool()).view(B, T)
            base = depth.amax(-1).clamp_min(0).view(B, T).masked_fill(~valid, 0)
            score = (err + 2 * (grip + base)).masked_fill(~same, torch.inf)
            key = score.argmin(1)
            row = torch.arange(B, device=q.device)
            reference = demo[row, key]
            travel = ((demo - reference[:, None]).norm(dim=-1) * weights).sum(-1)
            eligible = (blend.amax(1) > 0) & (grip[row, key] < 0.008) & ((travel * blend).amax(1) < 0.040)
            if not eligible.any():
                continue
            center = weights @ centers
            offset = _support_offset(centers, rot, pose, key, guards, weights > 0, tracks, floor, T)
            fitted = _fit_wrist(
                rig,
                q,
                pose,
                valid,
                fps,
                torch.full_like(key, side),
                key,
                center,
                p,
                R,
                temporal=TemporalFilter(valid, q.dtype, fps, 0.14, velocity=0, jerk=12.0),
                polish=TemporalFilter(valid, q.dtype, fps, 0, velocity=0, jerk=0.035),
                weight=0.065,
                offset=offset,
                cuda_graphs=cuda_graphs,
            )
            trial = q.lerp(fitted, blend.reshape(-1, 1))
            trial = _seat(solver, trial, pose, obj, guards, weights, side, blend, valid, fps)
            # Filter the final arm configuration only inside the correction.
            amount = (blend * 5).clamp_max(1).flatten()[:, None]
            adjusted = trial[:, 7:]
            filtered = TemporalFilter(valid, q.dtype, fps, 0.0, velocity=0, jerk=0.12).apply(adjusted).flatten(0, 1)
            changing = (adjusted != q[:, 7:]).reshape(B, T, -1).any(1).repeat_interleave(T, 0)
            trial[:, 7:] = torch.where(changing, adjusted.lerp(filtered, amount).clamp(rig.lower, rig.upper), adjusted)
            tp, tR = rig.fk(trial, fused=True)
            tr = tR.index_select(1, solver.links)
            tc = tp.index_select(1, solver.links) + mv(tr, solver.center)
            after = ((tc - pose[:, None, :3]) @ Q).reshape(B, T, -1, 3)
            error = ((after - demo).norm(dim=-1) * weights).sum(-1)
            d, n = _surface(tc, tr, guards, pose, obj.field)
            distance = _grip(d, n, *groups.bool()).view(B, T)
            new = d.amax(-1).clamp_min(0).view(B, T).masked_fill(~valid, 0)
            # Compare entire valid trajectories. A smaller posture error
            # cannot compensate for losing object contact.
            keep = eligible & _safe(base, new)
            keep &= ((new <= 0.005) | (base > 0.005)).all(1)
            keep &= ((new <= 0.010) | (base > 0.010)).all(1)
            keep &= (error * blend).sum(1) < (err * blend).sum(1)
            keep &= (distance * blend).sum(1) < 0.85 * (grip * blend).sum(1)
            old_gap = _clearance(solver, centers, rot, guards, tracks, poses, floor, self_collision)
            gap = _clearance(solver, tc, tr, guards, tracks, poses, floor, self_collision)
            keep &= ~((gap < old_gap.clamp_max(0) - 0.00025).any(1).view(B, T) & valid).any(1)
            velocity = trial[:, 7:].view(B, T, -1).diff(dim=1).masked_fill(~valid[:, 1:, None], 0)
            keep &= velocity.abs().amax((1, 2)) * fps <= 6.5
            jerk = velocity.diff(n=2, dim=1).masked_fill(~valid[:, 3:, None], 0)
            keep &= jerk.square().mean(-1).sum(1) * fps**6 <= 120**2 * valid[:, 3:].sum(1)
            for other in moving:
                if other == name:
                    continue
                previous = _surface(centers, rot, guards, poses[other], tracks[other].field)[0]
                current = _surface(tc, tr, guards, poses[other], tracks[other].field)[0]
                keep &= ~(((current > previous.clamp_min(0) + 0.00025).any(1)).view(B, T) & valid).any(1)
                new = torch.maximum(new, current.amax(-1).view(B, T).masked_fill(~valid, 0))
            if keep.any():
                q = torch.where(keep.repeat_interleave(T)[:, None], trial, q)
                checked = torch.where(keep[:, None], new, checked)
    if checked is result.checked_depth_m:
        return result
    return solver._evaluate(
        q, goal, tracks, poses, valid, result.failed, result.pair_overflow, checked, result.repaired
    )
