"""Hierarchical grasp refinement for prescribed whole-body motion."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import torch

from eden.extensions.retargeting.surface.adjust import _safe
from eden.extensions.retargeting.surface.constraints import _motion_safe, deepest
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


def _witnesses(centers, rot, guards, pose, field, *, depth_only=False, trial_lanes=None):
    Q = quat_to_R(pose[:, 3:])
    origin = pose[:, None, :3]
    if centers.is_cuda and centers.dtype == torch.float32:
        from eden.extensions.retargeting.surface._cuda import deepest as reduce_guards

        return reduce_guards(
            guards,
            field,
            (centers, rot, origin, Q),
            depth_only=depth_only,
            trial_lanes=trial_lanes,
        )
    points = centers[:, :, None] + guards @ rot.mT
    return deepest((points - origin[:, :, None]) @ Q[:, None], field)


def _surface(centers, rot, guards, pose, field):
    depth, _, normal = _witnesses(centers, rot, guards, pose, field)
    return depth, normal


def _clearance(
    solver,
    centers,
    rot,
    guards,
    tracks,
    poses,
    floor,
    self_collision,
    *,
    trial_lanes=None,
):
    """Check static obstacles, support planes and enabled self collisions."""
    gaps = []
    if floor is not None:
        gaps.append(centers[..., 2] + _support(guards, rot[..., 2, :]) - floor)
    for name, obj in tracks.items():
        if not obj.fixed:
            continue
        # A clearance check needs only the distance, not the contact
        # Jacobian. Skip the argmin and gradient fetches in the CUDA kernel.
        gaps.append(
            -_witnesses(
                centers,
                rot,
                guards,
                poses[name],
                obj.field,
                depth_only=True,
                trial_lanes=trial_lanes,
            )[0]
        )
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


def _travel(offset, rotation, witness):
    """Transport each link's material point at t into t+1 in the prop frame."""
    return offset.diff(dim=1) + mv(rotation.diff(dim=1), witness[:, :-1])


def _slip_safe(active, original, fixed, reselected, *, edited=None):
    """Require both mean and median travel to hold on the original digit pairs."""
    pairs = active[:, :-1] & active[:, 1:]
    if edited is not None:
        pairs &= (edited[:, :-1] | edited[:, 1:])[..., None]

    def stats(travel):
        values = travel.masked_fill(~pairs, 0)
        # The sample count is identical across all three measurements.
        return values.sum((1, 2)), values.masked_fill(~pairs, torch.nan).flatten(1).nanmedian(1).values

    total, median = stats(original)
    keep = pairs.any((1, 2))
    for motion in (fixed, reselected):
        new_total, new_median = stats(motion)
        keep &= (new_total <= total) & (new_median <= median)
    return keep


def _fade_edges(area, valid, fps, dtype):
    """Half-cosine taper at real transitions only, including padded batches."""
    T = valid.shape[1]
    t = torch.arange(T, device=valid.device)[None]
    outside = valid & ~area
    left = t.masked_fill(~outside, -T).cummax(1).values
    right = t.masked_fill(~outside, 2 * T).flip(1).cummin(1).values.flip(1)
    distance = torch.minimum(t - left, right - t)
    width = max(2, round(fps * 0.13))
    phase = torch.where(distance >= T, width, distance).clamp(0, width).to(dtype) / width
    return (0.5 - 0.5 * torch.cos(torch.pi * phase)) * area


def _transition_window(blend, same, valid, fps, dtype):
    """Measure the entry and exit of a recovery separately, within one hold."""
    t = torch.arange(valid.shape[1], device=valid.device)[None]
    active = (blend > 0) & same & valid
    first = t.masked_fill(~active, valid.shape[1]).amin(1)
    last = t.masked_fill(~active, -1).amax(1)
    # The recording can start or end mid-grasp. Never invent a release
    # at the end of a row that has been padded to match a longer clip.
    boundaries = torch.stack((first, last), 1)
    interior = (first <= last)[:, None] & (boundaries > 0) & (boundaries < valid.sum(1, True) - 1)
    delta = boundaries[..., None] - t[:, None]
    radius = max(1, round(0.13 * fps))
    # A third difference on [i, i+3] is centered at i + 1.5.
    windows = ((delta[..., :-3] - 1.5).abs() < radius) & interior[..., None] & valid[:, None, 3:]
    distance = delta.abs().to(dtype)
    distance.masked_fill_(~(interior[..., None] & (same & valid)[:, None]), torch.inf)
    return distance, windows


def _taper(distance, radius):
    phase = (distance / radius).clamp_max(1)
    return (0.5 + 0.5 * torch.cos(torch.pi * phase)).masked_fill(distance >= radius, 0)


def _transition_cost(joints, windows):
    """Total and peak squared jerk at entry and exit, kept separate."""
    energy = joints.reshape(len(windows), -1, joints.shape[-1]).diff(n=3, dim=1).square().mean(-1)
    local = energy[:, None].masked_fill(~windows, 0)
    return local.sum(2), local.amax(2)


@dataclass
class _GraspLimits:
    """Shared constraints for wrist recovery and its optional smoothing pass."""

    valid: torch.Tensor
    blend: torch.Tensor
    pose: torch.Tensor
    rotation: torch.Tensor
    demo: torch.Tensor
    weights: torch.Tensor
    groups: torch.Tensor
    max_error: torch.Tensor
    max_grip: torch.Tensor

    def check(self, centers, depth, normal, before):
        B, T = self.valid.shape
        local = ((centers - self.pose[:, None, :3]) @ self.rotation).reshape(B, T, -1, 3)
        error = ((local - self.demo).norm(dim=-1) * self.weights).sum(-1)
        grip = _grip(depth, normal, *self.groups).view(B, T)
        after = depth.amax(-1).clamp_min(0).view(B, T).masked_fill(~self.valid, 0)
        keep = _safe(before, after)
        for limit in (0.005, 0.010):
            keep &= ((after <= limit) | (before > limit)).all(1)
        keep &= (error * self.blend).sum(1) < self.max_error
        keep &= (grip * self.blend).sum(1) < self.max_grip
        return keep, after


def _hand_depth_safe(mesh, field, limits, previous, candidate, edited):
    """Check all hand vertices on edited frames, reducing each link separately."""
    valid = limits.valid
    rows = (edited & valid).flatten().nonzero().flatten()
    if not len(rows):
        return torch.ones(len(valid), device=valid.device, dtype=torch.bool)
    links, blocks = mesh
    clips = rows // valid.shape[1]
    origin, rotation = limits.pose[rows, :3], limits.rotation[rows]

    def depth(fk):
        p, R = fk
        c = p[rows[:, None], links]
        r = R[rows[:, None], links]
        if c.is_cuda and c.dtype == torch.float32:
            from eden.extensions.retargeting.surface._cuda import deepest as reduce_guards

            values = reduce_guards(blocks, field, (c, r, origin, rotation), clips=clips, depth_only=True)[0]
        else:
            points = c[:, :, None] + blocks @ r.mT
            local = (points - origin[:, None, None]) @ rotation[:, None]
            values = -field.query(local, clips=clips)[0].amin(-1)
        result = c.new_zeros(len(rows), p.shape[1])
        return result.scatter_reduce_(1, links.expand_as(values), values, "amax")

    worse = torch.zeros_like(valid)
    worse.view(-1)[rows] = (depth(candidate) > depth(previous)).any(-1)
    return ~worse.any(1)


def _refine_transitions(q, penetration, rig, fps, limits, same, changing, design, normals, outward, drift, check):
    """Reduce jerk at the two ends of the correction relative to the accepted fit."""
    from eden.extensions.retargeting.surface.solver import _solve

    valid = limits.valid
    distance, windows = _transition_window(limits.blend, same, valid, fps, q.dtype)
    old = q[:, 7:]
    energy, peak = _transition_cost(old, windows)
    # Large normal weights limit crossing the surface. Fit motion in the
    # tangent plane with a smaller penalty to allow the fingers to turn.
    damping = 0.05
    H = design.mT @ design + normals.mT @ normals
    H.diagonal(dim1=-2, dim2=-1).add_(damping)
    rhs = mv(design.mT, drift)
    normal_rhs = mv(normals.mT, 8 * outward)

    def target(strength):
        filtered = TemporalFilter(valid, q.dtype, fps, 0, velocity=0, jerk=strength).apply(old)
        return rhs + damping * (filtered.flatten(0, 1) - old) * changing

    def solve(goal, lift):
        step, info = _solve(H, goal + lift * normal_rhs, True)
        return step.clamp(-0.015, 0.015), info.view_as(valid)

    result, checked = q, penetration
    best = energy.sum(1)

    def consider(update, weight):
        nonlocal result, checked, best
        step, info = update
        mask = (weight > 0).reshape(-1, 1) & changing
        joints = (old + step * weight.reshape(-1, 1)).clamp(rig.lower, rig.upper)
        trial = q.clone()
        trial[:, 7:] = torch.where(mask, joints, old)
        local, high = _transition_cost(trial[:, 7:], windows)
        cost = local.sum(1)
        ok, new = check(trial)
        ok &= ((local <= energy) & (high <= peak)).all(1) & (cost < best)
        ok &= ((info == 0) | (weight == 0)).all(1)
        best = torch.where(ok, cost, best)
        result = torch.where(ok.repeat_interleave(valid.shape[1])[:, None], trial, result)
        checked = torch.where(ok[:, None], new, checked)

    # Compare a full correction and a gentler, wider taper. A tight
    # contact may prevent improving both ends together. Also test each
    # end of a narrower, clearance-biased step against the complete clip.
    nearest = distance.amin(1)
    goal = target(1.5)
    consider(solve(goal, 0.00004), _taper(nearest, max(2, round(0.20 * fps))))
    consider(solve(target(0.12), 0.00004), _taper(nearest, max(2, round(0.27 * fps))))
    tight = solve(goal, 0.00015)
    weight = _taper(distance, max(2, round(0.13 * fps)))
    consider(tight, weight.amax(1))
    for edge in weight.unbind(1):
        consider(tight, edge)
    return result, checked


def _smooth_grasp(
    mapping, q, fps, limits, same, changing, prefix, field, guards, fk, surface, penetration, clearance, min_gap
):
    args = mapping, fps, limits, same, changing, prefix, field, guards, clearance, min_gap
    result, checked = _project_grasp(q, penetration, *args, state=(fk, surface))
    # Evaluate the transition against the accepted fit, including any
    # newly selected material points and the actual per-frame depths.
    return _project_grasp(result, checked, *args, state=None, transition=True)


def _project_grasp(
    q,
    penetration,
    mapping,
    fps,
    limits,
    same,
    changing,
    prefix,
    field,
    guards,
    clearance,
    min_gap,
    *,
    state,
    transition=False,
):
    """Project a jerk correction onto moving contacts, accepting whole clips only."""
    from eden.extensions.retargeting.surface.solver import _solve

    solver, rig = mapping.solver, mapping.rig
    valid, blend, pose, Q = limits.valid, limits.blend, limits.pose, limits.rotation
    B, T = valid.shape
    cols = [i for i, n in enumerate(mapping.link_names) if n.startswith(prefix)]
    hand = rig.index(cols)
    parts = ("thumb", "index", "middle", "ring", "pinky", "wrist")
    groups = rig.tensor([[mapping.link_names[i][2:].startswith(n) for i in cols] for n in parts]).bool()

    def contacts(c, r, depth, index):
        # Keep time within its clip, even on adjacent rows of a padded batch.
        peak, link = depth[:, None, hand].masked_fill(~groups, -torch.inf).max(-1)
        z = guards[hand[None], index[:, hand]]
        u = (c[:, hand] - pose[:, None, :3]) @ Q
        rotation = Q.mT[:, None] @ r[:, hand]
        return tuple(x.unflatten(0, (B, T)) for x in (u, rotation, z, peak, link))

    def evaluate(x):
        p, R = rig.fk(x, fused=True)
        r = R.index_select(1, solver.links)
        c = p.index_select(1, solver.links) + mv(r, solver.center)
        return (p, R, c, r), _witnesses(c, r, guards, pose, field)

    (p, R, c, r), (depth, index, normal) = evaluate(q) if state is None else state
    u, rotation, z, peak, link = contacts(c, r, depth, index)
    active = valid[..., None] & (peak > -0.020)
    travel = _travel(u, rotation, z)
    original = travel.norm(dim=-1).gather(-1, link[:, :-1])

    # A rotating link can change its closest point. Use the same point
    # at both ends of each forward or backward difference.
    d = depth[:, hand]
    near = (d > -0.020).view(B, T, -1) & valid[..., None]
    edges = near[:, 1:] & near[:, :-1]
    # The transition solve also accounts for travel to the adjacent
    # fixed frame when the same material is still close at release.
    if not transition:
        edges &= (same[:, 1:] & same[:, :-1])[..., None]
    backward = -u.diff(dim=1) - mv(rotation.diff(dim=1), z[:, 1:])
    drift = torch.zeros_like(u)
    drift[:, :-1] += travel * edges[..., None]
    drift[:, 1:] += backward * edges[..., None]
    drift = mv(Q[:, None], drift.flatten(0, 1))

    # Keep the most engaged link per digit stiff, taper nearby links.
    weight = ((d + 0.025) / 0.022).clamp(0, 1)
    weight *= 0.2 + 0.8 * (d[:, None] == peak.flatten(0, 1)[..., None]).any(1).to(d)
    point = c[:, hand] + mv(r[:, hand], z.flatten(0, 1))
    J = rig.jacobian(q, p, R, solver.links[hand], point)[0][..., 6:] * changing[:, None, None]
    A = (J * weight[..., None, None]).flatten(1, 2)
    old = q[:, 7:]

    def check(trial):
        (tp, tR, tc, tr), (td, ti, tn) = evaluate(trial)
        tu, t_rot, tz, t_peak, t_link = contacts(tc, tr, td, ti)
        fixed = _travel(tu, t_rot, z).norm(dim=-1).gather(-1, link[:, :-1])
        reselected = _travel(tu, t_rot, tz).norm(dim=-1).gather(-1, t_link[:, :-1])
        ok = _slip_safe(active, original, fixed, reselected)
        # Long holds outside the edit can hide a slip at pickup or release.
        edited = (trial[:, 7:] != old).any(-1).view(B, T)
        ok &= _slip_safe(active, original, fixed, reselected, edited=edited)
        ok &= ~(active & (t_peak <= -0.020)).any((1, 2))
        # Reject loss of a close contact. Ignore changes under 0.1 mm
        # around the inner threshold, but never relax the outer boundary.
        margin = 0.0001 if transition else 0.0
        receding = (peak > -0.010) & (t_peak <= -0.010 + margin) & (peak - t_peak > 0.0001)
        ok &= ~(active & receding).any((1, 2))
        displacement = tu - u + mv(t_rot - rotation, z)
        ok &= displacement.norm(dim=-1).masked_fill(~near, 0).amax((1, 2)) <= 0.00125
        feasible, new = limits.check(tc, td, tn, penetration)
        ok &= feasible & _motion_safe(old, trial[:, 7:], valid, step_slack=0, check_peak=True)
        ok &= ~((clearance(tc, tr) < min_gap).any(1).view(B, T) & valid).any(1)
        if transition:
            # Test every link on each valid frame. An improvement at the
            # worst contact cannot pay for deeper penetration elsewhere.
            ok &= ~((td > depth.clamp_min(0)).any(-1).view(B, T) & valid).any(1)
            dropped = (peak > -0.005) & (t_peak <= -0.005)
            changed = (peak > -0.020) != (t_peak > -0.020)
            ok &= ~((dropped | changed) & valid[..., None]).any((1, 2))
            mesh = mapping.hand_mesh.get(prefix)
            if mesh is not None:
                ok &= _hand_depth_safe(mesh, field, limits, (p, R), (tp, tR), edited & ok[:, None])
        return ok, new

    if transition:
        # Allow at most 0.5 mm of contact drift correction in the new
        # solve. Add a separate target for links within 0.6 mm of contact.
        normal_rows = mv(J.mT, mv(Q[:, None], normal[:, hand]))
        normal_rows *= (8 * (d > -0.0006).to(q))[..., None]
        outward = ((d + 0.0006) / 0.0006).clamp(0, 1)
        move = 0.075 * drift
        move *= 0.0005 / move.norm(dim=-1, keepdim=True).clamp_min(0.0005)
        desired = (move * weight[..., None]).flatten(1, 2)
        return _refine_transitions(
            q, penetration, rig, fps, limits, same, changing, A, normal_rows, outward, desired, check
        )

    target = TemporalFilter(valid, q.dtype, fps, 0, velocity=0, jerk=1.5).apply(old).flatten(0, 1)
    delta = (target - old) * changing
    damping = 0.014
    H = A.mT @ A
    H.diagonal(dim1=-2, dim2=-1).add_(damping)
    polish = TemporalFilter(valid, q.dtype, fps, 0, velocity=0, jerk=0.05)
    # Allow the update to taper just outside the blend, within this grasp.
    area = torch.nn.functional.max_pool1d((blend > 0).to(q).unsqueeze(1), 5, 1, 2)[:, 0].bool() & same
    push = 0.2 * mv(Q[:, None], normal[:, hand]) * (d + 0.0002).clamp(0, 0.003)[..., None]

    def propose(gain):
        move = gain * drift
        move *= 0.001 / move.norm(dim=-1, keepdim=True).clamp_min(0.001)
        b = ((move + push) * weight[..., None]).flatten(1, 2)
        step, info = _solve(H, mv(A.mT, b) + damping * delta, True)
        step = delta + polish.apply(torch.where((info == 0)[:, None], step, 0) - delta).flatten(0, 1)
        trial = q.clone()
        mask = area.reshape(-1, 1) & changing
        trial[:, 7:] = torch.where(mask, (old + step.clamp(-0.025, 0.025)).clamp(rig.lower, rig.upper), old)
        return trial, ((info == 0).view(B, T) | ~area).all(1)

    accepted = torch.zeros(B, dtype=torch.bool, device=q.device)
    result, checked = q, penetration
    # Retry with stronger contact tracking if the first solve slips.
    for gain in (0.125, 0.25):
        trial, solved = propose(gain)
        ok, new = check(trial)
        ok &= solved & ~accepted
        result = torch.where(ok.repeat_interleave(T)[:, None], trial, result)
        checked = torch.where(ok[:, None], new, checked)
        accepted |= ok
    # Taper the final update. Recheck the entire clip because an
    # intermediate posture can cut through the object at the transition.
    fade = _fade_edges(area, valid, fps, q.dtype)
    tapered = q.lerp(result, fade.reshape(-1, 1))
    ok, new = check(tapered)
    return torch.where(ok.repeat_interleave(T)[:, None], tapered, result), torch.where(ok[:, None], new, checked)


def prioritize_grasps(mapping, result, tracks, goal, fps, floor, self_collision, *, cuda_graphs=False, smooth=True):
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
            d, index, n = _witnesses(tc, tr, guards, pose, obj.field)
            limits = _GraspLimits(
                valid, blend, pose, Q, demo, weights, groups.bool(), (err * blend).sum(1), 0.85 * (grip * blend).sum(1)
            )
            keep, new = limits.check(tc, d, n, base)
            keep &= eligible
            clearance = partial(
                _clearance,
                solver,
                guards=guards,
                tracks=tracks,
                poses=poses,
                floor=floor,
                self_collision=self_collision,
            )
            min_gap = clearance(centers, rot).clamp_max(0) - 0.00025
            gap = clearance(tc, tr)
            keep &= ~((gap < min_gap).any(1).view(B, T) & valid).any(1)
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
                if smooth and len(moving) == 1:
                    trial, new = _smooth_grasp(
                        mapping,
                        trial,
                        fps,
                        limits,
                        same,
                        changing,
                        prefix,
                        obj.field,
                        guards,
                        (tp, tR, tc, tr),
                        (d, index, n),
                        new,
                        clearance,
                        torch.maximum(min_gap, gap.clamp_max(0) - 0.0001),
                    )
                q = torch.where(keep.repeat_interleave(T)[:, None], trial, q)
                checked = torch.where(keep[:, None], new, checked)
    if checked is result.checked_depth_m:
        return result
    return solver._evaluate(
        q, goal, tracks, poses, valid, result.failed, result.pair_overflow, checked, result.repaired
    )
