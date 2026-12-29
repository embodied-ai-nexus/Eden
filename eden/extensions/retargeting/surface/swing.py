"""Restore demonstrated oscillations that would be lost on the coarse time grid."""

from __future__ import annotations

import torch

from eden.extensions.retargeting.surface.constraints import deepest
from eden.extensions.retargeting.surface.rig import mv
from eden.extensions.retargeting.surface.temporal import TemporalFilter
from eden.utils.geom import R_to_quat, quat_box_minus, quat_mul, quat_to_R


def _window(x, radius):
    """Centered sum with zero padding."""
    prefix = torch.nn.functional.pad(x, (0, 0, radius + 1, radius)).cumsum(1)
    return prefix[:, 2 * radius + 1 :] - prefix[:, : -2 * radius - 1]


def _repeated_strokes(position, held, fps):
    """Require three distinct turns in one second. A lift and return also have excess path length."""
    lag = max(1, round(fps / 5))
    if position.shape[1] <= 2 * lag:
        return torch.zeros_like(held)
    travel = position[:, lag:] - position[:, :-lag]
    before, after = travel[:, :-lag], travel[:, lag:]
    a, b = before.norm(dim=-1), after.norm(dim=-1)
    # Ignore tiny changes of direction around a stationary grasp. Count a
    # sustained turn once, even when many adjacent frames satisfy the test.
    turn = ((before * after).sum(-1) < -0.3 * a * b) & (a > 0.02) & (b > 0.02)
    turn &= held[:, : -2 * lag] & held[:, lag:-lag] & held[:, 2 * lag :]
    turn = torch.nn.functional.pad(turn, (lag, lag))
    onset = turn & ~torch.nn.functional.pad(turn[:, :-1], (1, 0))
    count = _window(onset.to(position)[..., None], max(1, round(fps / 2)))
    # Permit tapering around a burst without enabling an isolated lift elsewhere in the clip.
    return _window((count >= 3).to(position), max(1, round(fps)))[..., 0] > 0


def _activity(source, mass, valid, fps):
    # Path length in excess of displacement detects repeated reversals.
    # Express rotation as travel at an 11 cm lever arm.
    B, T = valid.shape
    step = torch.cat((source[..., :3].diff(dim=1), 0.11 * quat_box_minus(source[:, 1:, 3:], source[:, :-1, 3:])), -1)
    step = step.masked_fill(~valid[:, 1:, None], 0)
    path = torch.cat((step, step.norm(dim=-1, keepdim=True)), -1)
    motion = _window(torch.nn.functional.pad(path, (0, 0, 1, 0)), max(1, round(fps / 3)))
    excess = motion[..., 6] - motion[..., :6].norm(dim=-1)
    active = ((excess - 0.11) / 0.06).clamp(0, 1)
    # Require sustained motion and a single holding hand. Taper both ends
    # of each interval so no correction is introduced at a grasp transition.
    side = (mass * valid[..., None]).sum(1).argmax(1)
    hand = mass.gather(2, side[:, None, None].expand(B, T, 1)).squeeze(-1)
    held = (hand > 40) & (mass.sum(-1) - hand < 0.50 * hand) & valid
    active *= _repeated_strokes(source[..., :3], held, fps)
    radius = max(1, round(fps / 4))
    rate = _window((active * held)[..., None], radius) / (2 * radius + 1)
    gain = ((rate - 0.45) / 0.35).clamp(0, 1)
    gain *= gain.sum(1, keepdim=True) > fps * 0.5
    radius = max(1, round(fps / 8))
    gain = _window(gain, radius) / (2 * radius + 1)
    return side, gain * _fade(held, radius)


def _fade(allowed, radius):
    # Erode each safe interval before tapering so rejected frames never move.
    mask = allowed.to(torch.float32)[..., None]
    full = _window(mask, radius) == 2 * radius + 1
    x = _window(full.to(mask), radius) / (2 * radius + 1)
    return x.square() * (3 - 2 * x)


def _striking_tool(field):
    """Look for a transverse head that extends beyond a narrow central shaft."""
    spans, order = field.surface_spans().sort(dim=-1)
    short, middle, long = spans.unbind(-1)
    slender = (long > 4 * short) & (long > 1.4 * middle) & (short > 0) & (middle < 0.18)
    if not slender.any():
        return slender
    # Test the central cross section normal to each possible long axis.
    # Measuring just the box also picks up pans and cylinders. A striking
    # head extends substantially farther sideways than the grip does.
    phi = field.grid.select(-4, 0)
    widths = []
    for axis in range(3):
        section = phi.select(axis - 3, phi.shape[axis - 3] // 2) <= 0
        transverse = []
        for j, occupied in zip((j for j in range(3) if j != axis), (section.any(-1), section.any(-2))):
            idx = torch.arange(occupied.shape[-1], device=phi.device)
            lo = torch.where(occupied, idx, len(idx)).amin(-1)
            hi = torch.where(occupied, idx, -1).amax(-1)
            transverse.append((hi - lo + 1) * (field.high[..., j] - field.low[..., j]) / (len(idx) - 1))
        widths.append(torch.maximum(*transverse))
    shaft = torch.stack(widths, -1).gather(-1, order[..., 2:]).squeeze(-1)
    return slender & (shaft > 0) & (2 * shaft < middle)


def transfer(solver, q, pose, track, valid, fps, guards, depth, graph=None):
    """Fit missing motion with arm-only IK. Carry the prop by the achieved wrist transform."""
    rig = solver.rig
    wrists = ("l_wrist", "r_wrist")
    if not rig.floating or not all(w in rig.names for w in wrists) or valid.shape[1] < 3:
        return q, pose, depth
    field = track.field
    # Restrict this pass to narrow implements. Test each clip separately
    # even when the batch shares a single field.
    tool = _striking_tool(field) & (valid.sum(1) >= fps)
    if graph is not None:
        tool &= ~graph.active
    if not tool.any():
        return q, pose, depth
    a = track.anchors
    arm = rig.tensor([[float(n.startswith(s)) for s in ("l_", "r_")] for n in rig.names])
    mass = a.weight @ arm[solver.links[a.sample // solver.k]]
    clean = TemporalFilter(valid, q.dtype, fps, 0.6, velocity=0)
    source = clean.pose(track.poses).view(*valid.shape, 7)
    side, gain = _activity(source, mass, valid, fps)
    gain = gain * tool[:, None, None]
    if not gain.any():
        return q, pose, depth

    # Match only the missing band. The low-frequency reach and orientation
    # already include the robot's proportions and fitted contact locations.
    slow = TemporalFilter(valid, torch.float64 if fps > 60 else q.dtype, fps, 800.0, velocity=0)

    def detail(x):
        y = slow.pose(x.to(slow.matrix)).to(x).view_as(x)
        return torch.cat((x[..., :3] - y[..., :3], quat_box_minus(x[..., 3:], y[..., 3:])), -1)

    error = detail(source) - detail(clean.pose(pose).view_as(source))
    weight = 0.14
    error[..., 3:] *= weight
    error = error.flatten(0, 1)

    # Use only the chain exclusive to the holding wrist. The floating base,
    # spine, other arm and all finger joints keep the collision-repaired fit.
    wrist = rig.index([rig.names.index(w) for w in wrists])
    p, R = rig.fk(q, fused=True)
    jv, jw = rig.jacobian(q, p, R, wrist, pose[:, None, :3].expand(-1, 2, 3))
    rows = torch.arange(len(q), device=q.device)
    select = side.repeat_interleave(valid.shape[1])
    J = torch.cat((jv, weight * jw), 2)[rows, select, :, 6:]
    J *= rig.moves[wrist].sum(0) == 1
    slack = torch.minimum(q[:, 7:] - rig.lower, rig.upper - q[:, 7:])
    mobility = (slack / 0.14).clamp(0, 1)
    scaled = J * mobility[:, None]
    H = scaled @ scaled.mT
    H.diagonal(dim1=-2, dim2=-1).add_(0.00085)
    solution, info = torch.linalg.solve_ex(H, error[..., None])
    change = mobility * mv(scaled.mT, solution.squeeze(-1))
    solved = (info == 0) & change.isfinite().all(-1)
    finite = (solved.view_as(valid) | ~valid).all(1)
    change = change.masked_fill(~solved[:, None], 0)
    smooth = TemporalFilter(valid, q.dtype, fps, 2.6, velocity=0)
    change = smooth.apply(change.clamp(-0.4, 0.4)) * gain
    idx = rows, wrist[select]
    moving = gain.squeeze(-1) > 0
    ceiling = depth.clamp_min(0.002) + 0.0001

    def carry(delta):
        # Limit the added speed with one scalar per clip. Framewise clipping
        # can cut off an individual stroke and introduce sharp reversals.
        speed = delta.diff(dim=1).abs().amax((1, 2)) * fps
        delta = delta * (4.2 / speed.clamp_min(4.2))[:, None, None]
        joints = (q[:, 7:] + delta.flatten(0, 1)).clamp(rig.lower, rig.upper)
        updated = torch.cat((q[:, :7], joints), -1)
        after, rot = rig.fk(updated, fused=True)
        turn = rot[idx] @ R[idx].mT
        xyz = after[idx] + mv(turn, pose[:, :3] - p[idx])
        quat = quat_mul(R_to_quat(turn), pose[:, 3:])
        result = torch.cat((xyz, quat), -1)

        frame = rot.index_select(1, solver.links)
        c = after.index_select(1, solver.links) + mv(frame, solver.center)
        points = c[:, :, None] + guards @ frame.mT
        local = (points - result[:, None, None, :3]) @ quat_to_R(result[:, 3:])[:, None]
        new = deepest(local, field)[0].amax(-1).clamp_min(0).view_as(depth)
        safe = (new <= ceiling) | ~moving
        return updated, result, new, safe

    updated, result, new, safe = carry(change)
    if not safe.all():
        # A stationary hand may be close to the end of a stroke. Back the
        # whole arc away from the blocked poses instead of pausing at impact.
        w = (~safe).to(q)
        offset = (w[:, None, :] @ change) / w.sum(1)[:, None, None].clamp_min(1)
        updated, result, new, safe = carry(change - gain * (1.3 * offset).clamp(-0.22, 0.22))

    # Never splice individual corrected frames into an unsafe trajectory.
    take = moving & (safe.all(1) & finite)[:, None]
    mask = take.reshape(-1, 1)
    return torch.where(mask, updated, q), torch.where(mask, result, pose), torch.where(take, new, depth)
