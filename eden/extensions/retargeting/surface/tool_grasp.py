"""Carry a single demonstrated tool grip from pickup through the last stroke."""

from __future__ import annotations

import torch

from eden.extensions.retargeting.surface.constraints import _motion_safe
from eden.extensions.retargeting.surface.priority import _clearance, _grip, _support_offset, _travel, _witnesses
from eden.extensions.retargeting.surface.rig import mv
from eden.extensions.retargeting.surface.support import _smooth
from eden.extensions.retargeting.surface.swing import _fit_wrist, _tool_track, _window
from eden.extensions.retargeting.surface.temporal import TemporalFilter
from eden.utils.geom import quat_to_R


def _carry(held, valid, fps):
    """Only a true grasp transition warrants a fade, not truncation of a clip."""
    t = torch.arange(held.shape[1], device=held.device)[None]
    first = t.masked_fill(~held, held.shape[1]).amin(1, True)
    last = t.masked_fill(~held, -1).amax(1, True)
    fade = max(2, round(fps * 0.45))
    start = torch.where(first > 0, t - first, fade)
    end = torch.where(last + 1 < valid.sum(1, True), last - t, fade)
    return _smooth(torch.minimum(start, end) / fade) * held


def _references(score, held, support, gain, fps):
    """Choose a clean observed grasp with several consecutive frames of contact."""
    available = held & (support > 0.045)
    radius = max(1, round(fps * 0.08))
    neighborhood = _window(score.clamp_max(0.035)[..., None], radius).squeeze(-1)
    quality = score + neighborhood / (2 * radius + 1)
    quality = quality.masked_fill(~available, torch.inf)
    return (quality - 0.004 * gain).argmin(1), available.any(1)


def _accept(base, after, valid, q, trial):
    old, old_pen, old_gap, old_slip, old_grip = base
    loss, pen, gap, slip, grip = after
    ok = loss < old * 0.97
    ok &= slip <= old_slip + 1e-5
    ok &= grip <= old_grip + 1e-5
    ok &= pen.amax(1) <= old_pen.amax(1).clamp_min(0.003) + 1e-6
    for threshold in (0.005, 0.010):
        ok &= (pen > threshold).sum(1) <= (old_pen > threshold).sum(1)
    ok &= pen.square().sum(1) <= old_pen.square().sum(1) + 1e-6
    ok &= gap.amax(1) <= old_gap.amax(1) + 0.0002
    ok &= gap.norm(dim=1) <= old_gap.norm(dim=1) + 0.00005 * valid.sum(1).to(q).sqrt()
    ok &= (gap > 0.005).sum(1) <= (old_gap > 0.005).sum(1)
    return ok & _motion_safe(q[..., 7:], trial[..., 7:], valid, check_peak=True)


def _seat(solver, q, pose, obj, guards, hand, side, blend, valid, fps, *, sustained):
    """Resolve shaft clearance by translating the active wrist along contact normals."""
    rig = solver.rig
    T = valid.shape[1]
    wrist = rig.index([rig.names.index(n) for n in ("l_wrist", "r_wrist")])
    free = rig.moves[wrist].sum(0) == 1
    select = side.repeat_interleave(T)
    rows = torch.arange(len(q), device=q.device)
    smooth = TemporalFilter(valid, q.dtype, fps, 0.4, velocity=0, jerk=10.0 if sustained else 4.0)
    Q = quat_to_R(pose[:, 3:])
    for _ in range(3):
        p, R = rig.fk(q, fused=True)
        rot = R.index_select(1, solver.links)
        centers = p.index_select(1, solver.links) + mv(rot, solver.center)
        d, _, n = _witnesses(centers, rot, guards, pose, obj.field)
        error = d + 0.00075
        strength = (hand > 0) * ((700 * error + 1).clamp(0, 12) + 0.1 * (d > -0.005).to(q))
        mat = n.mT * strength[:, None]
        rhs = mv(mat, error.clamp(-0.004, 0.012))
        delta, info = torch.linalg.solve_ex(0.20 * rig.eye + mat @ n, rhs[..., None])
        target = Q @ torch.where((info == 0)[:, None, None], delta, 0)
        point = (hand[..., None] * centers).sum(1)
        jv, _ = rig.jacobian(q, p, R, wrist, point[:, None].expand(-1, 2, 3))
        J = jv[rows, select, :, 6:] * free
        sol, info = torch.linalg.solve_ex(J @ J.mT + 0.003 * rig.eye, target)
        step = torch.where((info == 0)[:, None], mv(J.mT, sol.squeeze(-1)), 0)
        delta = smooth.apply(step) * blend[..., None]
        q[:, 7:] = (q[:, 7:] + delta.flatten(0, 1).clamp(-0.04, 0.04)).clamp(rig.lower, rig.upper)
    return q


def _fit(
    solver,
    names,
    guards,
    q,
    valid,
    tracks,
    transforms,
    fps,
    floor,
    self_collision,
    support,
    side,
    gain,
    held,
    *,
    cuda_graphs,
):
    rig = solver.rig
    B, T = valid.shape
    name = next(k for k, x in tracks.items() if not x.fixed)
    obj = tracks[name]
    pose = transforms[name]
    Q = quat_to_R(pose[:, 3:])
    group = rig.tensor(
        [
            [
                [s.startswith(prefix + "thumb") for s in names],
                [s.startswith(prefix) and s[2:].startswith(("index", "middle", "ring", "pinky")) for s in names],
            ]
            for prefix in ("l_", "r_")
        ]
    )[side].bool()
    thumb, digits = group.unbind(1)
    weights = (thumb.to(q) * 2.0 + digits) * (1 + rig.tensor([3 if "distal" in n else 0 for n in names]))
    weights = weights / weights.sum(-1, keepdim=True).clamp_min(1)
    measure = held & (support > 0.005)
    pair = measure[:, 1:] & measure[:, :-1]
    rows = torch.arange(len(names), device=q.device)
    bare = q.flatten(0, 1)

    def evaluate(x):
        p, R = rig.fk(x.flatten(0, 1), fused=True)
        rot = R.index_select(1, solver.links)
        c = p.index_select(1, solver.links) + mv(rot, solver.center)
        d, index, n = _witnesses(c, rot, guards, pose, obj.field)
        gap = _clearance(solver, c, rot, guards, tracks, transforms, floor, self_collision)
        penetration = d.amax(-1).clamp_min(0).view(B, T).masked_fill(~valid, 0)
        collision = (
            (-gap).amax(-1).clamp_min(0).view(B, T).masked_fill(~valid, 0)
            if gap.shape[1]
            else torch.zeros_like(penetration)
        )
        pinch = _grip(d.clamp(-0.05, 0.04), n, thumb.repeat_interleave(T, 0), digits.repeat_interleave(T, 0)).view(B, T)
        local = (c - pose[:, None, :3]) @ Q
        movement = _travel(
            local.view(B, T, -1, 3), (Q.mT[:, None] @ rot).view(B, T, -1, 3, 3), guards[rows, index].view(B, T, -1, 3)
        )
        speed = (movement.norm(dim=-1) * weights[:, None]).sum(-1)
        travel = (speed * pair).sum(1)
        grip = (pinch * measure).sum(1)
        cost = travel + 0.4 * grip + (penetration * measure).sum(1)
        return (cost, penetration, collision, travel, grip), (p, R, c, local, pinch, speed)

    base, (p, R, c, local, pinch, speed) = evaluate(q)
    hand = weights.repeat_interleave(T, 0)
    center = (hand[..., None] * c).sum(1)
    err = ((local.view(B, T, -1, 3) - obj.hand_frame[0]).norm(dim=-1) * weights[:, None]).sum(-1)
    score = pinch + 2 * base[1] + 0.15 * err + torch.nn.functional.pad(speed, (1, 0))
    key, usable = _references(score, held, support, gain, fps)
    usable &= thumb.any(1) & digits.any(1)
    # A large material velocity over the entire hold calls for carrying
    # the grip through the burst. Otherwise leave the existing strikes
    # alone and only join the pickup to the established moving grasp.
    duration = pair.sum(1).clamp_min(1) / fps
    sustained = base[3] > 0.18 * duration
    step = q[..., 7:].diff(dim=1).masked_fill(~valid[:, 1:, None], 0)
    fast = step.abs().amax((1, 2)) * fps > 5
    needs_fit = usable & (base[4] > 0.005 * measure.sum(1)) & (base[3] > 0.065 * duration)
    t = torch.arange(T, device=q.device)[None]
    start = t.masked_fill((gain < 0.1) | ~held, T).amin(1, True)
    joints = q[..., 7:]

    def carry(*, through, damp):
        if through:
            # Preserve the original placement at the table on both ends.
            lift = held & (support > 0.07)
            first = t.masked_fill(~lift, T).amin(1, True)
            last = t.masked_fill(~lift, -1).amax(1, True)
            edge = torch.minimum(t - first, last - t)
            taper = _smooth((edge + 0.12 * fps) / fps)
            mask = hand > 0
            weight, velocity = 0.065, 0.0
        else:
            taper = _smooth((start + 0.30 * fps - t) / (1.1 * fps))
            mask = rig.tensor([[n.startswith(prefix) for n in names] for prefix in ("l_", "r_")]).bool()[side]
            mask = mask.repeat_interleave(T, 0)
            # Dampen rapid roll at lift-off, without delaying a slow pickup.
            weight, velocity = (0.040, 2.0) if damp else (0.043, 0.5)

        offset = _support_offset(c, R.index_select(1, solver.links), pose, key, guards, mask, tracks, floor, T)
        if not through:
            offset[:, 2] += 0.003 * (1 - _smooth(support.flatten() / 0.045))
        candidate = _fit_wrist(
            rig,
            bare,
            pose,
            valid,
            fps,
            side,
            key,
            center,
            p,
            R,
            temporal=TemporalFilter(valid, q.dtype, fps, 0.3, velocity=velocity, jerk=22.0),
            polish=TemporalFilter(valid, q.dtype, fps, 0, velocity=0, jerk=0.08),
            offset=offset,
            weight=weight,
            cuda_graphs=cuda_graphs,
        )
        blend = _smooth(_carry(held, valid, fps).to(q) * taper.to(q))
        smooth = TemporalFilter(valid, q.dtype, fps, 0.3, velocity=0, jerk=1.0 if through else 4.0)
        trial = q.clone()
        active = (candidate.view_as(q)[..., 7:] != joints).any(1, True) & (blend > 0)[..., None]
        proposed = joints.lerp(smooth.apply(candidate[:, 7:]), blend[..., None])
        trial[..., 7:] = torch.where(active, proposed.clamp(rig.lower, rig.upper), joints)
        # Avoid undoing the support clearance while closing at pickup.
        seat = blend if through else blend * _smooth((support - 0.012) / 0.06)
        _seat(solver, trial.flatten(0, 1), pose, obj, guards, hand, side, seat, valid, fps, sustained=through)
        clean = TemporalFilter(valid, q.dtype, fps, 0.1 if through else 0.4, velocity=0, jerk=3.0 if through else 5.0)
        filtered = clean.apply(trial[..., 7:])
        strength = (blend * (5 if through else 2)).clamp_max(1)
        corrected = trial[..., 7:].lerp(filtered, strength[..., None])
        trial[..., 7:] = torch.where(active, corrected.clamp(rig.lower, rig.upper), joints)
        return trial

    output, depth, keep = q, base[1], torch.zeros_like(usable)
    for through, damp in ((False, False), (False, True), (True, False)):
        selected = needs_fit & (sustained if through else ~sustained & (fast == damp))
        if not selected.any():
            continue
        trial = carry(through=through, damp=damp)
        after, _ = evaluate(trial)
        take = selected & _accept(base, after, valid, q, trial)
        output = torch.where(take[:, None, None], trial, output)
        depth = torch.where(take[:, None], after[1], depth)
        keep |= take
    return output, depth, keep


def stabilize(
    solver,
    names,
    guards,
    q,
    checked,
    valid,
    tracks,
    transforms,
    fps,
    floor,
    self_collision,
    support,
    stroke,
    *,
    cuda_graphs=False,
):
    """Fit only verified single-hand striking episodes and keep unchanged lanes exact."""
    _, side, gain, held = stroke
    lanes = (gain.amax(1) > 0).nonzero().flatten()
    if not len(lanes):
        return q, checked
    batch = lanes.expand(2) if len(lanes) == 1 and q.is_cuda else lanes

    def take(x):
        return x.index_select(0, batch)

    poses = {k: take(v).flatten(0, 1) for k, v in transforms.items()}
    packed = {k: _tool_track(v, batch) for k, v in tracks.items()}
    trial, depth, keep = _fit(
        solver,
        names,
        guards,
        take(q),
        take(valid),
        packed,
        poses,
        fps,
        floor,
        self_collision,
        take(support),
        take(side),
        take(gain),
        take(held),
        cuda_graphs=cuda_graphs,
    )
    count = len(lanes)
    out = torch.where(keep[:, None, None], trial, take(q))
    checked_new = torch.where(keep[:, None], depth, take(checked))
    return q.index_copy(0, lanes, out[:count]), checked.index_copy(0, lanes, checked_new[:count])
