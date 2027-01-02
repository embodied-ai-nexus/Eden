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


def _single_lift(support, valid, held, fps):
    """Find an uninterrupted one-hand carry between two supported poses."""
    t = torch.arange(valid.shape[1], device=valid.device)[None]
    air = (support > 0.005) & valid
    first = t.masked_fill(~air, valid.shape[1]).amin(1, True)
    last = t.masked_fill(~air, -1).amax(1, True)
    interval = (t >= first) & (t <= last)
    ok = ((air & held) | ~interval).all(1)
    ok &= (first[:, 0] >= 0.4 * fps) & (last[:, 0] + 1 < valid.sum(1))
    ok &= (last - first)[:, 0] >= fps
    return first, last, ok


def _lift_frame(held, first, last, speed, fps):
    """Find a settled palm before a single fast lift and return its transport envelope."""
    t = torch.arange(held.shape[1], device=held.device)[None]
    motion = torch.nn.functional.pad(speed, (1, 0))
    ascent = (t >= first) & (t < first + round(0.45 * fps))
    # Displacement is measured in object coordinates. Rapid but coherent
    # motion of both the hand and the prop needs no additional constraint.
    sliding = (motion * ascent).sum(1) * fps > 0.32 * ascent.sum(1)
    # Search only within the contiguous hold immediately before lift-off.
    start = t.masked_fill(held | (t >= first), -1).amax(1, True) + 1
    begin = torch.maximum(start, first - round(0.6 * fps))
    stable = (t > begin) & (t < first - 0.1 * fps) & (motion * fps < 0.15)
    key = motion.masked_fill(~stable, torch.inf).argmin(1)
    active = sliding & stable.any(1) & ((first - begin)[:, 0] >= 0.3 * fps)
    # Ramp into the constraint before the object leaves the table, then
    # release the hand smoothly to the original pose for fine manipulation.
    fade_in = _smooth((t - begin) / (first - 0.1 * fps - begin).clamp_min(1))
    return active, key, fade_in * (t < last) * held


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


def _accept(base, after, valid, q, trial, *, clear_table=False):
    old, old_pen, old_gap, old_slip, old_grip = base
    loss, pen, gap, slip, grip = after
    if clear_table:
        # A few millimetres of travel may be necessary to get out of
        # the slab. Require a smaller total error and a clear reduction
        # in peak overlap, without trading away opposition or jerk.
        improvement = old_gap.amax(1) - gap.amax(1)
        ok = (loss < old) & (improvement > 0.003)
        ok &= slip <= old_slip + improvement.clamp_max(0.004)
    else:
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
    return ok & _motion_safe(q[..., 7:], trial[..., 7:], valid, check_peak=True, peak_rtol=2e-6 if clear_table else 0.0)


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
    recovery=None,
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
    if recovery is not None:
        t = torch.arange(T, device=q.device)[None]
        first, last, _ = _single_lift(support, valid, held, fps)
        compact, striking = recovery.unbind(1)
        onset = t.masked_fill(gain <= 0.1, T).amin(1, True)
        end = t.masked_fill(gain <= 0.1, -1).amax(1, True)

        def slipping(interval):
            count = interval.sum(1).clamp_min(1)
            motion = torch.nn.functional.pad(speed, (1, 0))
            return ((pinch * interval).sum(1) > 0.008 * count) & ((motion * interval).sum(1) * fps > 0.18 * count)

        lift = compact & slipping((t >= first) & (t < first + 0.45 * fps))
        tool = striking & (onset[:, 0] > fps) & (base[2][:, : max(1, round(0.3 * fps))].amax(1) > 0.01)
        tool &= support[:, min(T - 1, round(0.43 * fps))] > 0.045
        tool &= thumb.any(1) & digits.any(1)
        lift &= thumb.any(1) & digits.any(1)
        lost = tool & slipping(gain > 0.1)
        output, depth, keep = q, base[1], torch.zeros_like(lift)

        def smooth(x, j, acc=0.3):
            return TemporalFilter(valid, q.dtype, fps, acc, velocity=0, jerk=j).apply(x)

        def carry(key, blend, torso, weight, jerk, clean):
            mask = rig.tensor([[n.startswith(prefix) for n in names] for prefix in ("l_", "r_")]).bool()[side]
            mask = mask.repeat_interleave(T, 0)
            offset = _support_offset(c, R.index_select(1, solver.links), pose, key, guards, mask, tracks, floor, T)
            trial = _fit_wrist(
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
                temporal=TemporalFilter(valid, q.dtype, fps, 0.3, velocity=0, jerk=jerk),
                polish=TemporalFilter(valid, q.dtype, fps, 0, velocity=0, jerk=0.08),
                offset=offset,
                weight=weight,
                torso=torso,
                cuda_graphs=cuda_graphs,
            )
            blend = blend.to(q) * valid
            joints = q[..., 7:]
            active = (trial.view_as(q)[..., 7:] != joints).any(1, True) & (blend > 0)[..., None]
            y = q.clone()
            y[..., 7:] = joints.lerp(smooth(trial[:, 7:], 1.0), blend[..., None]).clamp(rig.lower, rig.upper)
            seat = blend * _smooth((support - 0.012) / 0.06)
            _seat(solver, y.flatten(0, 1), pose, obj, guards, hand, side, seat, valid, fps, sustained=True)
            z = smooth(y[..., 7:], clean, 0.2)
            correction = y[..., 7:].lerp(z, (blend * 4).clamp_max(1)[..., None])
            y[..., 7:] = torch.where(active, correction.clamp(rig.lower, rig.upper), joints)
            return y

        if lift.any():
            # The last free pose is still held but already aligned with the
            # support. Transport that grip back through the fast ascent.
            margin = max(2, round(0.43 * fps))
            blend = _smooth(torch.minimum(t - first + margin + 1, last - t) / margin)
            key = last.flatten().clamp_min(0)
            candidate = carry(key, blend, 0.35, 0.08, 10.0, 2.0)
            after, _ = evaluate(candidate)
            take = lift & _accept(base, after, valid, q, candidate)
            output = torch.where(take[:, None, None], candidate, output)
            depth = torch.where(take[:, None], after[1], depth)
            keep |= take

        if compact.any():
            departure = t.masked_fill((support <= 0.01) | ~valid, T).amin(1, True)
            active, key, ramp = _lift_frame(held, departure, last, speed, fps)
            active &= compact & ~keep

            # Try the quietest frame first. The shorter transport gives
            # the arm room near the face. For an awkward wrist rotation,
            # try the edges of the pre-lift grasp with softer angular IK.
            def before(seconds):
                return (departure[:, 0] - round(seconds * fps)).clamp_min(0)

            # Reference, duration, release time, torso mobility, rotation weight, jerk penalty.
            for ref, duration, fade, torso, weight, jerk in (
                (key, 1.03, 0.6, 0.15, 0.04, 20.0),
                (before(0.20), 0.77, 0.47, 0.5, 0.03, 18.0),
                (before(1 / 6), 1.03, 0.6, 0.0, 0.02, 20.0),
                (before(1 / 3), 1.03, 0.6, 0.5, 0.02, 20.0),
            ):
                if not active.any():
                    break
                end = torch.minimum(departure + round(duration * fps), last)
                blend = ramp * _smooth((end - t) / max(1, round(fade * fps)))
                candidate = carry(ref, blend, torso, weight, jerk, 6.0)
                after, _ = evaluate(candidate)
                take = active & (ramp.gather(1, ref[:, None])[:, 0] > 0) & _accept(base, after, valid, q, candidate)
                output = torch.where(take[:, None, None], candidate, output)
                depth = torch.where(take[:, None], after[1], depth)
                active &= ~take
                keep |= take

        if tool.any():
            # Establish a grip after lift-off, then fade before the strokes.
            key = torch.full_like(side, round(0.43 * fps)).clamp_max(T - 1)
            blend = _smooth((round(1.43 * fps) - t) / max(2, round(0.93 * fps)))
            pickup = carry(key, blend, 0.0, 0.03, 22.0, 3.0)
            if lost.any():
                early = _smooth((round(1.33 * fps) - t) / max(2, round(fps)))
                pre = carry(torch.full_like(side, round(0.4 * fps)), early, 0.0, 0.03, 22.0, 3.0)
                pickup = torch.where(lost[:, None, None], pre, pickup)
            idle = _smooth((end + round(0.83 * fps) - t) / max(2, round(0.8 * fps))).to(q)
            pickup = _clear_idle_hand(solver, names, guards, pickup, valid, tracks, side, fps, idle)
            near = _smooth((round(0.27 * fps) - t) / max(2, round(0.2 * fps))).to(q)
            pickup = _clear_idle_hand(solver, names, guards, pickup, valid, tracks, 1 - side, fps, near)
            upper = rig.moves[rig.index([rig.names.index(w) for w in ("l_wrist", "r_wrist")])].sum(0) > 0
            upper |= rig.tensor([n.startswith(("l_", "r_")) for n in rig.joints]).bool()
            fade = _smooth((round(1.33 * fps) - t) / max(2, round(0.4 * fps))).to(q)
            joints = pickup[..., 7:]
            clean = smooth(joints, 0.5).clamp(rig.lower, rig.upper)
            if lost.any():
                clean = torch.where(lost[:, None, None], smooth(joints, 12.0).clamp(rig.lower, rig.upper), clean)
            pickup[..., 7:] = torch.where(upper, joints.lerp(clean, fade[..., None]), q[..., 7:])
            trial = pickup
            if lost.any():
                # A high stroke can saturate the shoulder. Share the reach
                # with the spine and damp rotation more than translation.
                margin = max(2, round(0.6 * fps))
                edge = torch.minimum(t - onset - round(0.13 * fps), end + round(0.1 * fps) - t)
                stroke = _smooth(1 + edge / margin).to(q) * valid
                ref = (onset.flatten() - round(0.17 * fps)).clamp(0, T - 1)
                arc = carry(ref, stroke, 1.0, 0.03, 75.0, 34.0)
                arc = _clear_idle_hand(solver, names, guards, arc, valid, tracks, side, fps, idle)
                fade_out = _smooth((end + round(0.93 * fps) - t) / max(2, round(0.5 * fps))).to(q)
                joints = arc[..., 7:]
                clean = smooth(joints, 2.0).clamp(rig.lower, rig.upper)
                arc[..., 7:] = torch.where(upper, joints.lerp(clean, fade_out[..., None]), q[..., 7:])
                # Restore only the low-frequency contact correction. A full
                # projection onto changing witnesses introduces wrist jerk.
                seated = arc.clone()
                _seat(solver, seated.flatten(0, 1), pose, obj, guards, hand, side, stroke, valid, fps, sustained=True)
                correction = smooth(seated[..., 7:] - arc[..., 7:], 18.0, 1.0)
                arc[..., 7:] = (arc[..., 7:] + 0.4 * correction).clamp(rig.lower, rig.upper)
                join = _smooth((onset - round(0.47 * fps) - t) / max(2, round(0.33 * fps))).to(q)
                arc[..., 7:] = torch.where(upper, arc[..., 7:].lerp(pickup[..., 7:], join[..., None]), q[..., 7:])
                trial = torch.where(lost[:, None, None], arc, trial)

            trial = torch.where(valid[..., None], trial, q)
            after, _ = evaluate(trial)
            take = tool & _accept(base, after, valid, q, trial, clear_table=True)
            output = torch.where(take[:, None, None], trial, output)
            depth = torch.where(take[:, None], after[1], depth)
            keep |= take
        return output, depth, keep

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
    recovery=None,
):
    """Fit only verified single-hand striking episodes and keep unchanged lanes exact."""
    _, side, gain, held = stroke
    enabled = gain.amax(1) > 0 if recovery is None else recovery.any(1)
    lanes = enabled.nonzero().flatten()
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
        recovery=take(recovery) if recovery is not None else None,
    )
    count = len(lanes)
    out = torch.where(keep[:, None, None], trial, take(q))
    checked_new = torch.where(keep[:, None], depth, take(checked))
    return q.index_copy(0, lanes, out[:count]), checked.index_copy(0, lanes, checked_new[:count])


def recover(mapping, result, tracks, q, checked, support, tool, fps, floor, self_collision, cuda_graphs):
    """Revisit fast one-handed lifts only when an independent support is present."""
    from eden.extensions.retargeting.surface.swing import _holding_hand

    moving = [o for o in tracks.values() if not o.fixed]
    rig = mapping.solver.rig
    valid = result.valid
    if (
        len(moving) != 1
        or moving[0].hand_frame is None
        or moving[0].anchors is None
        or not any(o.tabletop is not None for o in tracks.values())
        or not rig.floating
        or valid.shape[1] < max(fps, 4)
        or not all(w in rig.names for w in ("l_wrist", "r_wrist"))
    ):
        return q, checked
    obj = moving[0]
    spans = obj.field.surface_spans()
    width = spans.amax(-1)
    compact = (width < 0.14) & (width < 1.5 * spans.amin(-1))
    gain = tool[0][2] if tool is not None else torch.zeros_like(support)
    if not (compact | (gain.amax(1) > 0)).any():
        return q, checked
    _, mass = _holding_hand(mapping.solver, obj)
    side = (mass * valid[..., None]).sum(1).argmax(1)
    on = mass.gather(2, side[:, None, None].expand(*valid.shape, 1)).squeeze(-1)
    held = valid & (on > 40) & (mass.sum(-1) < 1.5 * on)
    _, _, single = _single_lift(support, valid, held, fps)
    # For a tool already grasped at the clip boundary require continuous
    # evidence on the same hand up to and beyond the last stroke.
    striking = (gain.amax(1) > 0) & (held | ~valid).all(1) & (support[:, 0] < 0.005)
    eligible = ~(result.failed | result.pair_overflow).any(1)
    modes = torch.stack((compact & single, striking), 1) & eligible[:, None]
    return stabilize(
        mapping.solver,
        mapping.link_names,
        torch.cat((mapping.solver.collision_offsets, mapping.check_offsets), 1),
        q,
        checked,
        valid,
        tracks,
        result.object_poses,
        fps,
        floor,
        self_collision,
        support,
        (None, side, gain, held),
        cuda_graphs=cuda_graphs,
        recovery=modes,
    )


def _clear_idle_hand(solver, names, guards, q, valid, tracks, side, fps, taper):
    """Lift the idle hand clear of a thin table before reaching across its edge."""
    from eden.extensions.retargeting.surface.priority import _support

    rig = solver.rig
    B, T = valid.shape
    wrists = rig.index([rig.names.index(w) for w in ("l_wrist", "r_wrist")])
    other = (1 - side).repeat_interleave(T)
    rows = torch.arange(B * T, device=q.device)
    mask = rig.tensor([[n.startswith(prefix) for n in names] for prefix in ("l_", "r_")]).bool()[other]
    arm = rig.moves[wrists].sum(0) == 1
    smooth = TemporalFilter(valid, q.dtype, fps, 1.0, velocity=0, jerk=28.0)
    x = q.clone()
    for track in tracks.values():
        if track.tabletop is None:
            continue
        origin, up, _ = (v.flatten(0, 1) for v in track.tabletop)
        for _ in range(3):
            flat = x.flatten(0, 1)
            p, R = rig.fk(flat, fused=True)
            rot = R.index_select(1, solver.links)
            c = p.index_select(1, solver.links) + mv(rot, solver.center)
            gap = ((c - origin[:, None]) * up[:, None]).sum(-1) + _support(guards, mv(rot.mT, up[:, None].expand_as(c)))
            low, link = gap.masked_fill(~mask, torch.inf).min(1)
            target = c[rows, link]
            jv, _ = rig.jacobian(flat, p, R, wrists, target[:, None].expand(-1, 2, 3))
            J = jv[rows, other, :, 6:] * arm
            height = (0.004 - low).clamp(0, 0.11)
            step, info = torch.linalg.solve_ex(J @ J.mT + 0.005 * rig.eye, (height[:, None] * up)[..., None])
            change = mv(J.mT, step.squeeze(-1)).masked_fill((info != 0)[:, None], 0)
            delta = smooth.apply(change) * taper[..., None]
            x[..., 7:] = (x[..., 7:] + delta.clamp(-0.20, 0.20)).clamp(rig.lower, rig.upper)
    return torch.where(valid[..., None], x, q)
