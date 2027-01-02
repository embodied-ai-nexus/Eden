"""Whole-body correction of residual contacts on a prescribed object trajectory."""

from __future__ import annotations

from dataclasses import replace

import torch

from eden.extensions.retargeting.surface.adjust import _safe, project
from eden.extensions.retargeting.surface.constraints import _motion_guard, _motion_safe, link_confidence
from eden.extensions.retargeting.surface.priority import _clearance, _travel, _witnesses
from eden.extensions.retargeting.surface.rig import mv
from eden.extensions.retargeting.surface.solver import _solve
from eden.extensions.retargeting.surface.temporal import TemporalFilter, contact_centers, contact_mask
from eden.utils.geom import quat_to_R, skew


def _locks(offset, rotation, witness, normal, depth, confidence, valid, demo):
    """Attach one link-local point to the object from acquisition to release."""
    # Start close to a demonstrated contact. Follow a separating link through
    # a small gap, but clear the latch on source release or a padded frame.
    active = contact_mask((depth >= -0.006) & (confidence > 0.15), (depth >= -0.022) & (confidence > 0), valid)
    t = torch.arange(valid.shape[1], device=valid.device)[None, :, None]
    start = active & ~torch.nn.functional.pad(active[:, :-1], (0, 0, 1, 0))
    first = torch.where(start, t, 0).cummax(1).values

    def onset(points):
        return points.gather(1, first[..., None].expand_as(points))

    locked = onset(witness)
    location = offset + mv(rotation, locked)
    # Project the initial contact onto the prop and keep it there even if
    # the nearest collision vertex changes during finger rotation.
    anchor = onset(location + normal * depth.clamp(-0.006, 0.005)[..., None])
    strength = active.to(offset) * confidence
    if demo is not None:
        # A rolling or intentionally sliding demonstration should not be
        # pulled back to its first contact after travelling across the prop.
        slide = (demo - onset(demo)).norm(dim=-1)
        strength = strength * ((0.035 - slide) / 0.025).clamp(0, 1)
    return locked, project(anchor - location, 0.012), strength


def _settle_target(offset, rotation, witness, normal, depth, confidence, valid, fps, demo):
    """Move a material point toward its local mean, without bridging a release.

    Each side of the time window uses the *current* link-local witness. Averaging
    the nearest vertices directly would turn a change in witness into slip.
    """
    active = (confidence > 0) & (depth >= -0.020) & valid[..., None]
    interval = depth.masked_fill(~active, -torch.inf)
    # Apply the same weighted projection to position, rotation and human
    # motion. The mean rotation is only used as a linear map on the witness.
    parts = [offset, rotation.flatten(-2)]
    if demo is not None:
        parts.append(demo)
    state = torch.cat(parts, -1)
    mean, weight = contact_centers(state, interval, valid, fps)
    delta = mean - state
    shift = delta[..., :3] + mv(delta[..., 3:12].view_as(rotation), witness)
    if demo is not None:
        # A large deliberate change of grip should not be cancelled.
        weight = weight * ((0.040 - delta[..., 12:].norm(dim=-1)) / 0.030).clamp(0, 1)
    # Use tangential freedom to reduce drift. The normal rows of the IK
    # solve own collision recovery and clearance at the contact.
    tangent = shift - (shift * normal).sum(-1, True) * normal
    return project(tangent, 0.018), weight * confidence.sqrt()


def _joint_step(rig, q, p, R, links, points, normal, depth, held, target, feet, *, lever=None, settle=False):
    """One linearization with two six-axis foot locks and a fixed pelvis orientation."""
    linear, angular = rig.jacobian(q, p, R, links, points)
    # Translations are in metres. All articulation variables are in radians.
    # Solve for horizontal root motion only. A change in height can move the
    # feet off the ground when a knee reaches its extension limit.
    linear[..., 2:6] = 0
    row = (normal.unsqueeze(-2) @ linear).squeeze(-2)
    if lever is not None or settle:
        # The normal is evaluated at the deepest point. The no-slip rows
        # act at the original grasp point, which has a different moment arm.
        if lever is not None:
            linear = linear - skew(lever) @ angular
        free = 1 - rig.moves[links[feet]].amax(0)
        linear = linear[..., 6:] * free
        row = row[..., 6:] * free
        push = (depth + 0.0006).clamp(0, 0.032)
        strength = ((depth + 0.002) * 400).clamp(0, 6)
        if settle:
            push = (depth + 0.0002).clamp(0, 0.025)
            strength = ((depth + 0.004) * 600).clamp(0, 8)
        A = torch.cat(((linear * held[..., None, None]).flatten(1, 2), row * strength[..., None]), 1)
        b = torch.cat(((target * held[..., None]).flatten(1), push * strength), 1)
        gram = A.mT @ A
        gram.diagonal(dim1=-2, dim2=-1).add_(0.008 if settle else 0.024)
        delta, info = _solve(gram, mv(A.mT, b), True)
        ok = (info == 0) & delta.isfinite().all(1)
        step = torch.nn.functional.pad(torch.where(ok[:, None], delta, 0.0) * free, (6, 0))
        return step, row
    angular = angular[:, feet].clone()
    angular[..., :6] = 0
    push = (depth + 0.001).clamp(0, 0.020)
    strength = ((depth + 0.002) * 300).clamp(0, 4)
    # Constrain the normal component even for nearby, inactive surfaces.
    A = torch.cat(
        (
            (linear * held[..., None, None]).flatten(1, 2),
            row * strength[..., None],
            10 * linear[:, feet].flatten(1, 2),
            1.5 * angular.flatten(1, 2),
        ),
        1,
    )
    b = torch.cat(((target * held[..., None]).flatten(1), push * strength, q.new_zeros(len(q), 12)), 1)
    gram = A.mT @ A
    diagonal = gram.diagonal(dim1=-2, dim2=-1)
    diagonal.add_(0.006)
    diagonal[:, :6] += 0.7
    delta, info = _solve(gram, mv(A.mT, b), True)
    ok = (info == 0) & delta.isfinite().all(1)
    return torch.where(ok[:, None], delta, 0.0), None


def _residual_push(rig, joints, proposal, depth, row):
    """Push out the deepest remaining point after smoothing and joint clipping."""
    applied = (joints + proposal).clamp(rig.lower, rig.upper) - joints
    predicted = depth - (row @ applied.flatten(0, 1).unsqueeze(-1)).squeeze(-1)
    low, index = predicted.max(1)
    direction = row[torch.arange(len(row), device=row.device), index]
    # Suppress saturated axes before normalizing the damped correction.
    q = joints.flatten(0, 1)
    room = torch.where(direction > 0, rig.upper - q, q - rig.lower)
    direction *= (room * 35).clamp(0, 1)
    distance = (low - 0.001).clamp(0, 0.014)
    gain = distance / (direction.square().sum(-1) + 0.003)
    return (direction * gain[:, None]).view_as(proposal)


def _step_limit(valid, budget, change):
    # Guards outside the narrow band have infinite clearance. Entering
    # the field must not introduce an inf/inf into the time envelope.
    limit = (budget.clamp_min(0) / change.clamp_min(1e-8)).clamp_max(1)
    return torch.where((change > 1e-7) & budget.isfinite(), limit, 1).amin(-1).view_as(valid)


def _refine(
    mapping,
    result,
    tracks,
    fps,
    floor,
    self_collision,
    *,
    persistent=False,
    approach=False,
    cuda_graphs=False,
    stroke_gain=None,
):
    solver, rig = mapping.solver, mapping.rig
    valid = result.valid
    T = valid.shape[1]
    moving = [name for name, obj in tracks.items() if not obj.fixed]
    names = mapping.link_names
    soles = ("left_ankle_roll_link", "right_ankle_roll_link")
    if (
        T < 4
        or not rig.floating
        or len(moving) != 1
        or result.checked_depth_m is None
        or not all(name in names for name in soles)
    ):
        return None
    key = moving[0]
    obj = tracks[key]
    if obj.field is None or obj.anchors is None:
        return None
    # Canonicalize keys for graph reuse across differently named props.
    # The state still carries each lane's poses, grids and correspondence weights.
    feet = rig.index([names.index(n) for n in soles])
    hand = rig.tensor([float(n.startswith(("l_", "r_"))) for n in names])
    confidence = (link_confidence(obj.anchors, solver.k, len(solver.links)) / 5).clamp_max(1) * hand
    canonical = {i: replace(x, anchors=None, hand_frame=None) for i, x in enumerate(tracks.values())}
    transforms = {i: result.object_poses[k].flatten(0, 1) for i, k in enumerate(tracks)}
    demo = obj.hand_frame[0] if obj.hand_frame is not None else None
    filters = (
        TemporalFilter(valid, result.qpos.dtype, fps, 2.0, velocity=0.1, jerk=40.0),
        TemporalFilter(valid, result.qpos.dtype, fps, 0, velocity=0, jerk=0.5),
        TemporalFilter(valid, result.qpos.dtype, fps, 0.5, velocity=0.1, jerk=6.0),
    )
    state = {
        "solver": solver,
        "guards": torch.cat((solver.collision_offsets, mapping.check_offsets), 1),
        "feet": feet,
        "confidence": confidence,
        "demo": demo,
        "q": result.qpos.clone(),
        "checked": result.checked_depth_m.clone(),
        "valid": valid,
        "eligible": valid[:, 3:].any(1) & ~(result.failed | result.pair_overflow).any(1),
        "tracks": canonical,
        "transforms": transforms,
        "fps": fps,
        "floor": floor,
        "self_collision": self_collision,
        # inv_ex produces column-major matrices. Replay uses contiguous
        # slots, so store each transpose to keep the eager GEMM layout.
        "filters": tuple(f.matrix.mT for f in filters),
        "persistent": persistent,
    }
    # Preserve the input of the downstream grasp solvers. A tiny change in
    # the seed can select a different pickup or a different closure frame.
    settle_mask = state["eligible"]
    if stroke_gain is not None:
        settle_mask = settle_mask & ~(stroke_gain > 0).any(1)
    if approach and demo is not None:
        from eden.extensions.retargeting.surface.approach import _compact, refine_approach

        compact = _compact(obj.field)
        settle_mask = settle_mask & ~compact
    state["settle_mask"] = settle_mask
    if cuda_graphs and result.qpos.is_cuda and result.qpos.dtype == torch.float32:
        from eden.extensions.retargeting.surface.replay import run

        run(_program, state, [(0, 1)], outputs=("q", "checked"))
    else:
        _program(**state)(0)
    if approach and demo is not None:
        state.pop("settle_mask")
        refine_approach(state, names, cuda_graphs=cuda_graphs, compact=compact)
    return state


def _program(*, q, checked, persistent, settle_mask, **kwargs):
    def advance(_):
        pose, depth = _step(q, checked, recover=False, **kwargs)
        if persistent:
            pose, depth = _step(pose, depth, recover=True, **kwargs)
            pose, depth = _step(pose, depth, recover=True, settle=True, **{**kwargs, "eligible": settle_mask})
        q.copy_(pose)
        checked.copy_(depth)

    return advance


def _step(
    base,
    checked,
    *,
    solver,
    guards,
    feet,
    confidence,
    demo,
    valid,
    eligible,
    tracks,
    transforms,
    fps,
    floor,
    self_collision,
    filters,
    recover,
    settle=False,
):
    rig = solver.rig
    links = solver.links
    B, T = valid.shape
    key = next(i for i, x in tracks.items() if not x.fixed)
    obj = tracks[key]
    poses = transforms
    pose = poses[key]
    Q = quat_to_R(pose[:, 3:])
    smooth, polish, taper = (m.mT for m in filters)
    rows = torch.arange(len(links), device=valid.device)
    q = base.flatten(0, 1)

    def measure(x, *, depth_only=False, trial_lanes=None):
        p, R = rig.fk(x, fused=True)
        rot = R.index_select(1, links)
        c = p.index_select(1, links) + mv(rot, solver.center)
        depth, index, n = _witnesses(
            c,
            rot,
            guards,
            pose,
            obj.field,
            depth_only=depth_only,
            trial_lanes=trial_lanes,
        )
        gap = _clearance(
            solver,
            c,
            rot,
            guards,
            tracks,
            poses,
            floor,
            self_collision,
            trial_lanes=trial_lanes,
        )
        return p, R, c, rot, depth, index, n, gap

    p, R, c, rot, depth, index, normal, gap = measure(q)
    witness = guards[rows, index]
    point = c + mv(rot, witness)
    active = (confidence > 0) & (depth >= -0.020) & valid.flatten()[:, None]

    def local(x, r):
        return ((x - pose[:, None, :3]) @ Q).view(B, T, -1, 3), (Q.mT[:, None] @ r).view(B, T, -1, 3, 3)

    offset, rotation = local(c, rot)
    lever = None
    if settle:
        correction, grip = _settle_target(
            offset,
            rotation,
            witness.view_as(offset),
            normal.view_as(offset),
            depth.view(B, T, -1),
            confidence.view(B, T, -1),
            valid,
            fps,
            demo,
        )
        # Close small gaps gently while keeping normal recovery dominant
        # for embedded fingers. Confidence vanishes on release.
        gap_pull = (-depth.view(B, T, -1) - 0.003).clamp(0, 0.004)
        target = (correction - normal.view_as(offset) * (0.8 * gap_pull[..., None])).flatten(0, 1) @ Q.mT
        held = grip.flatten(0, 1)
    elif recover:
        locked, error, grip = _locks(
            offset,
            rotation,
            witness.view_as(offset),
            normal.view_as(offset),
            depth.view(B, T, -1),
            confidence.view(B, T, -1),
            valid,
            demo,
        )
        lever = mv(rot, locked.flatten(0, 1) - witness)
        target = error.flatten(0, 1) @ Q.mT
        held = grip.flatten(0, 1) * 1.25
        # Follow local changes in the demonstrated hold while tracking its
        # material anchor. Keep the onset objective in the acceptance check.
        grasp = depth.masked_fill(~active, -torch.inf).view(B, T, -1)
        mean, _ = contact_centers(offset, grasp, valid, fps)
        target = 0.35 * target + 0.65 * project((mean - offset).flatten(0, 1) @ Q.mT, 0.010)
    else:
        grasp = depth.masked_fill(~active, -torch.inf).view(B, T, -1)
        mean, weight = contact_centers(offset, grasp, valid, fps)
        target = project((mean - offset).flatten(0, 1) @ Q.mT, 0.006)
        held = weight.flatten(0, 1) * confidence
    step, row = _joint_step(
        rig, q, p, R, links, point, normal @ Q.mT, depth, held, target, feet, lever=lever, settle=settle
    )
    step = step.view(B, T, -1)
    step[..., :3] = project(step[..., :3], 0.005)
    if settle:
        # Preserve the coordinated direction of the torso and hand solve.
        step *= (0.035 / step.abs().amax(-1, True).clamp_min(1e-7)).clamp_max(1)
    else:
        step[..., 6:].clamp_(-0.045, 0.045)
    # Bias the displacement toward trapped poses before temporal filtering.
    # On a clip with severe contact, retain a smaller background grip term.
    peak = depth.amax(1).view(B, T, 1).clamp_min(0).masked_fill(~valid[..., None], 0)
    severe = peak.amax(1, True) > 0.008
    bias = 0.35 + 0.65 * ((peak - 0.004) * 250).clamp(0, 1)
    if settle:
        step *= 1 + ((peak - 0.004) * 120).clamp(0, 1.5)
    else:
        step *= (1 + (peak * 150).clamp(0, 3)) * torch.where(severe, bias, 1)
    step = smooth @ step
    joints = base[..., 7:]
    # Reserve the leg joints for compensating horizontal pelvis travel.
    arm = 1 - rig.moves[links[feet]].amax(0)
    damping = polish @ joints - joints
    if settle:
        step *= 0.70
        proposal = step[..., 6:]
        proposal += 1.8 * damping.clamp(-0.007, 0.007) * arm
        proposal += 0.30 * (smooth @ _residual_push(rig, joints, proposal, depth, row))
    else:
        step *= 0.40 if recover else 0.5
        step[..., 6:] += (1.18 if recover else 0.65) * damping.clamp(-0.007, 0.007) * arm
    before = peak.squeeze(-1)
    pairs = active.view(B, T, -1)
    pairs = pairs[:, 1:] & pairs[:, :-1]
    old_speed = _travel(offset, rotation, witness.view(B, T, -1, 3)).norm(dim=-1).masked_fill(~pairs, 0)
    prior = old_speed.sum((1, 2))
    eligible = eligible & ((prior > 0) | severe.flatten())
    if recover:
        eligible &= severe.flatten() | (grip > 0).any((1, 2))
    # Estimate a safe fraction per frame, then limit its slope near constraints.
    seed = base.clone()
    seed[..., :3] += step[..., :3]
    seed[..., 7:] = (joints + step[..., 6:]).clamp(rig.lower, rig.upper)
    _, _, pc, _, pd, _, _, pg = measure(seed.flatten(0, 1), depth_only=True, trial_lanes=eligible)

    radius = _step_limit(valid, gap.clamp_min(0) + 0.00018, gap - pg) if gap.shape[1] else q.new_ones(B, T)
    radius = torch.minimum(
        radius, _step_limit(valid, (depth + 0.0065).masked_fill(~(active & (depth >= -0.005)), torch.inf), depth - pd)
    )
    radius = torch.minimum(
        radius, _step_limit(valid, torch.full_like(depth[:, :2], 0.0006), (pc[:, feet] - c[:, feet]).norm(dim=-1))
    )
    limit = before.amax(1, True).expand_as(before)
    for threshold in (0.005, 0.010, 0.020) if recover else (0.005, 0.010):
        limit = torch.where(before <= threshold, limit.clamp_max(threshold), limit)
    radius = torch.minimum(radius, _step_limit(valid, limit.reshape(-1, 1) - depth - 0.0001, pd - depth))
    radius = radius.masked_fill(~valid, 1)
    t = torch.arange(T, device=q.device, dtype=q.dtype)
    # Every tight frame limits its neighbours too. Use a quadratic taper in
    # seconds, then remeasure the assembled trajectory before acceptance.
    rate = (0.004 if settle else 0.03) * (30.0 / fps) ** 2
    envelope = (radius[:, :, None] + (t - t[:, None]).square() * rate).amin(1)
    envelope = (taper @ envelope[..., None]).squeeze(-1).clamp(0, 1)
    if recover:
        # A convolution alone can overshoot at an isolated tight frame.
        envelope = torch.minimum(envelope, radius)
    step *= envelope[..., None]
    step[..., :3] = project(step[..., :3], 0.005)
    best = base
    for scale in (1.0, 0.45, 0.16) if settle else (1.0, 0.45, 0.18):
        trial = base.clone()
        trial[..., :3] += scale * step[..., :3]
        trial[..., 7:] = (joints + scale * step[..., 6:]).clamp(rig.lower, rig.upper)
        trial = torch.where(valid[..., None], trial, base)
        _, _, tc, tr, td, ti, _, tg = measure(trial.flatten(0, 1), trial_lanes=eligible)
        after = td.amax(1).clamp_min(0).view(B, T).masked_fill(~valid, 0)
        # Evaluate the same material points and their new nearest neighbours.
        to, rt = local(tc, tr)
        speed = _travel(to, rt, witness.view(B, T, -1, 3)).norm(dim=-1).masked_fill(~pairs, 0)
        nearest = _travel(to, rt, guards[rows, ti].view(B, T, -1, 3)).norm(dim=-1).masked_fill(~pairs, 0)
        travel = torch.maximum(speed.sum((1, 2)), nearest.sum((1, 2)))
        foot = (tc[:, feet] - c[:, feet]).norm(dim=-1)
        unsafe = (tg < gap.clamp_max(0) - (0.00023 if recover else 0.00025)).any(-1) | (foot > 0.00075).any(-1)
        lost = active & (depth >= -0.005) & (td < -0.007)
        safe = ~(((unsafe | lost.any(-1)).view(B, T)) & valid).any(1)
        motion = _motion_safe(joints, trial[..., 7:], valid, step_slack=0.0008, check_peak=True)
        better = (travel < 0.999 * prior) | (after.square().sum(1) < 0.999 * before.square().sum(1))
        take = eligible & motion & safe & _safe(before, after) & (travel <= prior) & better
        if recover:
            take &= (after > 0.020).sum(1) <= (before > 0.020).sum(1)
        if settle:
            change = to - offset + mv(rt - rotation, witness.view_as(offset))
            cost = (change.square().sum(-1) - 2 * (change * correction).sum(-1)) * grip
            take &= (cost.sum((1, 2)) <= 0) | ((after > 0.010).sum(1) < (before > 0.010).sum(1))
        elif recover:
            # Keep the onset witness attached in object space after solving.
            displacement = to - offset + mv(rt - rotation, locked)
            anchor_cost = (error - displacement).square().sum(-1)
            take &= (anchor_cost * grip).sum((1, 2)) <= (error.square().sum(-1) * grip).sum((1, 2)) + 1e-10
        best = torch.where(take[:, None, None], trial, best)
        checked = torch.where(take[:, None], after, checked)
        eligible &= ~take
    return best, checked


def refine_contacts(
    mapping,
    result,
    tracks,
    goal,
    fps,
    floor,
    self_collision,
    *,
    persistent=False,
    approach=False,
    cuda_graphs=False,
    tool=None,
    support=None,
    arm_targets=None,
    before_balance=None,
):
    """Accept or reject each corrected clip as a unit, leaving props unchanged."""
    state = _refine(
        mapping,
        result,
        tracks,
        fps,
        floor,
        self_collision,
        persistent=persistent,
        approach=approach,
        cuda_graphs=cuda_graphs,
        stroke_gain=tool[0][2] if tool is not None else None,
    )
    q, checked = (result.qpos, result.checked_depth_m) if state is None else (state["q"], state["checked"])
    if tool is not None and checked is not None:
        from eden.extensions.retargeting.surface.tool_grasp import stabilize

        stroke, support = tool
        arm, side, gain, held = stroke
        eligible = ~(result.failed | result.pair_overflow).any(1)
        q, checked = stabilize(
            mapping.solver,
            mapping.link_names,
            torch.cat((mapping.solver.collision_offsets, mapping.check_offsets), 1),
            q,
            checked,
            result.valid,
            tracks,
            result.object_poses,
            fps,
            floor,
            self_collision,
            support,
            (arm, side, gain * eligible[:, None], held),
            cuda_graphs=cuda_graphs,
        )
    if persistent and approach and support is not None and checked is not None:
        from eden.extensions.retargeting.surface.tool_grasp import recover

        q, checked = recover(
            mapping, result, tracks, q, checked, support, tool, fps, floor, self_collision, cuda_graphs
        )
    if q is result.qpos:
        return result
    if persistent and approach and state is not None:
        digits = mapping.rig.tensor(
            [
                [
                    name.startswith(tuple(prefix + finger for finger in ("thumb", "index", "middle", "ring", "pinky")))
                    for name in mapping.link_names
                ]
                for prefix in ("l_", "r_")
            ]
        ).bool()
        state.update(q=q, checked=checked, digits=digits)
        state.pop("settle_mask", None)
        state.pop("persistent")
        if cuda_graphs and q.is_cuda and q.dtype == torch.float32:
            from eden.extensions.retargeting.surface.replay import run

            run(_project_contacts, state, [(0, 1)], outputs=("q", "checked"))
        else:
            _project_contacts(**state)(0)
        q, checked = state["q"], state["checked"]
    poses = {k: x.flatten(0, 1) for k, x in result.object_poses.items()}

    def evaluate(q, checked):
        return mapping.solver._evaluate(
            q.flatten(0, 1),
            goal,
            tracks,
            poses,
            result.valid,
            result.failed,
            result.pair_overflow,
            checked,
            result.repaired,
        )

    if arm_targets is not None:
        from eden.extensions.retargeting.surface.arm_tracking import follow

        clips, wrists = arm_targets
        q = follow(mapping, replace(result, qpos=q), clips, tracks, wrists, fps, floor, cuda_graphs)
        if persistent and approach and state is not None and mapping.wrist_branches is not None:
            from eden.extensions.retargeting.surface.balance import balance
            from eden.extensions.retargeting.surface.wrap import recover_wrap

            if before_balance is not None:
                # Retry ranking must see the same trajectory even if the
                # posture projection changes jerk or a contact threshold.
                before_balance(evaluate(q, checked.clone()))
            q, checked = balance(mapping, clips, state, q, cuda_graphs)
            q, checked = recover_wrap(mapping, state, q, checked)
    return evaluate(q, checked)


def _sliding_contacts(pairs, travel, fps):
    """Find sustained sliding, ignoring isolated impacts and broken contact."""
    # A spike at pickup or release cannot establish sliding by itself.
    moving = pairs & (travel * fps > 0.020)
    sustained = moving[:, 1:] & moving[:, :-1]
    # Count time, so several links moving in one frame still count once.
    return sustained.any(-1).sum(1) >= max(2, round(0.15 * fps))


def _median_improved(worst, contacts, typical):
    """Compare the lower median with a known threshold without selecting it again."""
    # For even counts, exactly half below the threshold is sufficient.
    # Exclude NaNs just as nanmedian does, and reject empty samples.
    samples = contacts & ~worst.isnan()
    below = (samples & (worst < typical[:, None, None])).sum((1, 2))
    return (below > 0) & (2 * below >= samples.sum((1, 2)))


def _sliding_target(offset, rotation, witness, normal, pairs, fps):
    """Reduce relative velocity across consecutive frames of the same hold.

    Use the current material point on both sides of a frame. The discrete
    velocity gradient has a one-sided term at acquisition and release.
    Only the tangential component is free to counter slip.
    """
    delta = torch.cat((offset, rotation.flatten(-2)), -1).diff(dim=1)
    delta = delta.masked_fill(~pairs[..., None], 0)
    gradient = torch.nn.functional.pad(delta, (0, 0, 0, 0, 1, 1)).diff(dim=1)
    shift = gradient[..., :3] + mv(gradient[..., 3:].view_as(rotation), witness)
    tangent = shift - normal * (shift * normal).sum(-1, True)
    return project(tangent * (fps / 10) ** 2, 0.012)


def _project_contacts(
    *,
    solver,
    guards,
    digits,
    feet,
    confidence,
    demo,
    q,
    checked,
    valid,
    eligible,
    tracks,
    transforms,
    fps,
    floor,
    self_collision,
    filters,
):
    """Project persistent contacts after pickup and tool recovery, with fixed base and stance."""
    rig, links = solver.rig, solver.links
    key = next(k for k, obj in tracks.items() if not obj.fixed)
    pose, field = transforms[key], tracks[key].field
    B, T = valid.shape

    def project_step(stage, Q, rows, free):
        severe = stage == "severe"
        repair = severe or stage == "repair"
        sliding = stage == "sliding"
        smooth, polish, taper = (f.mT for f in filters)
        joints = q[..., 7:]

        def measure(x, lanes=None, depth_only=False):
            p, R = rig.fk(x.flatten(0, 1), fused=True)
            rot = R.index_select(1, links)
            c = p.index_select(1, links) + mv(rot, solver.center)
            d, i, n = _witnesses(c, rot, guards, pose, field, depth_only=depth_only, trial_lanes=lanes)
            gap = _clearance(solver, c, rot, guards, tracks, transforms, floor, self_collision, trial_lanes=lanes)
            if depth_only:
                return p, R, c, rot, None, None, d.view(B, T, -1), i, n, gap
            offset = ((c - pose[:, None, :3]) @ Q).view(B, T, -1, 3)
            rotation = (Q.mT[:, None] @ rot).view(B, T, -1, 3, 3)
            return p, R, c, rot, offset, rotation, d.view(B, T, -1), i, n, gap

        def peak(d):
            return d.amax(-1).clamp_min(0).masked_fill(~valid, 0)

        p, R, c, rot, offset, rotation, depth, index, normal, gap = measure(q)
        before = peak(depth)
        witness = guards[rows, index]
        point = c + mv(rot, witness)
        conf = confidence.view_as(depth)
        active = (conf > 0) & (depth >= -0.020) & valid[..., None]
        pairs = active[:, 1:] & active[:, :-1]

        def travel(x, r, w):
            speed = _travel(x, r, w.view_as(offset)).norm(dim=-1)
            return speed.masked_fill(~pairs, 0)

        original = travel(offset, rotation, witness)
        prior = original.sum((1, 2))
        max_depth = before.amax(1)
        if repair:
            pending = eligible & (max_depth > (0.020 if severe else 0.010))
            # The nearest guard may switch sides at the medial axis. Estimate
            # a consistent escape direction from nearby link center normals
            # in object space, independent of how the prop rotates in world space.
            _, axis = field.query(offset.flatten(0, 1))
            averaged = (smooth @ axis.reshape(B, T, -1)).view_as(offset)
            stable = torch.nn.functional.normalize(averaged, dim=-1)
            axis = torch.where((depth > 0.005)[..., None], stable, normal.view_as(offset))
            linear, _ = rig.jacobian(q.flatten(0, 1), p, R, links, point)
            world = axis.flatten(0, 1) @ Q.mT
            if severe:
                # A shared waist rotation can pull the other hand off a
                # bimanual grasp. Keep only independent arm and digit axes.
                hands = digits.to(q) @ rig.moves[links]
                free = free * ((hands > 0).sum(0) == 1)
            row = (world.unsqueeze(-2) @ linear[..., 6:]).squeeze(-2) * free
            if severe:
                focus = ((before[..., None] - 0.010) * 180).clamp(0, 1)
                rounds, gain = 6, 1.6
            else:
                focus = ((before[..., None] - 0.004) * 200).clamp(0, 1)
                rounds, gain = 4, 1.1
            proposal = torch.zeros_like(joints)
            for _ in range(rounds):
                error = _residual_push(rig, joints, proposal, depth.flatten(0, 1), row)
                proposal += gain * (smooth @ (error * focus))
            if severe:
                affected = proposal.abs().amax(1, True) > 0
                damping = (polish @ joints - joints).clamp(-0.008, 0.008) * affected
            else:
                damping = (taper @ joints - joints).clamp(-0.008, 0.008) * free
        else:
            contacts = pairs & digits.any(0)
            pending = eligible & _sliding_contacts(contacts, original, fps)
            typical = original.masked_fill(~contacts, torch.nan).flatten(1).nanmedian(1).values
            if sliding:
                target = _sliding_target(offset, rotation, witness.view_as(offset), normal.view_as(offset), pairs, fps)
                grip = conf.sqrt() * active
            else:
                target, grip = _settle_target(
                    offset, rotation, witness.view_as(offset), normal.view_as(offset), depth, conf, valid, fps, demo
                )
                # Keep the material point close to the demonstrated hold while
                # allowing it to move outward when the hand is embedded.
                pull = (-depth - 0.002).clamp(0, 0.004)
                target = target - normal.view_as(offset) * pull[..., None]
            delta, row = _joint_step(
                rig,
                q.flatten(0, 1),
                p,
                R,
                links,
                point,
                normal @ Q.mT,
                depth.flatten(0, 1),
                (grip * 1.8).flatten(0, 1),
                target.flatten(0, 1) @ Q.mT,
                feet,
                settle=True,
            )
            proposal = delta[:, 6:].view_as(joints)
            proposal *= (0.065 / proposal.abs().amax(-1, True).clamp_min(1e-7)).clamp_max(1)
            proposal = smooth @ proposal
            for _ in range(2):
                error = _residual_push(rig, joints, proposal, depth.flatten(0, 1), row)
                proposal += 0.78 * (smooth @ error)
            damping = (polish @ joints - joints).clamp(-0.008, 0.008) * free
            proposal += 0.7 * damping

        def candidate(step):
            corrected = (joints + step).clamp(rig.lower, rig.upper)
            return torch.cat((q[..., :7], torch.where(valid[..., None] & free.bool(), corrected, joints)), -1)

        # A support contact in one frame must not throttle the entire hold.
        # Estimate local step bounds, spread restrictions to neighbours,
        # then check each assembled trajectory against the nonlinear model.
        *_, trial_depth, _, _, trial_gap = measure(candidate(proposal), pending, True)

        clearance = 0.0005 if repair else 0.00025
        separation = 0.014 if repair else 0.008
        budget = 0.006 if repair else 0.0015
        if severe:
            separation, budget = 0.030, 0.014
        room = (before[..., None] - depth).clamp_min(0) + budget
        limit = _step_limit(valid, room, trial_depth - depth)
        if gap.shape[-1]:
            limit = torch.minimum(limit, _step_limit(valid, gap.clamp_min(0) + clearance, gap - trial_gap))
        holding = active & (depth >= -0.005)
        room = (depth + separation).masked_fill(~holding, torch.inf)
        limit = torch.minimum(limit, _step_limit(valid, room, depth - trial_depth)).masked_fill(~valid, 1)
        radius = max(1, round(fps / (30 if repair else 15)))
        limit = -torch.nn.functional.max_pool1d(-limit[:, None], 2 * radius + 1, 1, radius).mT
        if severe:
            step = smooth @ (proposal * limit) + 0.45 * damping
        else:
            step = taper @ (proposal * limit)
            step += (0.5 if repair else 0.85) * damping
        best = q

        def nearest(d):
            # Losing one finger need not mean losing the grasp. Preserve the
            # nearest digit on each hand, including weak, approaching contacts.
            return d.unsqueeze(-2).masked_fill(~digits, -torch.inf).amax(-1)

        near = nearest(depth)
        motion_ok = _motion_guard(joints, valid, step_slack=0.0008, check_peak=True)
        deep_before = (before > 0.010).sum(1)
        extreme_before = (before > 0.020).sum(1)
        energy = before.square().sum(1)
        gap_limit = gap.clamp_max(0) - (0.0006 if repair else 0.00042)
        scales = (1.0, 0.6, 0.3) if repair else (1.0, 0.5, 0.3, 0.2, 0.08)
        if severe:
            scales = (1.0, 0.83, 0.65, 0.45, 0.25, 0.12)
        elif sliding:
            scales = (1.0, 0.4, 0.15, 0.075)
        for scale in scales:
            trial = candidate(step * scale)
            # An inadmissible step cannot win this trial. Keep the lane
            # pending for smaller scales, but skip its CUDA field queries.
            viable = pending & motion_ok(trial[..., 7:])
            _, _, _, _, x, r, d, i, _, g = measure(trial, viable)
            after = peak(d)
            unsafe = (g < gap_limit).any(-1).view(B, T)
            if any(obj.tabletop is not None for obj in tracks.values()):
                # Leave a margin for differences in surface sampling near
                # shallow support contacts.
                crossing = (gap >= -0.001) & (g < -0.001)
                unsafe |= crossing.any(-1).view(B, T)
            lost = (holding & (d < -separation)).any(-1)
            far = nearest(d)
            if severe:
                # Guard the grasp as a whole while an embedded digit
                # changes sides. Allow a small margin at the contact band.
                lost |= ((near >= -0.018) & (far < -0.021)).any(-1)
                lost |= ((near >= -0.022) & (far < -0.022) & (far < near - 0.004)).any(-1)
            else:
                lost |= ((near >= -0.020) & (far < -0.020)).any(-1)
                lost |= ((near >= -0.022) & (far < -0.017) & (far < near - 0.001)).any(-1)
                if sliding:
                    lost |= ((near >= -0.022) & (far < -0.015) & (far < near - 0.0004)).any(-1)
            safe = ~((unsafe | lost) & valid).any(1)
            fixed = travel(x, r, witness)
            reselected = travel(x, r, guards[rows, i])
            slip = torch.maximum(fixed.sum((1, 2)), reselected.sum((1, 2)))
            deep = deep_before - (after > 0.010).sum(1)
            extreme = extreme_before - (after > 0.020).sum(1)
            take = viable & safe & (deep >= 0) & (extreme >= 0)
            if repair:
                # Allow extra travel only for a measurable reduction in deep events.
                take &= (deep >= 2) | (extreme > 0) | ((deep > 0) & (after.amax(1) < max_depth - 0.0005))
                take &= after.amax(1) <= max_depth + 0.0005
                take &= after.square().sum(1) <= energy
                if severe:
                    take &= (extreme > 0) & (slip <= prior * 1.10 + 0.003)
                else:
                    take &= slip <= prior * 1.045 + 0.003
            else:
                # Grip stabilization may not consume the collision recovery.
                take &= slip < prior * 0.997
                if sliding or scale in (0.3, 0.08):
                    # The sliding and partial steps must improve typical finger motion,
                    # even if the nearest contact vertex changes.
                    take &= _median_improved(torch.maximum(fixed, reselected), contacts, typical)
                take &= after.amax(1) <= max_depth + 0.00035
                take &= after.square().sum(1) <= energy * 1.015 + 1e-6
            best = torch.where(take[:, None, None], trial, best)
            checked.copy_(torch.where(take[:, None], after, checked))
            pending = pending & ~take
        q.copy_(best)

    def advance(_):
        # Compute shared geometry inside capture so replay reads each
        # batch's prop poses and rig from the current graph inputs.
        Q = quat_to_R(pose[:, 3:])
        rows = torch.arange(len(links), device=q.device)
        free = 1 - rig.moves[links[feet]].amax(0)
        project_step("repair", Q, rows, free)
        project_step("settle", Q, rows, free)
        project_step("severe", Q, rows, free)
        project_step("sliding", Q, rows, free)

    return advance
