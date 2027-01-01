"""Restore demonstrated oscillations that would be lost on the coarse time grid."""

from __future__ import annotations

from dataclasses import replace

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


def _single_grip(mass, valid):
    B, T = valid.shape
    side = (mass * valid[..., None]).sum(1).argmax(1)
    hand = mass.gather(2, side[:, None, None].expand(B, T, 1)).squeeze(-1)
    held = (hand > 40) & (mass.sum(-1) - hand < 0.50 * hand) & valid
    return side, held


def _activity(source, mass, valid, fps):
    # Path length in excess of displacement detects repeated reversals.
    # Express rotation as travel at an 11 cm lever arm.
    step = torch.cat((source[..., :3].diff(dim=1), 0.11 * quat_box_minus(source[:, 1:, 3:], source[:, :-1, 3:])), -1)
    step = step.masked_fill(~valid[:, 1:, None], 0)
    path = torch.cat((step, step.norm(dim=-1, keepdim=True)), -1)
    motion = _window(torch.nn.functional.pad(path, (0, 0, 1, 0)), max(1, round(fps / 3)))
    excess = motion[..., 6] - motion[..., :6].norm(dim=-1)
    active = ((excess - 0.11) / 0.06).clamp(0, 1)
    # Require sustained motion and a single holding hand. Taper both ends
    # of each interval so no correction is introduced at a grasp transition.
    side, held = _single_grip(mass, valid)
    active *= _repeated_strokes(source[..., :3], held, fps)
    radius = max(1, round(fps / 4))
    rate = _window((active * held)[..., None], radius) / (2 * radius + 1)
    gain = ((rate - 0.45) / 0.35).clamp(0, 1)
    gain *= gain.sum(1, keepdim=True) > fps * 0.5
    radius = max(1, round(fps / 8))
    gain = _window(gain, radius) / (2 * radius + 1)
    return side, gain * _fade(held, radius)


def _fade(allowed, radius, *, carry_in=None):
    # Erode each safe interval before tapering so rejected frames never move.
    # Two windows of context prevent a false pickup at the start of
    # an established grip. Real releases and padded tails still taper.
    if carry_in is not None:
        prefix = (allowed[:, :1] & carry_in[:, None]).expand(-1, 2 * radius)
        allowed = torch.cat((prefix, allowed), 1)
    mask = allowed.to(torch.float32)[..., None]
    full = _window(mask, radius) == 2 * radius + 1
    x = _window(full.to(mask), radius) / (2 * radius + 1)
    if carry_in is not None:
        x = x[:, 2 * radius :]
    return x.square() * (3 - 2 * x)


def _striking_tool(field, dimensions=None):
    """Look for a transverse head that extends beyond a narrow central shaft."""
    spans, order = field.surface_spans().sort(dim=-1) if dimensions is None else dimensions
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
    _, mass = _holding_hand(solver, track)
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


def _holding_hand(solver, track):
    rig = solver.rig
    arm = rig.tensor([[float(n.startswith(s)) for s in ("l_", "r_")] for n in rig.names])
    a = track.anchors
    return arm, a.weight @ arm[solver.links[a.sample // solver.k]]


def _grasp_segment(mass, valid, side, gain):
    # A release splits the interval, even for two grasps by the same hand.
    on = mass.gather(2, side[:, None, None].expand(-1, valid.shape[1], 1)).squeeze(-1)
    held = valid & (on > 40) & (mass.sum(2) < 1.5 * on)
    segment = (~held).long().cumsum(1)
    return held & (segment == segment.gather(1, gain.argmax(1, keepdim=True)))


def fit_height(solver, track, valid, fps, floor, reach, *, selecting_scale=False):
    """Optionally lower an out-of-reach overhead stroke before contact fitting."""
    poses = track.poses
    z = poses[..., 2]
    high = z.masked_fill(~valid, -torch.inf).amax(1)
    # Allow a hand length above the wrist before classifying an overreach.
    tool = _striking_tool(track.field) & (valid.sum(1) >= fps)
    if not ((high - floor > reach.min() + 0.12) & tool).any():
        return poses
    _, mass = _holding_hand(solver, track)
    smooth = TemporalFilter(valid, poses.dtype, fps, 0.6, velocity=0)
    side, gain = _activity(smooth.pose(poses).reshape_as(poses), mass, valid, fps)
    held = _grasp_segment(mass, valid, side, gain.squeeze(-1))
    peak = z.masked_fill(~held, -torch.inf).amax(1)
    excess = peak - floor - reach[side]
    active = tool & (gain.sum((1, 2)) > 0) & (excess > 0.12)
    # A single vertical translation preserves strike amplitude, speed and
    # timing. Fade below the top 30% of the lift and inside the grasp.
    low = z.masked_fill(~valid, torch.inf).amin(1)
    span = (peak - low).clamp_min(0)
    x = ((z - low[:, None]) / (0.7 * span).clamp_min(0.05)[:, None]).clamp(0, 1)
    overhead = held[:, 0] & (z[:, 0] - floor > reach[side])
    if selecting_scale:
        # With no pickup to anchor the path, first let the scale search
        # fit the entire arc. Height fitting handles any remaining excess.
        active &= ~overhead
    fade = _fade(held, max(1, round(0.12 * fps)), carry_in=overhead).squeeze(-1)
    shift = torch.where(active, torch.minimum(excess, 0.45 * span), 0.0)
    out = poses.clone()
    out[..., 2] -= shift[:, None] * x.square() * (3 - 2 * x) * fade
    return out


def _wrist_update(rig, J, error, joints, damping):
    def solve(A, rhs, damping):
        H = A @ A.mT
        H.diagonal(dim1=-2, dim2=-1).add_(damping)
        sol, info = torch.linalg.solve_ex(H, rhs[..., None])
        return torch.where((info == 0)[:, None], mv(A.mT, sol.squeeze(-1)), 0)

    # Reduce mobility only toward a bound. Resolve on the remaining
    # joints so a saturated wrist does not stall the elbow.
    step = solve(J, error, damping)
    margin = torch.where(step < 0, joints - rig.lower, rig.upper - joints)
    mobility = (margin / step.abs().clamp_min(0.09)).clamp(0, 1)
    return solve(J * mobility[:, None], error, damping) * mobility


def _wrist_step(rig, q, reference, wrist, select, weight, free, moving, lever, target, desired, temporal):
    """Build one arm update so iterations can share a CUDA graph."""

    def advance(_, initial=None):
        rows = torch.arange(len(q), device=q.device)
        idx = rows, wrist[select]
        p, R = rig.fk(q, fused=True) if initial is None else initial
        xyz = p[idx] + mv(R[idx], lever)
        error = torch.cat((desired - xyz, weight * quat_box_minus(target, R_to_quat(R[idx]))), -1)
        jv, jw = rig.jacobian(q, p, R, wrist, xyz[:, None].expand(-1, 2, 3))
        J = torch.cat((jv, weight * jw), 2)[rows, select, :, 6:] * free
        joints = q[:, 7:]
        step = _wrist_update(rig, J, error, joints, 0.003)
        if free.dtype != torch.bool:
            step *= free
        updated = (joints + step.clamp(-0.28, 0.28)).clamp(rig.lower, rig.upper)
        if isinstance(temporal, torch.Tensor):
            filtered = (temporal.mT @ updated.view(*temporal.shape[:2], -1)).flatten(0, 1)
        else:
            filtered = temporal.apply(updated).flatten(0, 1)
        q[:, 7:] = torch.where(moving, filtered.clamp(rig.lower, rig.upper), reference[:, 7:])

    return advance


def _fit_wrist(
    rig,
    q,
    pose,
    valid,
    fps,
    side,
    key,
    center,
    p,
    R,
    *,
    temporal,
    polish,
    weight,
    offset=None,
    cuda_graphs=False,
    preserve_layout=False,
    torso=0.0,
):
    """Keep the fitted wrist-to-handle transform through the striking interval."""
    B, T = valid.shape
    wrist = rig.index([rig.names.index(n) for n in ("l_wrist", "r_wrist")])
    rows = torch.arange(B * T, device=q.device)
    select = side.repeat_interleave(T)
    idx = rows, wrist[select]
    ref = torch.arange(B, device=q.device) * T + key
    Q = quat_to_R(pose[:, 3:])
    # Track a point inside the fingers so a little wrist rotation error
    # won't push the hand off a thin shaft.
    local = mv(Q[ref].mT, center[ref] - pose[ref, :3])
    desired = pose[:, :3] + mv(Q, local.repeat_interleave(T, 0))
    if offset is not None:
        desired = desired + offset
    relative = Q[ref].mT @ R[idx][ref]
    target = R_to_quat(Q @ relative.repeat_interleave(T, 0))
    lever = mv(R[idx][ref].mT, center[ref] - p[idx][ref]).repeat_interleave(T, 0)
    candidate = q.clone()
    free = rig.moves[wrist].sum(0) == 1
    moving = (rig.moves[idx[1]] != 0) & free
    if torso:
        shared = rig.moves[wrist].sum(0) == 2
        free = free.to(q) + shared.to(q) * torso
        moving = moving | shared

    state = {
        "rig": rig,
        "q": candidate,
        "reference": q,
        "wrist": wrist,
        "select": select,
        "weight": weight,
        "free": free,
        "moving": moving,
        "lever": lever,
        "target": target,
        "desired": desired,
        # Inverse filters are column-major. For the previously eager swing
        # pass capture their transpose so contiguous slots keep that layout.
        "temporal": temporal.matrix.mT if preserve_layout else temporal,
    }
    if cuda_graphs and q.is_cuda and q.dtype == torch.float32:
        from eden.extensions.retargeting.surface.replay import run

        run(_wrist_step, state, [(0, 9)], outputs=("q",))
    else:
        advance = _wrist_step(**state)
        for i in range(9):
            advance(i, (p, R) if not i else None)

    # Filtering every joint equally can delay fast reversals. Restore
    # just the position of the grasp center with a damped, minimum-norm
    # correction. The separate short filter keeps the wrist from snapping.
    p, R = rig.fk(candidate, fused=True)
    xyz = p[idx] + mv(R[idx], lever)
    jv, _ = rig.jacobian(candidate, p, R, wrist, xyz[:, None].expand(-1, 2, 3))
    joints = candidate[:, 7:]
    step = _wrist_update(rig, jv[rows, select, :, 6:] * free, desired - xyz, joints, 0.012)
    if torso:
        step *= free
    corrected = joints + polish.apply(step).flatten(0, 1).clamp(-0.1, 0.1)
    candidate[:, 7:] = torch.where(moving, corrected.clamp(rig.lower, rig.upper), joints)

    # Carry the same finger closure through the strokes. The arm, base
    # and opposite hand never inherit joint angles from the reference.
    fingers = rig.tensor([[n.startswith(s) for n in rig.joints] for s in ("l_", "r_")])
    lock = fingers[select].bool() & (rig.moves[idx[1]] == 0)
    candidate[:, 7:] = torch.where(lock, q[ref, 7:].repeat_interleave(T, 0), candidate[:, 7:])
    return candidate


def _tool_track(track, batch):
    """Pack aligned tool and obstacle samples for the wrist-only solves."""

    def take(x):
        return x.index_select(0, batch)

    field = track.field
    if field is not None and field.grid.ndim == 5:
        field = replace(field, grid=take(field.grid), low=take(field.low), high=take(field.high))
    table = tuple(map(take, track.tabletop)) if track.tabletop is not None else None
    hand = tuple(map(take, track.hand_frame)) if track.hand_frame is not None else None
    return replace(track, poses=take(track.poses), field=field, tabletop=table, hand_frame=hand, anchors=None)


def _shake_window(position, mass, valid, fps):
    """Detect a burst of rapid reversals inside one unbroken, one-handed grip."""
    side, held = _single_grip(mass, valid)
    lag = max(1, round(fps * 0.10))
    if valid.shape[1] <= 2 * lag:
        return side, torch.zeros_like(valid)
    # The longer impact detector can sample an entire shake cycle and
    # miss it. Measure travel over a half-cycle, ignoring small tremors.
    step = position[:, lag:] - position[:, :-lag]
    a, b = step[:, :-lag], step[:, lag:]
    u, v = a.norm(dim=-1), b.norm(dim=-1)
    turn = ((a * b).sum(-1) < -0.55 * u * v) & (u > 0.025) & (v > 0.025)
    turn &= held.unfold(1, 2 * lag + 1, 1).all(-1)
    turn = torch.nn.functional.pad(turn, (lag, lag))
    onset = turn & ~torch.nn.functional.pad(turn[:, :-1], (1, 0))
    # Reset at release so independent movements cannot add up to a shake.
    count = onset.long().cumsum(1)
    start = torch.where(held, 0, count).cummax(1).values
    radius = max(1, round(0.5 * fps))
    left = torch.nn.functional.pad(count, (radius + 1, 0))[:, : valid.shape[1]]
    end = torch.where(held, count[:, -1:], count).flip(1).cummin(1).values.flip(1)
    right = torch.cat((count, count[:, -1:].expand(-1, radius)), 1)[:, radius:]
    burst = (torch.minimum(right, end) - torch.maximum(left, start) >= 5) & held
    return side, burst


def stroke_grasp(solver, track, valid, fps):
    """Find the hand and the single continuous grasp responsible for the strokes."""
    rig = solver.rig
    B, T = valid.shape
    if (
        track.hand_frame is None
        or T < fps
        or T < 4
        or not rig.floating
        or not all(w in rig.names for w in ("l_wrist", "r_wrist"))
    ):
        return None
    dimensions = track.field.surface_spans().sort(dim=-1)
    tool = _striking_tool(track.field, dimensions)
    # Compact, elongated props can transmit repeated wrist motion without a striking head.
    short, middle, long = dimensions.values.unbind(-1)
    narrow = (short > 0.035) & (middle < 0.125) & (long > 1.5 * middle) & (middle < 1.45 * short)
    if not (tool | narrow).any():
        return None
    arm, mass = _holding_hand(solver, track)
    _, burst = _shake_window(track.poses[..., :3], mass, valid, fps)
    tool = (tool | (narrow & burst.any(1))) & (valid.sum(1) >= fps)
    source = TemporalFilter(valid, track.poses.dtype, fps, 0.6, velocity=0).pose(track.poses).view(B, T, 7)
    side, gain = _activity(source, mass, valid, fps)
    gain = gain.squeeze(-1) * tool[:, None]
    if not gain.any():
        return None

    held = _grasp_segment(mass, valid, side, gain)
    return arm, side, gain, held


def _grasp_rotation(tool, wrist, blend, gain):
    """Estimate one wrist orientation in tool coordinates across the held strokes."""
    B, T = gain.shape
    relative = R_to_quat(tool.mT @ wrist).view(B, T, 4)
    # A sign change in a quaternion must not cancel an otherwise steady grip.
    ref = relative[torch.arange(B, device=gain.device), gain.argmax(1)][:, None]
    aligned = torch.where((ref * relative).sum(-1, True) < 0, -relative, relative)
    total = (aligned * blend.square()).sum(1)
    mean = torch.where(total.norm(dim=-1, keepdim=True) > 1e-6, total, ref[:, 0])
    return R_to_quat(tool @ quat_to_R(torch.nn.functional.normalize(mean)).repeat_interleave(T, 0))


def _damp_peaks(joints, trial, valid, strength):
    """Project excess third differences back onto the moving arm, then verify the whole clip."""
    live = valid[:, 3:, None]
    peak = joints.diff(n=3, dim=1).norm(dim=-1, keepdim=True).masked_fill(~live, 0).amax(1, True)
    for _ in range(5):
        jerk = trial.diff(n=3, dim=1)
        excess = (1 - 0.97 * peak / jerk.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp_min(0)
        # Negative transpose of the third difference. Its stencil has squared norm 20.
        change = torch.nn.functional.pad(jerk * excess * live, (0, 0, 3, 3)).diff(n=3, dim=1)
        trial = trial + change * strength / 20
    return trial


def follow_tool(
    solver, q, pose, track, valid, fps, guards, depth, support_gap, *, stroke=None, cuda_graphs=False, limit=None
):
    """Follow a full-rate stroke. Only bounded mode may update pose translations in place."""
    if stroke is None:
        stroke = stroke_grasp(solver, track, valid, fps)
    if stroke is None:
        return q, depth
    rig = solver.rig
    B, T = valid.shape
    arm, side, gain, held = stroke
    # Keep the original lane count here. Even a tiny change in the
    # batched wrist solve can change downstream finger contact selection.
    active = _window(gain[..., None], max(1, round(fps * 0.60)))[..., 0] > 0.01
    # Preserve pickup and set-down. Fade inside the airborne interval,
    # so even the first and last few centimetres retain the support fit.
    airborne = support_gap > 0.030
    underway = active[:, 0] & held[:, 0] & (support_gap[:, 0] > 0.30)
    blend = _fade(active & held & airborne, max(1, round(fps * 0.22)), carry_in=underway).to(q)
    Q = quat_to_R(pose[:, 3:])
    hand = arm[solver.links].mT[side]
    digits = hand * rig.tensor(["distal" in n for n in rig.names])[solver.links]
    weights = hand + 4 * digits
    weights = weights / weights.sum(-1, keepdim=True).clamp_min(1)

    def measure(p, R, path=pose):
        rot = R.index_select(1, solver.links)
        centers = p.index_select(1, solver.links) + mv(rot, solver.center)
        origin = path[:, None, :3]
        if q.is_cuda and q.dtype == torch.float32:
            from eden.extensions.retargeting.surface._cuda import deepest as reduce_guards

            d = reduce_guards(guards, track.field, (centers, rot, origin, Q), depth_only=True)[0]
        else:
            points = centers[:, :, None] + guards @ rot.mT
            d = deepest((points - origin[:, :, None]) @ Q[:, None], track.field)[0]
        local = ((centers - origin) @ Q).reshape(B, T, -1, 3)
        return centers, local, d.reshape(B, T, -1)

    # Select an actual, low-penetration grasp near the burst, with support
    # on several digits. Averaging joint angles can open a curved grasp.
    p, R = rig.fk(q, fused=True)
    centers, local, sdf = measure(p, R)
    center = (weights.repeat_interleave(T, 0)[:, None] @ centers).squeeze(1)
    err = ((local - track.hand_frame[0]).norm(dim=-1) * weights[:, None]).sum(-1)
    dist = (sdf.clamp(-0.035, 0.035).abs() * digits[:, None]).sum(-1) / digits.sum(-1, keepdim=True).clamp_min(1)
    nearby = held & (_window(gain[..., None], round(fps * 1.25))[..., 0] > 0)
    score = (err + 2 * (dist + depth)).masked_fill(~nearby, torch.inf)
    # A clean grasp at rest can be infeasible when the arm extends.
    # Also test a grip demonstrated during the actual reversals.
    keys = ((score - 0.012 * gain).argmin(1), score.argmin(1))
    temporal = TemporalFilter(valid, q.dtype, fps, 0.14, velocity=0, jerk=8.0)
    polish = TemporalFilter(valid, q.dtype, fps, 0, velocity=0, jerk=0.035)

    def slip(x):
        speed = x.diff(dim=1).norm(dim=-1) * weights[:, None]
        return (speed.sum(-1) * gain[:, 1:]).sum(-1)

    def feasible(motion, new):
        keep = motion < 0.85 * baseline
        keep &= new.amax(1) <= depth.amax(1) + 0.0003
        keep &= new.square().sum(1) <= depth.square().sum(1)
        for threshold in (0.005, 0.010):
            keep &= (new > threshold).sum(1) <= (depth > threshold).sum(1)
        return keep

    # Judge the whole blended motion, including entry and exit.
    baseline = slip(local)
    best = torch.full_like(baseline, torch.inf)
    output, checked_depth = q, depth
    for key, weight in zip(keys, (0.050, 0.060), strict=True):
        candidate = _fit_wrist(
            rig,
            q,
            pose,
            valid,
            fps,
            side,
            key,
            center,
            p,
            R,
            temporal=temporal,
            polish=polish,
            weight=weight,
            cuda_graphs=cuda_graphs,
            preserve_layout=True,
        )
        trial = q.lerp(candidate, blend.reshape(-1, 1))
        _, after, checked = measure(*rig.fk(trial, fused=True))
        new = checked.amax(-1).clamp_min(0).masked_fill(~valid, 0)
        motion = slip(after)
        keep = feasible(motion, new)

        # Allow the acceleration demanded by an impact. Still cap joint
        # speed (rad/s) and whole-clip RMS jerk (rad/s³) in physical units.
        speed = trial[:, 7:].reshape(B, T, -1).diff(dim=1).masked_fill(~valid[:, 1:, None], 0)
        keep &= speed.abs().amax((1, 2)) * fps <= 6.5
        jerk = speed.diff(n=2, dim=1).masked_fill(~valid[:, 3:, None], 0)
        rate = jerk.square().mean(-1).sum(1) * fps**6 / valid[:, 3:].sum(1).clamp_min(1)
        keep &= rate <= 120**2
        # Compare feasible fits in units of original slip, squared jerk at
        # 100 rad/s³ and original collision energy. Each row chooses independently.
        loss = motion / baseline.clamp_min(1e-8) + 0.20 * rate / 100**2
        loss += 0.22 * new.square().sum(1) / depth.square().sum(1).clamp_min(1e-8)
        keep &= loss < best
        best = torch.where(keep, loss, best)
        output = torch.where(keep.repeat_interleave(T)[:, None], trial, output)
        checked_depth = torch.where(keep[:, None], new, checked_depth)

    # A high, truncated stroke needs a full grip immediately. Dampen the
    # arm and translate the handle by the achieved grip displacement, using
    # only the same residual budget as the original bounded adjustment.
    pending = underway & best.isfinite()
    if limit is not None and pending.any():
        from eden.extensions.retargeting.surface.adjust import _limit_motion, project

        wrist = rig.index([rig.names.index(n) for n in ("l_wrist", "r_wrist")])
        moving = (rig.moves[wrist[side]] != 0) & (rig.moves[wrist].sum(0) == 1)
        strength = moving[:, None].to(q) * blend
        joints = output[:, 7:].reshape(B, T, -1)
        path = track.poses[..., :3]
        offset = pose[:, :3].reshape(B, T, 3) - path

        def grip_center(x):
            pos, rot = rig.fk(x, fused=True)
            c = pos.index_select(1, solver.links) + mv(rot.index_select(1, solver.links), solver.center)
            return (weights[:, None, None, :] @ c.view(B, T, -1, 3)).squeeze(2)

        initial = grip_center(output)
        for penalty in (3.0, 0.4):
            smooth = TemporalFilter(valid, q.dtype, fps, 0, velocity=0, jerk=penalty)
            trial = output.clone()
            trial[:, 7:] = joints.lerp(smooth.apply(joints).clamp(rig.lower, rig.upper), strength).flatten(0, 1)
            change = grip_center(trial) - initial
            # Leave room for the existing contact correction. If the grip
            # would move too far, prefer the lighter filter for this clip.
            take = pending & (change.norm(dim=-1).amax(1) <= 0.75 * limit.amax(1))
            shift = _limit_motion(path, project(offset + change, limit), valid, fps)
            adjusted = pose.clone()
            adjusted[:, :3] = (path + shift).flatten(0, 1)
            _, local_trial, checked = measure(*rig.fk(trial, fused=True), adjusted)
            new = checked.amax(-1).clamp_min(0).masked_fill(~valid, 0)
            take &= feasible(slip(local_trial), new)
            step = trial[:, 7:].reshape(B, T, -1).diff(dim=1).masked_fill(~valid[:, 1:, None], 0)
            take &= step.abs().amax((1, 2)) * fps <= 6.5
            mask = take.repeat_interleave(T)[:, None]
            output = torch.where(mask, trial, output)
            pose.copy_(torch.where(mask, adjusted, pose))
            checked_depth = torch.where(take[:, None], new, checked_depth)
            pending &= ~take
            if not pending.any():
                break

    # The position polish can leave the hand rolling around a fast handle.
    # Only revisit successful one-hand stroke fits with a translation budget.
    pending = best.isfinite()
    if limit is not None and T >= 4 and pending.any():
        from eden.extensions.retargeting.surface.adjust import _limit_motion, project
        from eden.extensions.retargeting.surface.constraints import _motion_guard

        wrist = rig.index([rig.names.index(n) for n in ("l_wrist", "r_wrist")])
        select = side.repeat_interleave(T)
        rows = torch.arange(B * T, device=q.device)
        index = rows, wrist[select]
        free = rig.moves[wrist].sum(0) == 1
        strength = blend * ((rig.moves[wrist[side]] != 0) & free)[:, None]
        pos, rot = rig.fk(output, fused=True)
        centers, current, _ = measure(pos, rot)
        point = (weights[:, None, None, :] @ centers.view(B, T, -1, 3)).reshape(-1, 3)
        target = _grasp_rotation(Q, rot[index], blend, gain)

        def residual(frame):
            error = quat_box_minus(target, R_to_quat(frame[index])).view(B, T, 3)
            rate = error.diff(dim=1) * blend[:, 1:] * blend[:, :-1]
            return error, rate

        error, rate = residual(rot)
        # Leave stable strokes alone. Require at least a half-turn per
        # second of RMS relative angular speed during the active grip.
        energy = rate.square().sum((1, 2))
        pending &= energy * fps**2 > torch.pi**2 * blend.square().sum((1, 2))
        if not pending.any():
            return output, checked_depth

        # Angle error keeps a persistent grasp. The gradient of the rate
        # penalty couples consecutive frames without delaying a reversal.
        force = 0.25 * error - torch.nn.functional.pad(rate, (0, 0, 1, 1)).diff(dim=1) * (fps / 30) ** 2
        jv, jw = rig.jacobian(output, pos, rot, wrist, point[:, None].expand(-1, 2, 3))
        J = torch.cat((0.12 * jv, 0.10 * jw), 2)[rows, select, :, 6:] * free
        rhs = torch.cat((torch.zeros_like(force), 0.10 * force), 2).flatten(0, 1)
        step = _wrist_update(rig, J, rhs, output[:, 7:], 0.01).view(B, T, -1)
        joints = output[:, 7:].reshape(B, T, -1)
        safe = _motion_guard(joints, valid, step_slack=0.012, check_peak=True)
        path = track.poses[..., :3]
        offset = pose[:, :3].view(B, T, 3) - path
        initial = output
        # Retry with stronger smoothing if the first projection would
        # increase joint jerk or leave the range of the grasp.
        for damping, gain_step in ((1.0, 0.4), (8.0, 0.8)):
            smooth = TemporalFilter(valid, q.dtype, fps, 0, velocity=0, jerk=damping)
            proposed = joints.lerp(smooth.apply(joints + step * gain_step), strength)
            proposed = _damp_peaks(joints, proposed, valid, strength).clamp(rig.lower, rig.upper)
            trial = initial.clone()
            trial[:, 7:] = proposed.flatten(0, 1)
            p2, R2 = rig.fk(trial, fused=True)
            new_error, new_rate = residual(R2)
            take = pending & safe(proposed)
            take &= (new_error * blend).square().sum((1, 2)) < (error * blend).square().sum((1, 2))
            take &= new_rate.square().sum((1, 2)) < energy
            c = p2.index_select(1, solver.links) + mv(R2.index_select(1, solver.links), solver.center)
            movement = (weights[:, None, None, :] @ c.view(B, T, -1, 3)).squeeze(2) - point.view(B, T, 3)
            shift = _limit_motion(path, project(offset + movement, limit), valid, fps)
            adjusted = pose.clone()
            adjusted[:, :3] = torch.where(blend.flatten(0, 1) > 0, (path + shift).flatten(0, 1), pose[:, :3])
            _, local_trial, checked = measure(p2, R2, adjusted)
            new = checked.amax(-1).clamp_min(0).masked_fill(~valid, 0)
            travel = slip(local_trial)
            take &= feasible(travel, new) & (travel <= slip(current))
            take &= new.amax(1) <= checked_depth.amax(1) + 1e-6
            mask = take.repeat_interleave(T)[:, None]
            output = torch.where(mask, trial, output)
            pose.copy_(torch.where(mask, adjusted, pose))
            checked_depth = torch.where(take[:, None], new, checked_depth)
            pending &= ~take
            if not pending.any():
                break
    return output, checked_depth
