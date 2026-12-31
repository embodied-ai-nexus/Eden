"""Pre-shape a grasp from nearby opposed contacts on a compact prop."""

from __future__ import annotations

from dataclasses import replace

import torch

from eden.extensions.retargeting.surface.adjust import _safe
from eden.extensions.retargeting.surface.constraints import _motion_safe
from eden.extensions.retargeting.surface.priority import _clearance, _travel, _witnesses
from eden.extensions.retargeting.surface.rig import mv
from eden.extensions.retargeting.surface.solver import _solve
from eden.utils.geom import quat_to_R


def _references(held, quality, valid, fps):
    """Interpolate between nearby good fits within one demonstrated hold."""
    t = torch.arange(held.shape[1], device=held.device, dtype=quality.dtype)
    dt = (t[:, None] - t) / fps
    # Use future evidence on approach, without carrying a grip across release.
    hold = held & valid
    start = hold & ~torch.nn.functional.pad(hold[:, :-1], (1, 0))
    episode = start.long().cumsum(1)
    next_id = episode + (~hold).long()
    allowed = (next_id[:, :, None] == episode[:, None]) & hold[:, None] & valid[:, :, None]
    allowed &= hold[:, :, None] | ((dt <= 0) & (dt >= -0.14))
    weight = torch.exp(-0.5 * (dt / 0.34).square()) * (dt.abs() < 0.75)
    weights = allowed * weight * quality[:, None]
    mass = weights.sum(2, True)
    return weights / mass.clamp_min(1e-8), (mass / 1.5).clamp_max(1)


def _pack(args, lanes):
    """Gather only active clips, keeping each obstacle and grid with its pose."""
    batch, frames = args["valid"].shape

    def select(x):
        return x.index_select(0, lanes)

    def flattened(x):
        return select(x.unflatten(0, (batch, frames))).flatten(0, 1)

    def obstacle(i, obj):
        field = obj.field
        if field is not None and field.grid.ndim == 5:
            field = replace(field, grid=select(field.grid), low=select(field.low), high=select(field.high))
        table = tuple(select(x) for x in obj.tabletop) if obj.tabletop is not None else None
        pose = args["transforms"][i].unflatten(0, (len(lanes), frames))
        return replace(obj, poses=pose, field=field, tabletop=table)

    for key in ("valid", "q", "checked", "eligible", "demo"):
        args[key] = select(args[key])
    args["confidence"] = flattened(args["confidence"])
    args["filters"] = tuple(select(x) for x in args["filters"])
    args["transforms"] = {i: flattened(x) for i, x in args["transforms"].items()}
    args["tracks"] = {i: obstacle(i, obj) for i, obj in args["tracks"].items()}


def _compact(field):
    span = field.surface_spans()
    return (span.amax(-1) <= 0.14) & (span.amin(-1) >= 0.035)


def refine_approach(state, names, *, cuda_graphs, compact=None):
    rig = state["solver"].rig
    obj = next(x for x in state["tracks"].values() if not x.fixed)
    if compact is None:
        compact = _compact(obj.field)
    lanes = (state["eligible"] & compact).nonzero().flatten()
    if not len(lanes):
        return
    groups = []
    for side in ("l_", "r_"):
        thumb = [n.startswith(side + "thumb") for n in names]
        digits = [n.startswith(side) and n[2:].startswith(("index", "middle", "ring", "pinky")) for n in names]
        if not any(thumb) or not any(digits):
            return
        groups.append([thumb, digits])
    args = {k: v for k, v in state.items() if k not in ("persistent", "feet")}
    digit = rig.tensor([n.startswith(("l_", "r_")) for n in rig.joints])
    args.update(groups=rig.tensor(groups), digit=digit, eligible=state["eligible"] & compact)
    packed = len(lanes) < len(state["valid"])
    if packed:
        # A single packed clip can dispatch a different GEMM than a
        # batched one on CUDA. Duplicate the input only for computation,
        # then scatter each original lane exactly once.
        batch = lanes.expand(2) if len(lanes) == 1 and state["q"].is_cuda else lanes
        _pack(args, batch)
    if cuda_graphs and state["q"].is_cuda and state["q"].dtype == torch.float32:
        from eden.extensions.retargeting.surface.replay import run

        run(_program, args, [(0, 1)], outputs=("q", "checked"))
    else:
        _program(**args)(0)
    if packed:
        for key in ("q", "checked"):
            state[key].index_copy_(0, lanes, args[key][: len(lanes)])


def _program(*, q, checked, **kw):
    def advance(_):
        trial, depth = _fit(q, checked, **kw)
        q.copy_(trial)
        checked.copy_(depth)

    return advance


def _fit(
    base,
    checked,
    *,
    digit,
    solver,
    guards,
    groups,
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
):
    rig = solver.rig
    links = solver.links
    B, T = valid.shape
    key = next(i for i, obj in tracks.items() if not obj.fixed)
    field = tracks[key].field
    pose = transforms[key]
    Q = quat_to_R(pose[:, 3:])
    rows = torch.arange(len(links), device=base.device)
    smooth, polish, taper = (m.mT for m in filters)
    # Use only the dominant, demonstrated grasp. Restrict updates to joints
    # that affect that hand and do not move the other arm.
    mass = (confidence @ groups.flatten(0, 1).mT).view(B, T, 2, 2)
    present = (mass[..., 0] > 0.1) & (mass[..., 1] > 0.3) & valid[..., None]
    side = present.sum(1).argmax(-1)
    held = present.gather(2, side[:, None, None].expand(-1, T, 1)).squeeze(2)
    thumb, fingers = groups[side].bool().unbind(1)
    hand = thumb | fingers
    arms = (groups.sum(1) @ rig.moves[links]) > 0
    free = (arms[side] & ~arms[1 - side]).to(base)
    weight = thumb.to(base) * 1.5 + fingers.to(base)
    joints = base[..., 7:]

    def measure(x):
        p, R = rig.fk(x.flatten(0, 1), fused=True)
        r = R.index_select(1, links)
        c = p.index_select(1, links) + mv(r, solver.center)
        d, i, n = _witnesses(c, r, guards, pose, field)
        return p, R, c, r, d, i, n

    def clear(c, r):
        return _clearance(solver, c, r, guards, tracks, transforms, floor, self_collision)

    def local(c):
        return ((c - pose[:, None, :3]) @ Q).view(B, T, -1, 3)

    def peak(d):
        return d.amax(-1).clamp_min(0).view(B, T).masked_fill(~valid, 0)

    def pinch(d, n):
        def deepest(mask):
            val, idx = d.view(B, T, -1).masked_fill(~mask[:, None], -torch.inf).max(-1)
            direction = n.view(B, T, -1, 3).gather(2, idx[..., None, None].expand(-1, -1, 1, 3)).squeeze(2)
            return val.clamp(-0.065, 0.06), direction

        a, u = deepest(thumb)
        b, v = deepest(fingers)
        return a, b, (u * v).sum(-1)

    def cost(a, b, cosine):
        return a.abs() + b.abs() + 0.012 * (cosine + 0.2).relu()

    p, R, c, r, d, index, n = measure(base)
    gap = clear(c, r)
    before = peak(d)
    offset = local(c)
    w = guards[rows, index]
    start = d.view(B, T, -1)
    a, b, cosine = pinch(d, n)
    loss = cost(a, b, cosine)
    quality = torch.exp(-loss * 200) * (loss < 0.012)
    ref, mix = _references(held, quality, valid, fps)
    target = (ref @ offset.flatten(2)).view_as(offset)
    # Preserve the human's intentional change of grasp in prop coordinates.
    deviation = ((ref @ demo.flatten(2)).view_as(demo) - demo).norm(dim=-1)
    roll = (deviation * hand[:, None]).sum(-1, True) / hand.sum(1)[:, None, None].clamp_min(1)
    mix = mix * ((0.055 - roll) / 0.035).clamp(0, 1)
    eligible = eligible & (mix.amax((1, 2)) > 0.5)
    active = (start >= -0.020) & (confidence.view(B, T, -1) > 0) & valid[..., None] & hand[:, None]
    pairs = active[:, :-1] & active[:, 1:]

    def travel(c, r):
        rotation = (Q.mT[:, None] @ r).view(B, T, -1, 3, 3)
        speed = _travel(local(c), rotation, w.view(B, T, -1, 3)).norm(dim=-1)
        return speed.masked_fill(~pairs, 0).sum((1, 2))

    prior = travel(c, r)
    old = (loss * held).sum(1)
    trial = base.clone()
    # Re-linearize in prop coordinates, alternating a damped joint step with
    # a whole-trajectory filter. Keep wrist and forearm turns responsive on
    # the last step, then smooth the slower finger preshape separately.
    free_rows = free.repeat_interleave(T, 0)
    scale = weight.repeat_interleave(T, 0) * (0.35 + 0.65 * confidence)
    for iteration in range(7):
        if iteration:
            p, R, c, r, d, index, n = measure(trial)
        linear, angular = rig.jacobian(trial.flatten(0, 1), p, R, links, c)
        J = linear[..., 6:] * free_rows[:, None, None]
        error = (target - local(c)).flatten(0, 1) @ Q.mT
        # Contact normals act at the current material point, including
        # the moment arm from each surface patch centre.
        h = mv(r, guards[rows, index])
        normal = n @ Q.mT
        row = (normal.unsqueeze(-2) @ J).squeeze(-2)
        row += (torch.linalg.cross(h, normal).unsqueeze(-2) @ angular[..., 6:]).squeeze(-2) * free_rows[:, None]
        push = (d + 0.0005).clamp(-0.008, 0.025)
        strength = torch.where(d >= 0, 3.5, 1.2 * confidence * ((d + 0.016) * 100).clamp(0, 1))
        A = torch.cat(((J * scale[..., None, None]).flatten(1, 2), row * strength[..., None]), 1)
        rhs = torch.cat(((error * scale[..., None]).flatten(1), push * 1.2 * strength), 1)
        H = A.mT @ A
        H.diagonal(dim1=-1, dim2=-2).add_(0.4 if iteration < 6 else 0.18)
        step, info = _solve(H, mv(A.mT, rhs), True)
        step = torch.where((info == 0)[:, None] & step.isfinite().all(-1, True), step, 0)
        update = trial[..., 7:] - joints + step.view(B, T, -1).clamp(-0.18, 0.18)
        fit = (update + joints).clamp(rig.lower, rig.upper) - joints
        pre = taper
        update = fit * mix
        if iteration == 6:
            pre = pre * 0.15 + polish * 0.85
        shift = pre @ update + (pre @ joints - joints)
        trial[..., 7:] = (joints + shift * free[:, None]).clamp(rig.lower, rig.upper)
    tentative = trial[..., 7:]
    tentative = tentative + (0.9 * digit) * (smooth @ tentative - tentative)
    tentative = tentative.clamp(rig.lower, rig.upper)
    trial[..., 7:] = joints + (tentative - joints) * free[:, None]
    _, _, uc, ur, _, _, _ = measure(trial)
    # Estimate the fraction of the proposed displacement available before
    # contacting a static surface. Taper adjacent frames too, then validate
    # the assembled trajectory using FK and the actual distances.
    static = clear(uc, ur)
    loss_gap = gap - static
    ratio = torch.where((loss_gap > 1e-7) & gap.isfinite(), (gap.clamp_min(0) + 0.00012) / loss_gap.clamp_min(1e-8), 1)
    radius = ratio.amin(1).view(B, T).masked_fill(~valid, 1).clamp(0, 1) if gap.shape[1] else base.new_ones(B, T)
    dt = torch.arange(T, device=valid.device, dtype=base.dtype) * 30 / fps
    x = (((dt - dt[:, None]).abs() - 0.7) / 5).clamp(0, 1)
    ramp = x.square() * (3 - 2 * x)
    fade = 1 - ((1 - radius[:, :, None]) * (1 - ramp)).amax(1)[..., None]
    # Outside the approach and release shoulders, preserve the original arm.
    dist = ((dt - dt[:, None]).abs()[None].masked_fill(~held[:, None], torch.inf)).amin(-1)
    edge = ((16 - dist) / 8).clamp(0, 1)
    boundary = (edge.square() * (3 - 2 * edge))[..., None]
    correction = (trial[..., 7:] - joints) * fade
    best = base
    for factor in (1.0, 0.80, 0.55, 0.30):
        trial = base.clone()
        candidate = joints + correction * factor
        candidate = candidate + (polish @ candidate - candidate) * 0.8
        candidate = joints + (candidate - joints) * boundary
        trial[..., 7:] = torch.where(
            valid[..., None] & free[:, None].bool(), candidate.clamp(rig.lower, rig.upper), joints
        )
        _, _, tc, tr, td, _, tn = measure(trial)
        after = peak(td)
        ta, tb, cos = pinch(td, tn)
        new = (cost(ta, tb, cos) * held).sum(1)
        motion = _motion_safe(joints, trial[..., 7:], valid, step_slack=0.0008, check_peak=True)
        unsafe = (clear(tc, tr) < gap.clamp_max(0) - 0.0003).any(-1).view(B, T)
        safe = ~(unsafe & valid).any(1)
        dist = travel(tc, tr)
        take = eligible & motion & safe & _safe(before, after) & (new < old * 0.995) & (dist <= prior)
        take &= (after > 0.020).sum(1) <= (before > 0.020).sum(1)
        best = torch.where(take[:, None, None], trial, best)
        checked = torch.where(take[:, None], after, checked)
        eligible = eligible & ~take
    return best, checked
