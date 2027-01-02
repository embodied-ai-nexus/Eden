"""Recover a missed wrap on a compact prop using the same hand's later grasp."""

from __future__ import annotations

import math

import torch

from eden.extensions.retargeting.surface.adjust import _safe
from eden.extensions.retargeting.surface.approach import _compact, _pack
from eden.extensions.retargeting.surface.constraints import _motion_safe
from eden.extensions.retargeting.surface.priority import _clearance, _travel, _witnesses
from eden.extensions.retargeting.surface.rig import mv
from eden.extensions.retargeting.surface.solver import _solve
from eden.extensions.retargeting.surface.support import _smooth
from eden.extensions.retargeting.surface.temporal import TemporalFilter
from eden.utils.geom import quat_to_R


def _pickup(held, spread, depth, opposed, valid, fps):
    """Locate a sustained thumb miss and a later wrap in the same continuous hold."""
    held = held & valid
    t = torch.arange(held.shape[1], device=held.device)
    first = t.masked_fill(~held, len(t)).amin(1, True)
    hold = held & ((~held & (t >= first)).long().cumsum(1) == 0)
    close = depth.abs() <= 0.005
    wrap = close[..., 0] & ((close[..., 1:] & opposed).sum(-1) >= 2)
    miss = hold & spread & (depth[..., 0] < -0.015) & ~opposed.any(-1)
    miss &= t < first + round(0.4 * fps)
    peak = depth[..., 0].masked_fill(~miss, torch.inf).argmin(1, True)
    sustained = (miss[:, 1:] & miss[:, :-1]).sum(1, True) >= max(1, round(fps * 0.06) - 1)
    reference = sustained & hold & wrap & ~spread & (t > peak)
    # A clip beginning at pickup has no settled approach pose. Leave later
    # pickups, secondary grasps and quick releases to the regular solver.
    reference &= (first <= 0.3 * fps) & (hold.sum(1, True) >= fps)
    return peak, reference, wrap & hold, hold


def _normal_row(jac, ang, direction, offset):
    count = direction.shape[1]
    moment = torch.linalg.cross(offset, direction)
    return (direction.unsqueeze(-2) @ jac[:, :count] + moment.unsqueeze(-2) @ ang[:, :count]).squeeze(-2)


def _repair(state, names, prefix, spread):
    solver = state["solver"]
    rig, links = solver.rig, solver.links
    q, valid, fps = state["q"], state["valid"], state["fps"]
    B, T = valid.shape
    key = next(i for i, o in state["tracks"].items() if not o.fixed)
    field, pose = state["tracks"][key].field, state["transforms"][key]
    table = next(o.tabletop for o in state["tracks"].values() if o.tabletop is not None)
    origin, up, _ = (u.flatten(0, 1) for u in table)
    guards = state["guards"]
    Q = quat_to_R(pose[:, 3:])
    hand = rig.index([i for i, n in enumerate(names) if n.startswith(prefix) and "mount" not in n])
    groups = rig.tensor(
        [[n.startswith(prefix + digit) for n in names] for digit in ("thumb", "index", "middle", "ring", "pinky")]
    )
    confidence = state["confidence"] @ groups.mT
    touch = (confidence > 0).view(B, T, 5)
    held = touch[..., 0] & (touch[..., 1:].sum(-1) >= 3) & valid

    def measure(x):
        p, R = rig.fk(x, fused=True)
        rot = R[:, links]
        centers = p[:, links] + mv(rot, solver.center)
        d, i, n = _witnesses(centers, rot, guards, pose, field)
        return p, R, centers, rot, d, i, n

    def pinch(depth, normals):
        z, ids = depth[:, None].masked_fill(~groups.bool(), -torch.inf).max(-1)
        n = normals.gather(1, ids[..., None].expand(-1, -1, 3))
        return z.view(B, T, 5), ((n[:, :1] * n[:, 1:]).sum(-1) < -0.2).view(B, T, 4)

    flat = q.flatten(0, 1)
    _, _, c, rot, d, i, n = measure(flat)
    peak, refs, before_wrap, hold = _pickup(held, spread, *pinch(d, n), valid, fps)
    if not refs.any():
        return q, state["checked"]
    # Choose the well-seated grip closest to the demonstrated hand in the
    # object's frame. Preserve the demonstrator's wrist roll during the lift.
    xyz = (c[:, hand] - pose[:, None, :3]) @ Q
    demo = state["demo"].flatten(0, 1)[:, hand]
    row = torch.arange(B, device=q.device) * T
    dist = (xyz.view(B, T, -1, 3) - demo[row[:, None] + peak]).norm(dim=-1).mean(-1)
    ref = row + dist.masked_fill(~refs, torch.inf).argmin(1)
    src = ref.repeat_interleave(T)
    t = torch.arange(T, device=q.device, dtype=q.dtype)
    end = peak + round(0.1 * fps)
    fade = end + max(1, round(0.53 * fps))
    blend = _smooth((fade - t) / (fade - end)).reshape(-1, 1, 1)
    # Finish blending before release, even in a cropped or padded batch.
    last = t.masked_fill(~hold, -1).amax(1, True)
    stop = torch.minimum(fade + round(0.33 * fps), last)
    amount = _smooth((stop - t) / max(1, round(0.4 * fps))).reshape(-1, 1)
    target = xyz.lerp(xyz[src].lerp(demo, 0.55), blend)
    lead = _smooth((t + round(0.1 * fps)) / max(1, round(fps / 6)))
    start = row + hold.long().argmax(1)
    target += (1 - lead).repeat(B)[:, None, None] * (xyz - xyz[start.repeat_interleave(T)])
    target = target @ Q.mT + pose[:, None, :3]

    side = "right_" if prefix == "r_" else "left_"
    cols = rig.index(
        [
            i
            for i, n in enumerate(rig.joints)
            if n.startswith((prefix, side + "shoulder", side + "elbow", side + "wrist"))
        ]
    )
    finger = rig.tensor([n.startswith(prefix) for n in rig.joints])[cols]
    base = flat[:, 7 + cols]
    initial = base.lerp(base[src], blend[:, 0]) * finger + base * (1 - finger)
    x = flat.clone()
    x[:, 7 + cols] = initial
    # Include the plate on the arm side of the wrist in table clearance.
    plate = rig.index([i for i, n in enumerate(names) if n.startswith(side + "wrist")])
    ids = torch.cat((hand, plate))
    weights = rig.tensor([1.5 if "distal" in n else 0.4 if n == prefix + "wrist" else 1.0 for n in names])[hand]
    smooth = state["filters"][0].mT
    polish = TemporalFilter(valid, q.dtype, fps, 0.1, velocity=0.01, jerk=3.5).matrix
    axis = up[:, None].expand(-1, len(ids), -1)
    H = len(hand)
    for it in range(24):
        p, R, c1, r1, z, idx, norm = measure(x)
        pos = c1[:, ids]
        jac, ang = rig.jacobian(x, p, R, links[ids], pos)
        jac, ang = jac[..., 6 + cols], ang[..., 6 + cols]

        # Contact at the current material point, with stronger resistance
        # to interpenetration than to a small gap.
        offset = mv(r1[:, hand], guards[hand, idx[:, hand]])
        contact = _normal_row(jac, ang, norm[:, hand] @ Q.mT, offset)
        error = z[:, hand] + 0.0008
        pull = 1.1 * ((error + 0.014) / 0.012).clamp(0, 1)
        strength = torch.where(error > 0, 5.0, pull * (z[src][:, hand] > -0.006))
        strength *= (0.3 + 0.7 * blend[:, 0]) * (1.0 if it >= 8 else 0.2)
        low, index = (guards[ids] @ mv(r1[:, ids].mT, axis).unsqueeze(-1)).squeeze(-1).min(-1)
        gap = low + ((pos - origin[:, None]) * axis).sum(-1)
        table_row = _normal_row(jac, ang, axis, mv(r1[:, ids], guards[ids, index]))
        support = 9.0 * (gap < 0.003).to(q)
        A = torch.cat(
            (
                (weights[None, :, None, None] * jac[:, :H]).flatten(1, 2),
                contact * strength[..., None],
                table_row * support[..., None],
            ),
            1,
        )
        b = torch.cat(
            (
                ((target - pos[:, :H]) * weights[None, :, None]).flatten(1),
                error.clamp(-0.008, 0.025) * strength,
                (0.001 - gap).relu() * support,
            ),
            1,
        )
        gram = A.mT @ A
        gram.diagonal(dim1=-1, dim2=-2).add_(0.062)
        joints = x[:, 7 + cols]
        step, info = _solve(gram, mv(A.mT, b) + 0.002 * (initial - joints), True)
        update = joints + torch.where((info == 0)[:, None], step, 0.0).clamp(-0.1, 0.1)
        matrix = smooth if it < 21 else polish
        proposal = (matrix @ update.clamp(rig.lower[cols], rig.upper[cols]).view(B, T, -1)).flatten(0, 1)
        x[:, 7 + cols] = base.lerp(proposal.clamp(rig.lower[cols], rig.upper[cols]), amount)
    # Fast lift-off can leave a common normal displacement after the temporal
    # fit. Move the wrist as a unit, preserving the recovered finger shape.
    p, R, centers, _, overlap, _, normals = measure(x)
    arm = cols[~finger.bool()]
    pressure = (overlap[:, hand] - 0.001).relu()
    drift = (normals[:, hand] * pressure[..., None]).sum(1) / (pressure > 0).sum(1, True).clamp_min(1)
    palm = centers[:, hand].mean(1, True)
    wrist = rig.index([rig.names.index(prefix + "wrist")])
    row = rig.jacobian(x, p, R, wrist, palm)[0][:, 0, :, 6 + arm]
    gram = row @ row.mT
    gram.diagonal(dim1=-1, dim2=-2).add_(0.015)
    solution, info = _solve(gram, mv(Q, drift), True)
    delta = mv(row.mT, solution).view(B, T, -1)
    step = (state["filters"][1].mT @ delta).flatten(0, 1)
    x[:, 7 + arm] = (x[:, 7 + arm] + 1.4 * amount * step).clamp(rig.lower[arm], rig.upper[arm])

    _, _, newc, newr, newd, _, newn = measure(x)
    _, _, after_wrap, _ = _pickup(held, spread, *pinch(newd, newn), valid, fps)

    def clearance(centers, rotation):
        return _clearance(
            solver,
            centers,
            rotation,
            guards,
            state["tracks"],
            state["transforms"],
            state["floor"],
            state["self_collision"],
        )

    def depth(v):
        return v.amax(-1).clamp_min(0).view(B, T).masked_fill(~valid, 0)

    def travel(center, rotation):
        relative = ((center[:, hand] - pose[:, None, :3]) @ Q).view(B, T, -1, 3)
        turns = (Q.mT[:, None] @ rotation[:, hand]).view(B, T, -1, 3, 3)
        witness = guards[hand, i[:, hand]].view(B, T, -1, 3)
        movement = _travel(relative, turns, witness).norm(dim=-1)
        return movement.masked_fill(~(hold[:, 1:] & hold[:, :-1])[..., None], 0).sum((1, 2))

    after = depth(newd)
    trial = x.view_as(q)
    safe = (clearance(newc, newr) >= clearance(c, rot).clamp_max(0) - 0.0003).all(1).view(B, T)
    ok = refs.any(1) & (after_wrap.sum(1) > before_wrap.sum(1)) & (safe | ~valid).all(1)
    ok &= (info.view(B, T) == 0).all(1) & _safe(depth(d), after)
    ok &= (~before_wrap | after_wrap).all(1)
    ok &= _motion_safe(q[..., 7:], trial[..., 7:], valid, step_slack=0, check_peak=True)
    ok &= travel(newc, newr) <= travel(c, rot)
    return torch.where(ok[:, None, None] & valid[..., None], trial, q), torch.where(
        ok[:, None], after, state["checked"]
    )


def recover_wrap(mapping, state, q, checked):
    """Retry a splayed pickup only on the affected hand, with the prop fixed."""
    if state["demo"] is None or not any(o.tabletop is not None for o in state["tracks"].values()):
        return q, checked
    rig = mapping.rig
    pairs = [s + f + "_finger_mcp_abd" for s in ("l_", "r_") for f in ("index", "middle")]
    if not all(j in rig.joints for j in pairs) or not all(w in rig.names for w in ("l_wrist", "r_wrist")):
        return q, checked
    obj = next(o for o in state["tracks"].values() if not o.fixed)
    # Cheap screen only. Require independent geometric evidence before fitting.
    angles = q[..., rig.index([7 + rig.joints.index(j) for j in pairs])]
    spread = (angles[..., ::2] - angles[..., 1::2]).abs() > math.pi / 4
    suspect = (spread & state["valid"][..., None]).sum(1) >= 2
    lanes = (state["eligible"] & _compact(obj.field) & suspect.any(1)).nonzero().flatten()
    if not len(lanes):
        return q, checked
    for j, prefix in enumerate(("l_", "r_")):
        ids = lanes[suspect[lanes, j]]
        if not len(ids):
            continue
        # A padded mixed tile can repeat the suspect clip. Changing the
        # number of packed lanes changes the GPU reduction order and can
        # select a different contact witness. Keep the rare retry at one
        # clip per solve, with all its frames still batched.
        for lane in ids.split(1):
            args = dict(state, q=q, checked=checked)
            _pack(args, lane)
            candidate, depth = _repair(args, mapping.link_names, prefix, spread[lane, :, j])
            q = q.index_copy(0, lane, candidate)
            checked = checked.index_copy(0, lane, depth)
    return q, checked
