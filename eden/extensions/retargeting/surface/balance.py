"""Whole-body tracking in the free directions of the stance and grasp constraints."""

import numpy as np
import torch

from eden.extensions.retargeting.surface.constraints import _motion_safe
from eden.extensions.retargeting.surface.priority import _clearance, _travel, _witnesses
from eden.extensions.retargeting.surface.rig import mv
from eden.extensions.retargeting.surface.solver import _pose_step, _solve
from eden.extensions.retargeting.surface.whole_body import _step_limit
from eden.utils.geom import quat_to_R


def _spin(target, current):
    error = target @ current.mT
    skew = 0.5 * (error - error.mT)
    return torch.stack((skew[..., 2, 1], skew[..., 0, 2], skew[..., 1, 0]), -1)


def _fit(rows, error):
    """Damped minimum-norm step in the 24-dimensional end-effector task."""
    gram = rows @ rows.mT
    gram.diagonal(dim1=-2, dim2=-1).add_(1e-6)
    answer, info = _solve(gram, error, True)
    return mv(rows.mT, answer), info


def _opposition(points, axes):
    """Return opposing digits and the alignment of their line of action with both inward normals."""
    line = torch.nn.functional.normalize(points[:, :, 1:] - points[:, :, :1], dim=-1)
    a, b = axes[:, :, :1], axes[:, :, 1:]
    alignment = torch.minimum(-(line * a).sum(-1), (line * b).sum(-1))
    return (a * b).sum(-1) < -0.2, alignment


def _digit_rows(rig, p, R, carriers, points, normals):
    """Project screw axes directly on ten contact normals, avoiding dense per-link Jacobians."""
    rot = R[:, rig.links]
    axis = mv(rot, rig.axis)
    anchor = p[:, rig.links] + mv(rot, rig.anchor)
    angular = axis * rig.rev
    linear = axis * (1 - rig.rev) - torch.linalg.cross(angular, anchor)
    return (normals @ linear.mT + torch.linalg.cross(points, normals) @ angular.mT) * rig.moves[carriers]


def _program(
    solver,
    guards,
    confidence,
    q,
    checked,
    valid,
    eligible,
    tracks,
    transforms,
    floor,
    self_collision,
    filters,
    body,
    endpoints,
    target,
    groups,
    columns,
    radius,
):
    rig, links = solver.rig, solver.links
    key = next(k for k, obj in tracks.items() if not obj.fixed)
    pose, field = transforms[key], tracks[key].field
    B, T = valid.shape
    N = B * T

    def measure(p, R, *, depth_only=False):
        rot = R[:, links]
        c = p[:, links] + mv(rot, solver.center)
        d, i, n = _witnesses(c, rot, guards, pose, field, depth_only=depth_only)
        gap = _clearance(solver, c, rot, guards, tracks, transforms, floor, self_collision)
        return c, rot, d, i, n, gap

    def accept(trial, depth, gap, newdepth, newgap):
        before = depth.amax(-1).clamp_min(0).view(B, T)
        after = newdepth.amax(-1).clamp_min(0).view(B, T)
        safe = (newgap >= gap.clamp_max(0) - 0.0003).all(-1).view(B, T)
        safe &= (after <= before + 0.0004) & ((after <= 0.010) | (before > 0.010))
        ok = eligible & (safe | ~valid).all(1)
        ok &= _motion_safe(q[..., 7:], trial[..., 7:], valid, step_slack=0, check_peak=True, peak_rtol=1e-5)
        return ok, after

    def advance(_):
        flat = q.flatten(0, 1)
        p, R = rig.fk(flat, fused=True)
        c, rot, d, i, n, gap = measure(p, R)
        smooth, polish, _ = (f.mT for f in filters)
        # Treat base translation in metres, rotation in radians. Freeze columns
        # progressively near limits so the endpoint solve can still use the others.
        x = flat[:, 7:]
        room = torch.minimum(x - rig.lower, rig.upper - x)
        weight = torch.ones_like(flat[:, 1:])
        weight[:, :3] = 0.18
        weight[:, 6:] = torch.tanh(room.clamp_min(0) / 0.09)
        weight = weight[:, columns]

        def rows(y, a, b):
            v, w = rig.jacobian(y, a, b, endpoints, a[:, endpoints])
            return torch.cat((v, 0.25 * w), 1).flatten(1, 2)[:, :, columns] * weight[:, None]

        J = rows(flat, p, R)

        def relative(r):
            z = r[:, body].view(B, T, -1, 3, 3)
            return z @ z[:, :1].mT

        rel = relative(R)
        error = _spin(target, rel).reshape(N, -1)
        A = rig.jacobian(flat, p, R, body, p[:, body])[1].flatten(1, 2)[:, :, columns] * weight[:, None]
        # Smooth the unconstrained proposal first. The projection then holds
        # the stance and wrist frames even through moving contacts.
        wish = mv(A.mT, error)
        wish = (smooth @ wish.view(B, T, -1)).reshape(N, -1)
        # Bound the projected proposal per clip. A shared amplitude avoids a
        # spike as one joint takes over from another near a singularity.
        wish = wish.view(B, T, -1)
        amplitude = wish.square().sum(-1).masked_fill(~valid, 0).amax(1).add(1).sqrt()
        wish = (0.16 * wish / amplitude[:, None, None]).reshape(N, -1)
        active_joints = q[..., columns[6:] + 1]

        correction, info = _fit(J, mv(J, wish))
        step = wish - correction
        step = (smooth @ step.view(B, T, -1)).reshape(N, -1)
        step = 0.070 * torch.tanh(step / 0.070)
        step[:, 6:] += 0.95 * (polish @ active_joints - active_joints).reshape(N, -1)

        def apply(step):
            delta = torch.zeros_like(flat[:, 1:])
            delta[:, columns] = step * weight
            return torch.cat((_pose_step(flat, delta[:, :6]), (x + delta[:, 6:]).clamp(rig.lower, rig.upper)), 1)

        seed = apply(step)
        a, b = rig.fk(seed, fused=True)

        def residual(a, b):
            return torch.cat((p[:, endpoints] - a[:, endpoints], 0.25 * _spin(R[:, endpoints], b[:, endpoints])), 1)

        fix, status = _fit(rows(seed, a, b), residual(a, b).flatten(1))
        trial = apply(step + fix).view_as(q)
        tp, tr = rig.fk(trial.flatten(0, 1), fused=True)
        tc, trot, td, ti, tn, tg = measure(tp, tr)
        ok, after = accept(trial, d, gap, td, tg)
        lock = residual(tp, tr).norm(dim=-1).amax(1) < 0.0001
        ok &= (((info == 0) & (status == 0) & lock).view(B, T) | ~valid).all(1)

        def cost(r):
            angle = (((target * r).sum((-1, -2)) - 1) * 0.5).clamp(-1, 1).acos()
            return (angle * valid[..., None]).sum((1, 2))

        ok &= cost(relative(tr)) < cost(rel)
        q.copy_(torch.where(ok[:, None, None] & valid[..., None], trial, q))
        checked.copy_(torch.where(ok[:, None] & valid, after, checked))

        # One contact per digit. Only close a small gap when the thumb and
        # another digit can press against opposing sides of the same prop.
        mask = (ok[:, None] & valid).flatten()

        def pick(a, b):
            return torch.where(mask.view(N, *([1] * (a.ndim - 1))), b, a)

        p, R = pick(p, tp), pick(R, tr)
        c, rot, d, i, n, gap = pick(c, tc), pick(rot, trot), pick(d, td), pick(i, ti), pick(n, tn), pick(gap, tg)
        Q = quat_to_R(pose[:, 3:])
        rows_id = torch.arange(len(links), device=q.device)

        def contacts(depth, normals, point):
            value, index = depth[:, None, :].masked_fill(~groups, -torch.inf).max(-1)
            axes = normals.gather(1, index[..., None].expand(-1, -1, 3)).view(N, 2, 5, 3)
            location = point.gather(1, index[..., None].expand(-1, -1, 3))
            opposed, alignment = _opposition((location @ Q).view(N, 2, 5, 3), axes)
            return value.view(N, 2, 5), index, opposed, alignment

        offset = guards[rows_id, i]
        point = c + mv(rot, offset)
        z, index, opposed, alignment = contacts(d, n, point)
        held = (confidence[:, None, :] * groups).amax(-1).view(N, 2, 5).amax(-1) > 0
        pair = opposed & (alignment > 0.1) & held[..., None] & (z[:, :, :1] > -0.022) & (z[:, :, 1:] > -0.022)
        pair &= (z[:, :, :1] < 0.006) & (z[:, :, 1:] < 0.006) & valid.view(N, 1, 1)
        active = torch.cat((pair.any(-1, True), pair), -1)
        xyz = index[..., None].expand(-1, -1, 3)
        row = _digit_rows(rig, p, R, links[index], point.gather(1, xyz), n.gather(1, xyz) @ Q.mT)
        row[:, :, columns[6:] - 6] = 0
        # The normal points out of the prop. A positive depth pushes out,
        # a negative depth closes a gap. Avoid unloading seated fingers.
        pull = torch.where(z > 0.001, z - 0.001, z.clamp_max(0)).clamp(-0.009, 0.004) * active
        step = mv(row.mT, pull.view(N, 10) / (row.square().sum(-1) + 0.0003)).view(B, T, -1)
        step = smooth @ (smooth @ step.clamp(-0.14, 0.14))
        fingers = q[..., 7:]
        # Keep damping local to closing fingers, with a gradual fade on release.
        changed = (smooth @ (step.abs() * 1200).clamp_max(1)).clamp(0, 1)
        proposal = q.clone()
        proposal[..., 7:] = (fingers + step).clamp(rig.lower, rig.upper)
        pp, pr = rig.fk(proposal.flatten(0, 1), fused=True)
        _, _, pd, _, _, pg = measure(pp, pr, depth_only=True)

        # Bound closure by the prop, supporting surface and static obstacles
        # before the temporal filter spreads it into neighbouring frames.
        budget = d.amax(-1, True).clamp_min(0) - d + 0.00015
        limit = _step_limit(valid, budget, pd - d)
        if gap.shape[-1]:
            limit = torch.minimum(limit, _step_limit(valid, gap.clamp_min(0) + 0.00012, gap - pg))
        limit = limit.masked_fill(~valid, 1)
        limit = -torch.nn.functional.max_pool1d(-limit[:, None], 2 * radius + 1, 1, radius).mT
        delta = 0.7 * (smooth @ (step * limit)) + 0.85 * (polish @ fingers - fingers) * changed
        trial = q.clone()
        trial[..., 7:] = (fingers + delta).clamp(rig.lower, rig.upper)
        tp, tr = rig.fk(trial.flatten(0, 1), fused=True)
        tc, trot, td, ti, tn, tg = measure(tp, tr)
        ok, after = accept(trial, d, gap, td, tg)
        updated, _, newopposed, newalign = contacts(td, tn, tc + mv(trot, guards[rows_id, ti]))

        def quality(value, opp, align):
            near = value.abs() <= 0.005
            good = near[:, :, :1] & near[:, :, 1:] & opp
            pinch = good.any(-1) & held & valid.view(N, 1)
            # A Coulomb cone with unit friction has a 45 degree half-angle.
            cone = (good & (align >= 2**-0.5)).any(-1) & pinch
            distance = (value.abs().masked_fill(~active, 0)).view(B, -1).sum(1)
            return pinch.view(B, -1).sum(1), cone.view(B, -1).sum(1), distance

        count, cones, loss = quality(z, opposed, alignment)
        newcount, newcones, newloss = quality(updated, newopposed, newalign)
        ok &= (newcount >= count) & (newcones >= cones) & (newloss < loss)
        # Do not trade a seated digit for another one on the same hand.
        seated = (z.abs() <= 0.004) & held[..., None] & valid.view(N, 1, 1)
        ok &= ~((updated < -0.005) & seated).view(B, -1).any(1)
        # Transport the same material witness, even when its closest link changes.
        touching = ((confidence > 0) & (d >= -0.020)).view(B, T, -1) & valid[..., None]
        pairs = touching[:, 1:] & touching[:, :-1]

        def travel(center, rotation):
            x = ((center - pose[:, None, :3]) @ Q).view(B, T, -1, 3)
            r = (Q.mT[:, None] @ rotation).view(B, T, -1, 3, 3)
            motion = _travel(x, r, offset.view_as(x)).norm(dim=-1)
            return motion.masked_fill(~pairs, 0).sum((1, 2))

        ok &= travel(tc, trot) <= travel(c, rot) * 1.005
        q.copy_(torch.where(ok[:, None, None] & valid[..., None], trial, q))
        checked.copy_(torch.where(ok[:, None] & valid, after, checked))

    return advance


def balance(mapping, clips, state, q, cuda_graphs):
    """Track demonstrated segment motion and refine opposition on the bounded two-hand path."""
    rig = mapping.rig
    locks = ("left_ankle_roll_link", "right_ankle_roll_link", "l_wrist", "r_wrist")
    groups = [
        [n.startswith(s + f) for n in mapping.link_names]
        for s in ("l_", "r_")
        for f in ("thumb", "index", "middle", "ring", "pinky")
    ]
    style = [(k, v) for k, v in mapping.preset.style_links.items() if not k.startswith(("l_", "r_"))]
    if not style or not all(map(any, groups)) or not all(k in rig.names for k in locks):
        return q, state["checked"]
    target = np.empty((*q.shape[:2], len(style), 3, 3), dtype=np.float32)
    for b, h in enumerate(clips):
        r = h.joint_rot[:, [h.joint_index(j) for _, j in style]]
        target[b, : h.num_frames] = r @ r[:1].swapaxes(-1, -2)
        target[b, h.num_frames :] = target[b, h.num_frames - 1]
    args = {
        k: state[k]
        for k in (
            "solver",
            "guards",
            "confidence",
            "checked",
            "valid",
            "eligible",
            "tracks",
            "transforms",
            "floor",
            "self_collision",
            "filters",
        )
    }
    cols = [i + 6 for i, j in enumerate(rig.joints) if not j.startswith(("l_", "r_"))]
    args.update(
        q=q,
        body=rig.index([rig.names.index(k) for k, _ in style]),
        endpoints=rig.index([rig.names.index(k) for k in locks]),
        target=rig.tensor(target),
        groups=rig.tensor(groups).bool(),
        columns=rig.index([*range(6), *cols]),
        radius=max(1, round(state["fps"] / 10)),
    )
    if cuda_graphs and q.is_cuda and q.dtype == torch.float32:
        from eden.extensions.retargeting.surface.replay import run

        run(_program, args, [(0, 1)], outputs=("q", "checked"))
    else:
        _program(**args)(0)
    return q, args["checked"]
