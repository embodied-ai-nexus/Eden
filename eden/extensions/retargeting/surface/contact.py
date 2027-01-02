"""Contact generation and batched capsule rows for the surface solver."""

from __future__ import annotations

import numpy as np
import torch

from eden.extensions.retargeting.common.capsules import build_link_capsules
from eden.extensions.retargeting.surface.rig import mv
from eden.extensions.retargeting.surface.temporal import contact_mask, stick_intervals
from eden.utils.geom import quat_to_R, segment_closest_points, skew


class SelfCollision:
    def __init__(self, rig, kin, local, links, rest, exclude):
        capsules = build_link_capsules(
            dict(zip(links, local)),
            kin.link_parent,
            [rest],
            radius_quantile=0.72,
            link_names=kin.link_names,
            exclude=list(exclude),
            link_body=kin.link_rigid_root,
            excluded_pairs=kin.link_contact_exclusions,
        )
        lookup = {int(link_id): i for i, link_id in enumerate(links)}
        self.columns = rig.index([lookup[int(link_id)] for link_id in capsules.link])
        self.pairs = rig.index(capsules.pairs)
        self.a = rig.tensor(capsules.a)
        self.b = rig.tensor(capsules.b)
        self.radius = rig.tensor(capsules.radius)

    def distances(self, c, R, center):
        i, j = self.pairs.T
        a = c[:, self.columns] + mv(R[:, self.columns], self.a - center[self.columns])
        b = c[:, self.columns] + mv(R[:, self.columns], self.b - center[self.columns])
        fused = c.is_cuda and c.dtype == torch.float32
        if fused:
            from eden.extensions.retargeting.surface._cuda import capsule_gaps

            gap = capsule_gaps(a, b, self.pairs, self.radius)
        else:
            x, y = segment_closest_points(a[:, i], b[:, i], a[:, j], b[:, j])
            gap = (x - y).norm(dim=-1) - self.radius[i] - self.radius[j]
        return a, b, gap

    def rows(self, geometry, center, *, limit=24, project=False):
        c, R, jv, jw = geometry
        i, j = self.pairs.T
        a, b, gap = self.distances(c, R, center)
        fused = c.is_cuda and c.dtype == torch.float32
        # Bound the dense Jacobian cost. Expose overflow for independent verification.
        count = min(limit, len(i))
        d, idx = gap.topk(count, dim=1, largest=False)
        ii, jj = self.columns[i[idx]], self.columns[j[idx]]
        batch = torch.arange(len(c), device=c.device)[:, None]
        li, lj = i[idx], j[idx]
        xp, yp = segment_closest_points(a[batch, li], b[batch, li], a[batch, lj], b[batch, lj])
        d = (xp - yp).norm(dim=-1) - self.radius[li] - self.radius[lj]
        n = torch.nn.functional.normalize(xp - yp, dim=-1)

        def jac(link, p):
            return jv[batch, link] - skew(p - c[batch, link]) @ jw[batch, link]

        if project and fused:
            from eden.extensions.retargeting.surface._cuda import pair_rows

            J = pair_rows(jv, jw, c, xp, yp, ii, jj, n)
        else:
            J = (n.unsqueeze(-2) @ (jac(ii, xp) - jac(jj, yp))).squeeze(-2)
        return J, d.clamp_max(0), (d < 0.001).to(d) * 12, (gap < 0).sum(-1) > count


def stance(mapping, goal, raw, valid, fps, floor=0.0, weight=18.0):
    """Select three sole samples per foot, lock their horizontal targets during stance."""
    from eden.extensions.retargeting.surface.solver import Anchors

    rig = mapping.rig
    samples = []
    for side in ("left", "right"):
        name = f"{side}_ankle_roll_link"
        if name not in mapping.link_names:
            continue
        i = mapping.link_names.index(name)
        xyz = mapping.rest_world[i]
        sole = xyz[:, 2] < xyz[:, 2].min() + 0.025
        for axis, sign in [(0, -1), (0, 1), (1, 1)]:
            score = sign * xyz[:, axis] - 3 * (xyz[:, 2] - xyz[:, 2].min())
            samples.append(i * mapping.solver.k + int(score.masked_fill(~sole, -torch.inf).argmax()))
    if not samples:
        return None
    idx = rig.index(samples)
    y = goal.points.flatten(2, 3).index_select(2, idx)
    src = raw.flatten(2, 3).index_select(2, idx)
    foot = src.reshape(*valid.shape, -1, 3, 3)
    center = foot.mean(-2)
    speed = torch.nn.functional.pad(center.diff(dim=1).norm(dim=-1) * fps, (0, 0, 1, 0))
    h = foot[..., 2].amin(-1) - floor
    enter = ((h < 0.065) & (speed < 0.23)).repeat_interleave(3, dim=-1)
    stay = ((h < 0.09) & (speed < 0.40)).repeat_interleave(3, dim=-1)
    on = contact_mask(enter, stay, valid)
    # Center each stance interval to avoid bias towards the landing position.
    start = on & ~torch.nn.functional.pad(on[:, :-1], (0, 0, 1, 0))
    # Deterministic prefix sums avoid atomic reductions into the same stance.
    t = torch.arange(y.shape[1], device=y.device)[None, :, None]
    begin = torch.where(start, t, 0).cummax(1).values
    end = torch.where(on, y.shape[1], t).flip(1).cummin(1).values.flip(1)
    prefix = torch.nn.functional.pad(y.cumsum(1), (0, 0, 0, 0, 1, 0))
    total = prefix.gather(1, end[..., None].expand_as(y)) - prefix.gather(1, begin[..., None].expand_as(y))
    locked = total / (end - begin).clamp_min(1)[..., None]
    rest = mapping.rest_world.flatten(0, 1)[idx, 2].reshape(-1, 3)
    lowest = mapping.sole_height[idx.reshape(-1, 3)[:, 0] // mapping.solver.k, None]
    locked[..., 2] = floor + (rest - lowest).flatten() + 0.002
    return Anchors(idx, locked, weight * on.to(y))


def grasp(mapping, raw, poses, field, valid, *, fixed=False, weight=5.0, prior=6.0, budget=None, reduce=False):
    """One persistent witness per material sample with confidence normalized per link."""
    from eden.extensions.retargeting.surface.solver import Anchors, ObjectTrack

    rig = mapping.rig
    ids = [i for i, n in enumerate(mapping.link_names) if n.startswith(("l_", "r_")) and ("mount" not in n)]
    if not ids:
        ids = list(range(len(mapping.link_names)))
    k = mapping.solver.k
    index = (rig.index(ids)[:, None] * k + torch.arange(k, device=raw.device)).flatten()
    x = raw.flatten(2, 3).index_select(2, index)
    local = (x - poses[:, :, None, :3]) @ quat_to_R(poses[..., 3:])
    d, normal = field.query(local)
    witness = local - normal * torch.where(d.isfinite(), d, 0.0)[..., None]
    locked, active = stick_intervals(
        witness, (d < 0.014) & (d > -0.045), (d < 0.024) & (d > -0.06), max_slide=0.018, valid=valid
    )
    confidence = active.to(raw) * ((0.025 - d.clamp_min(0)) / 0.015).clamp(0, 1)
    w = confidence.reshape(*valid.shape, len(ids), k)
    w = w / w.sum(-1, keepdim=True).clamp_min(1)
    if budget is not None:
        from eden.extensions.retargeting.surface.constraints import normalize

        mass = w.sum(-1)
        target = normalize(mass, (budget[0][ids], budget[1][ids]), initial=True)
        w = w * (target / mass.clamp_min(1e-8))[..., None]
    if reduce:
        mass = w.sum(-1)
        coeff = w / mass[..., None].clamp_min(1e-8)
        idx = rig.index(ids)
        offsets = (coeff[..., None, :] @ mapping.solver.dx[idx]).squeeze(-2)
        target = (coeff[..., None, :] @ locked.view(*w.shape, 3)).squeeze(-2)
        anchors = Anchors(idx * k, target, weight * mass, offsets=offsets)
        return ObjectTrack(poses, anchors, fixed=fixed, prior=prior, field=field)
    w = w.flatten(2)
    keep = (w > 0).any(dim=(0, 1)).nonzero().flatten()
    anchors = Anchors(index[keep], locked.index_select(2, keep), weight * w.index_select(2, keep))
    return ObjectTrack(poses, anchors, fixed=fixed, prior=prior, field=field)


def hand_frame(mapping, raw, poses, anchors):
    """Preserve the side and orientation of a grasp even as individual digits roll."""
    names = mapping.link_names
    # Keep the palm and each digit in the object's frame only while that
    # hand has demonstrated contact. This term is separate from contact
    # confidence so that an open finger is never counted as a grasp.
    hands = mapping.rig.tensor([[float(n.startswith(side)) for side in ("l_", "r_")] for n in names])
    mass = anchors.weight @ hands[anchors.sample // mapping.solver.k]
    strength = (mass / 18.0).clamp(0, 1) @ hands.T
    local = (raw.mean(-2) - poses[:, :, None, :3]) @ quat_to_R(poses[..., 3:])
    return local, strength


def opposition(mapping, raw, valid, weight=2.0, *, compact=False):
    """Preserve thumb-to-finger separation using a fixed opposing pair per clip and finger.

    Score each material pair by its closest demonstrated approach. Keep the winner
    over the entire clip to avoid switching witnesses mid-pinch.
    """
    from eden.extensions.retargeting.surface.solver import Anchors

    names = mapping.link_names
    pairs = []
    for side in ("l", "r"):

        def tip(finger, side=side):
            for end in ("tip", "distal"):
                name = f"{side}_{finger}_{end}"
                if name in names:
                    return names.index(name)

        a = tip("thumb")
        for finger in ("index_finger", "middle_finger", "ring_finger", "pinky"):
            b = tip(finger)
            if a is not None and b is not None:
                pairs.append((a, b))
    if not pairs:
        return None
    i, j = mapping.rig.index(pairs).T
    k = mapping.solver.k
    d = torch.cdist(raw.index_select(2, i), raw.index_select(2, j), compute_mode="donot_use_mm_for_euclid_dist")
    best = d.flatten(-2).masked_fill(~valid[..., None, None], torch.inf).amin(1).argmin(-1)
    if compact:
        # Only the material points vary by clip. The two link indices are
        # shared, so each row needs P constraints instead of B*P masked ones.
        x = raw.flatten(2, 3)
        a, b = i * k + best // k, j * k + best % k
        shape = (*valid.shape, len(i), 3)
        delta = x.gather(2, a[:, None, :, None].expand(shape)) - x.gather(2, b[:, None, :, None].expand(shape))
        confidence = ((0.08 - delta.norm(dim=-1)) / 0.06).clamp(0, 1) * valid[..., None]
        local = mapping.solver.dx.flatten(0, 1)
        return Anchors(
            i * k,
            delta,
            confidence * weight,
            j * k,
            offsets=local[a][:, None].expand(shape),
            relative_offsets=local[b][:, None].expand(shape),
        )
    a = (i * k + best // k).flatten()
    b = (j * k + best % k).flatten()
    x = raw.flatten(2, 3)
    delta = x.index_select(2, a) - x.index_select(2, b)
    # Each clip gets its own pair. Only its block contributes to that clip's solve.
    mask = torch.eye(len(raw), device=raw.device, dtype=raw.dtype).repeat_interleave(len(i), dim=1)
    confidence = ((0.08 - delta.norm(dim=-1)) / 0.06).clamp(0, 1) * valid[..., None] * mask[:, None]
    return Anchors(a, delta, confidence * weight, b)


def body_landmarks(mapping, clips, valid, pairs, *, wrists_only=False):
    """Add pelvis-relative limb targets without competing with the world-space stance.

    Swinging each robot bone by the human rotation alone accumulates the
    differences in limb proportions. A second task measures end positions
    from the pelvis, scaled once per actor. Joint origins use a negative
    patch-center offset, so their location is independent of surface sampling.
    """
    from eden.extensions.retargeting.surface.solver import Anchors

    names = mapping.link_names
    root = next((name for name, joint in mapping.preset.style_links.items() if joint == "pelvis"), None)
    if root not in names or mapping.preset.human_root != "pelvis":
        return pairs
    channels = []
    for side in ("left_", "right_"):
        wrist = next(
            (n for n, j in mapping.preset.style_links.items() if n.startswith(side) and j == side + "wrist"), None
        )
        for source, link, weight in (
            ("hip", side + "hip_pitch_link", 2.0),
            ("knee", side + "knee_link", 6.0),
            ("ankle", side + "ankle_pitch_link", 3.0),
            ("shoulder", side + "shoulder_roll_link", 3.0),
            ("elbow", side + "elbow_link", 8.0),
            ("wrist", wrist, 14.0),
        ):
            if link in names and side + source in clips[0].joint_names:
                channels.append((side + source, names.index(link), weight))
    if wrists_only:
        channels = [c for c in channels if c[0].endswith("_wrist")]
        if len(channels) != 2:
            return None
    if not channels:
        return pairs

    rig, solver = mapping.rig, mapping.solver
    targets = []
    for h in clips:
        height = float(np.ptp(h.rest_vertices[:, 2]))
        if height <= 1e-6:
            raise ValueError("Body tracking needs a nonzero standing height in the source rest mesh.")
        xyz = h.joint_pos[:, [h.joint_index(j) for j, _, _ in channels]]
        relative = xyz - h.joint_pos[:, h.joint_index("pelvis"), None]
        t = rig.tensor(relative * (mapping.standing_height / height))
        targets.append(torch.cat((t, t[-1:].expand(valid.shape[1] - len(t), -1, -1))))
    target = torch.stack(targets)
    ids = rig.index([i for _, i, _ in channels])
    base = torch.full_like(ids, names.index(root))
    weight = valid[..., None] * rig.tensor([w for _, _, w in channels])
    a = Anchors(
        ids * solver.k,
        target,
        weight,
        base * solver.k,
        -solver.center[ids].expand_as(target),
        -solver.center[base].expand_as(target),
    )
    if pairs is None:
        return a

    def offsets(x, indices):
        return x if x is not None else solver.dx.flatten(0, 1)[indices].expand_as(pairs.target)

    return Anchors(
        torch.cat((pairs.sample, a.sample)),
        torch.cat((pairs.target, a.target), 2),
        torch.cat((pairs.weight, a.weight), 2),
        torch.cat((pairs.relative_to, a.relative_to)),
        torch.cat((offsets(pairs.offsets, pairs.sample), a.offsets), 2),
        torch.cat((offsets(pairs.relative_offsets, pairs.relative_to), a.relative_offsets), 2),
    )


def free_reach(solver, q, targets, tracks, poses, valid, temporal, guards, floor):
    """Improve the free wrist without changing the grasp, torso or stance."""
    from eden.extensions.retargeting.surface.constraints import _motion_safe

    rig = solver.rig
    wrists = solver.links[targets.sample // solver.k]
    chain = rig.moves[wrists]
    chain = chain * (chain.sum(0) == 1)
    affected = (rig.moves[solver.links] @ chain.mT) > 0
    free = torch.ones((len(valid), 2), dtype=torch.bool, device=q.device)
    for obj in tracks.values():
        if not obj.fixed:
            a = obj.anchors
            active = (a.weight > 0).any(1)
            free &= ~(active[..., None] & affected[a.sample // solver.k]).any(1)
    if not free.any():
        return q

    p, R = rig.fk(q, fused=True)
    goal = p[:, solver.links[targets.relative_to]] + targets.target.flatten(0, 1)
    error = goal - p[:, wrists]
    J = rig.jacobian(q, p, R, wrists, p[:, wrists])[0][..., 6:] * chain[:, None]
    # Two independent 3-D position tasks. Damping limits corrections near
    # singular elbows. Smooth whole arm trajectories, never individual frames.
    step, info = torch.linalg.solve_ex(J @ J.mT + 0.008 * rig.eye, error[..., None])
    delta = (J.mT @ step).squeeze(-1).sum(1).clamp(-0.28, 0.28)
    joints = q[:, rig.offset :]
    active = ((free.to(q) @ chain) > 0).repeat_interleave(valid.shape[1], dim=0)
    proposal = temporal.apply(joints + delta).flatten(0, 1).clamp(rig.lower, rig.upper)
    trial = torch.cat((q[:, : rig.offset], torch.where(active, proposal, joints)), -1)
    tp, tR = rig.fk(trial, fused=True)
    keep = ((info == 0).all(-1).view_as(valid) | ~valid).all(1)

    def cost(x):
        return ((x[:, wrists] - goal).square().sum((1, 2)).view_as(valid) * valid).sum(1)

    keep &= cost(tp) < cost(p)
    keep &= _motion_safe(joints, trial[:, rig.offset :], valid)
    moved = ((free.to(q) @ affected.to(q).mT) > 0).repeat_interleave(valid.shape[1], dim=0)

    def check(x, rot):
        rot = rot[:, solver.links]
        c = x[:, solver.links] + mv(rot, solver.center)
        # Both poses must clear all objects and the floor on every moving
        # patch. Thus the previous grasp and checked depth stay valid.
        risk = torch.zeros_like(moved)
        if floor is not None:
            if c.is_cuda and c.dtype == torch.float32:
                from eden.extensions.retargeting.surface._cuda import support

                risk |= support(guards, rot[..., 2, :], c[..., 2], floor)[0] < 0
            else:
                risk |= c[..., 2] + (guards @ rot[..., 2, :, None]).amin((-2, -1)) < floor
        for name, obj in tracks.items():
            pose = poses[name]
            Q = quat_to_R(pose[:, 3:])
            if c.is_cuda and c.dtype == torch.float32:
                from eden.extensions.retargeting.surface._cuda import deepest

                depth = deepest(guards, obj.field, (c, rot, pose[:, :3], Q), depth_only=True)[0]
            else:
                local = (c[:, :, None] + guards @ rot.mT - pose[:, None, None, :3]) @ Q[:, None]
                depth = -obj.field.query(local)[0].amin(-1)
            risk |= depth > -0.005
        safe = ~((risk & moved).any(-1).view_as(valid) & valid).any(1)
        gaps = solver.self_collision.distances(c, rot, solver.center)[2]
        return safe, gaps

    clear, gap = check(p, R)
    after, new_gap = check(tp, tR)
    keep &= clear & after & ~(((new_gap < gap.clamp_max(0) - 0.00025).any(1)).view_as(valid) & valid).any(1)
    return torch.where(keep.repeat_interleave(valid.shape[1])[:, None], trial, q)
